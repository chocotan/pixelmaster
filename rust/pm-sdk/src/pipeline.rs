use super::*;
pub(crate) fn ensure_denoise_prepared(
    guard: &mut Session,
    params: &AdjustParams,
) -> anyhow::Result<()> {
    if params.ai_denoise_amount <= 0.0 {
        return Ok(());
    }
    let decoded = guard
        .current_decoded
        .as_ref()
        .ok_or_else(|| anyhow!("no photograph loaded for AI denoise"))?;
    if decoded.as_shot_wb.is_none() {
        return Err(anyhow!("AI 原生降噪仅支持相机 RAW 原片，非 RAW 图片不支持"));
    }
    let path = guard
        .current_path
        .clone()
        .ok_or_else(|| anyhow!("AI denoise source path is unavailable"))?;
    let (id, revision, width, height) = {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("Halide engine missing"))?;
        let (id, revision) = engine
            .source_identity()
            .ok_or_else(|| anyhow!("Halide source identity missing"))?;
        let (width, height) = engine
            .source_size()
            .ok_or_else(|| anyhow!("Halide source size missing"))?;
        (id, revision, width, height)
    };
    if guard.denoise_ready == Some((id, revision)) {
        return Ok(());
    }
    guard.configure_ai_runtime()?;
    let model = guard.config.models()?.join("rawnind_bayer.onnx");
    if !model.is_file() {
        return Err(anyhow!("AI 降噪模型缺失: {}", model.display()));
    }
    let (raw, crop) = pm_engine::decode::acquire_bayer_for_source(&path, width, height)?;
    let model_str = model
        .to_str()
        .ok_or_else(|| anyhow!("invalid RawNIND model path"))?;
    let mut executor = pm_ai::denoise::RawNindDenoise::new(model_str)?;
    {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("Halide engine missing"))?;
        executor.run_bayer_job(engine, id, revision, &raw, crop, guard.cancel.0.as_ref())?;
    }
    guard.denoise_ready = Some((id, revision));
    Ok(())
}

pub(crate) fn run_with_renderer_retry<T>(
    guard: &mut Session,
    params: &AdjustParams,
    op: impl Fn(&ProductHalideEngine) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let was_unavailable = {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("Halide engine missing"))?;
        if engine.renderer_state().ok() == Some(pm_render_contract::RendererState::Unavailable) {
            engine.explicit_retry_renderer()?;
            true
        } else {
            false
        }
    };
    if was_unavailable {
        guard.denoise_ready = None;
    }
    ensure_denoise_prepared(guard, params)?;
    let first_err = {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("Halide engine missing"))?;
        match op(engine) {
            Ok(val) => return Ok(val),
            Err(err) => err,
        }
    };
    {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("Halide engine missing"))?;
        engine
            .explicit_retry_renderer()
            .map_err(|retry_err| anyhow!("{first_err}; retry failed: {retry_err}"))?;
    }
    guard.denoise_ready = None;
    ensure_denoise_prepared(guard, params)?;
    let engine = guard
        .engine
        .as_ref()
        .ok_or_else(|| anyhow!("Halide engine missing"))?;
    op(engine).map_err(|second| anyhow!("{first_err}; retry failed: {second}"))
}

pub(crate) fn parse_params(params_json: &str) -> anyhow::Result<AdjustParams> {
    if params_json.trim().is_empty() {
        return Ok(AdjustParams::default());
    }
    serde_json::from_str(params_json).context("parse AdjustParams JSON")
}

pub(crate) fn parse_curves(curves_json: Option<&str>) -> anyhow::Result<CurveBank> {
    let Some(raw) = curves_json else {
        return Ok(std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]));
    };
    if raw.trim().is_empty() {
        return Ok(std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]));
    }
    serde_json::from_str(raw).context("parse CurveBank JSON")
}

pub(crate) fn geometry_sig(params: &AdjustParams) -> Vec<f32> {
    vec![
        params.active_face,
        params.face_slim,
        params.face_small,
        params.v_face,
        params.chin_len,
        params.chin_sharp,
        params.eye_size,
        params.eye_dist,
        params.nose_size,
        params.mouth_size,
        params.mouth_width,
        params.body_slim,
    ]
}

pub(crate) fn apply_curves_if_changed(
    state: &mut Session,
    curves: &CurveBank,
    local_curves: &HashMap<u8, CurveBank>,
) -> anyhow::Result<()> {
    let ordered: std::collections::BTreeMap<_, _> = local_curves.iter().collect();
    let sig = serde_json::to_string(&(curves, ordered))?;
    if sig == state.last_curves_sig {
        return Ok(());
    }
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| anyhow!("Halide engine missing"))?;
    for (channel, points) in curves.iter().enumerate() {
        engine.set_curve_points(channel as u8, points)?;
    }
    for record in &state.last_local_curve_keys {
        if !local_curves.contains_key(record) {
            for channel in 0..4 {
                engine.set_local_curve_points(*record, channel, &[(0.0, 0.0), (1.0, 1.0)])?;
            }
        }
    }
    for (record, bank) in local_curves {
        for (channel, points) in bank.iter().enumerate() {
            engine.set_local_curve_points(*record, channel as u8, points)?;
        }
    }
    state.last_local_curve_keys = local_curves.keys().copied().collect();
    state.last_curves_sig = sig;
    Ok(())
}

pub(crate) fn upload_analysis_to_engine(
    engine: &ProductHalideEngine,
    analysis: &PhotoAnalysis,
    active_face: f32,
) -> anyhow::Result<()> {
    if let (Some(bank), w, h) = (
        analysis.local_tone_bank.as_deref(),
        analysis.proxy_width,
        analysis.proxy_height,
    ) {
        if w > 0 && h > 0 {
            engine.set_local_mask_bank(w, h, 68, bank)?;
        }
    }
    if let Some((w, h, rgba)) = masks::build_portrait_mask_rgba(analysis, active_face) {
        engine.set_face_mask_rgba(w, h, &rgba)?;
    }
    if !analysis.retouch_patches.is_empty() {
        let patches: Vec<_> = analysis
            .retouch_patches
            .iter()
            .map(|patch| (patch.source_rect, patch.rgba.as_slice()))
            .collect();
        engine.replace_automatic_inpaint_patches(&patches)?;
    }
    Ok(())
}

pub(crate) fn analysis_summary(analysis: &PhotoAnalysis, from_cache: bool) -> AnalysisSummary {
    AnalysisSummary {
        source_width: analysis.source_width,
        source_height: analysis.source_height,
        proxy_width: analysis.proxy_width,
        proxy_height: analysis.proxy_height,
        faces_count: analysis.context.faces.len() as u32,
        poses_count: analysis.context.poses.len() as u32,
        has_masks: analysis.local_tone_bank.is_some() || analysis.face_mask_rgba.is_some(),
        from_cache,
        has_retouch_patches: !analysis.retouch_patches.is_empty(),
        warnings: if !analysis.context.faces.is_empty() && analysis.retouch_patches.is_empty() {
            vec![
                "No model retouch patches were produced; check installed models and inference logs"
                    .into(),
            ]
        } else {
            Vec::new()
        },
    }
}

/// Make `analysis` the session's current analysis: upload every sidecar for
/// all faces and reset the per-render caches so the next render re-applies
/// the active face and geometry exactly as after a fresh analysis.
pub(crate) fn install_analysis(
    guard: &mut Session,
    analysis: Arc<PhotoAnalysis>,
) -> anyhow::Result<()> {
    if let Some(engine) = guard.engine.as_ref() {
        upload_analysis_to_engine(engine, &analysis, -1.0)?;
        guard.last_active_face = -1.0;
    }
    guard.last_geometry_sig.clear();
    guard.students.clear();
    guard.analysis = Some(analysis);
    Ok(())
}

pub(crate) fn apply_dcp_to_session(
    guard: &mut Session,
    dcp_path: Option<&str>,
    amount: f32,
) -> anyhow::Result<bool> {
    let amt_i = amount.round().clamp(0.0, 200.0) as i32;
    let cleaned = dcp_path.map(str::trim).filter(|s| !s.is_empty());
    let target_key = cleaned.map(|p| (p.to_string(), amt_i));
    if guard.active_dcp_key == target_key {
        return Ok(false);
    }
    let Some(base) = guard.current_decoded.clone() else {
        guard.active_dcp_key = target_key;
        return Ok(false);
    };

    let profiled = match target_key.as_ref() {
        None => None,
        Some((path, amt)) => {
            let prof = if let Some(cached) = guard.dcp_cache.get(path) {
                cached.clone()
            } else {
                let loaded = Arc::new(dcp::load_dcp(Path::new(path))?);
                guard.dcp_cache.insert(path.clone(), loaded.clone());
                loaded
            };
            Some(prof.apply_to_decoded(&base, guard.raw_color_meta.as_ref(), *amt as f32))
        }
    };

    {
        let engine = guard.ensure_engine()?;
        if engine.renderer_state().ok() == Some(pm_render_contract::RendererState::Unavailable) {
            let _ = engine.explicit_retry_renderer();
        }
        if let Some(ref img) = profiled {
            engine.load_source(img)?;
        } else {
            engine.load_source(&base)?;
        }
    }

    if let Some(analysis) = guard.analysis.clone() {
        if let Some(engine) = guard.engine.as_ref() {
            upload_analysis_to_engine(engine, &analysis, -1.0)?;
        }
    }
    guard.active_dcp_key = target_key;
    guard.students.clear();
    guard.last_active_face = -2.0;
    guard.last_geometry_sig.clear();
    guard.last_curves_sig.clear();
    guard.denoise_ready = None;
    Ok(true)
}
