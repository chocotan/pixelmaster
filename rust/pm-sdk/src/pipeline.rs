use super::*;
#[cfg(feature = "wgpu-backend")]
#[path = "raw_owned/mod.rs"]
pub(crate) mod raw_owned;

pub(crate) fn backend_params(session: &Session, params: &AdjustParams) -> AdjustParams {
    #[cfg(feature = "wgpu-backend")]
    if session.uses_bounded_export() { return crate::bounded_export::backend_params(params); }
    let _ = session;
    *params
}

pub(crate) fn ensure_denoise_prepared(
    guard: &mut Session,
    params: &AdjustParams,
) -> anyhow::Result<()> {
    let _lease = guard.cancel.enter(None)?;
    #[cfg(feature = "wgpu-backend")]
    if guard
        .engine
        .as_ref()
        .is_some_and(|engine| engine.backend_identity().backend.starts_with("wgpu-"))
    {
        return raw_owned::ensure(guard, params);
    }
    if params.ai_denoise_amount <= 0.0 {
        return Ok(());
    }
    let decoded = guard
        .doc
        .decoded
        .as_ref()
        .ok_or_else(|| anyhow!("no photograph loaded for AI denoise"))?;
    if decoded.as_shot_wb.is_none() {
        return Err(anyhow!("AI 原生降噪仅支持相机 RAW 原片，非 RAW 图片不支持"));
    }
    let path = guard
        .doc
        .path
        .clone()
        .ok_or_else(|| anyhow!("AI denoise source path is unavailable"))?;
    let (id, revision, width, height) = {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("renderer missing"))?;
        let (id, revision) = engine
            .source_identity()
            .ok_or_else(|| anyhow!("renderer source identity missing"))?;
        let (width, height) = engine
            .source_size()
            .ok_or_else(|| anyhow!("renderer source size missing"))?;
        (id, revision, width, height)
    };
    if guard.sync.denoise_ready == Some((id, revision)) {
        return Ok(());
    }
    guard.configure_ai_runtime()?;
    let model =
        pm_ai::model_paths::resolve_model_file(guard.config.models()?, "rawnind_bayer.onnx");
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
            .ok_or_else(|| anyhow!("renderer missing"))?;
        let result = executor.run_bayer_job(
            engine.as_ref(),
            id,
            revision,
            &raw,
            crop,
            guard.cancel.operation_flag().as_ref(),
        );
        guard.cancel.check()?;
        result?;
    }
    guard.cancel.check()?;
    guard.sync.denoise_ready = Some((id, revision));
    Ok(())
}

pub(crate) fn run_with_renderer_retry<T>(
    guard: &mut Session,
    params: &AdjustParams,
    op: impl Fn(&dyn RenderBackend) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    guard.cancel.check()?;
    let was_unavailable = {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("renderer missing"))?;
        if engine.renderer_state().ok() == Some(pm_render_contract::RendererState::Unavailable) {
            engine.explicit_retry_renderer()?;
            true
        } else {
            false
        }
    };
    if was_unavailable {
        guard.sync.denoise_ready = None;
    }
    ensure_denoise_prepared(guard, params)?;
    guard.cancel.check()?;
    let first_err = {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("renderer missing"))?;
        match op(engine.as_ref()) {
            Ok(val) => { guard.cancel.check()?; return Ok(val); }
            Err(err) if err.is::<SdkCancellation>() => return Err(err),
            Err(err) => err,
        }
    };
    guard.cancel.check()?;
    {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("renderer missing"))?;
        engine
            .explicit_retry_renderer()
            .map_err(|retry_err| anyhow!("{first_err}; retry failed: {retry_err}"))?;
    }
    guard.sync.denoise_ready = None;
    ensure_denoise_prepared(guard, params)?;
    let engine = guard
        .engine
        .as_ref()
        .ok_or_else(|| anyhow!("renderer missing"))?;
    op(engine.as_ref()).map_err(|second| anyhow!("{first_err}; retry failed: {second}"))
}

pub(crate) fn geometry_sig(params: &AdjustParams) -> Vec<f32> {
    let mut sig = vec![params.active_face];
    sig.extend(crate::masks::liquify_params_from_adjust(params).as_sig_vec());
    sig
}

pub(crate) fn apply_curves_if_changed(
    state: &mut Session,
    curves: &CurveBank,
    local_curves: &HashMap<u8, CurveBank>,
) -> anyhow::Result<()> {
    #[cfg(feature = "wgpu-backend")]
    if state.sync.raw_owned.has_source() {
        // A cached RGBA frame must not bypass input/device/auxiliary publication guards.
        state.sync.base_preview_cache = None;
    }
    let ordered: std::collections::BTreeMap<_, _> = local_curves.iter().collect();
    let sig = serde_json::to_string(&(curves, ordered))?;
    if sig == state.sync.last_curves_sig {
        return Ok(());
    }
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| anyhow!("renderer missing"))?;
    for (channel, points) in curves.iter().enumerate() {
        engine.set_curve_points(channel as u8, points)?;
    }
    for record in &state.sync.last_local_curve_keys {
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
    state.sync.last_local_curve_keys = local_curves.keys().copied().collect();
    state.sync.last_curves_sig = sig;
    Ok(())
}

pub(crate) fn upload_analysis_to_engine(
    engine: &dyn RenderBackend,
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
        engine.set_selected_face_mask_rgba(w, h, &rgba, active_face)?;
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
        warnings: Vec::new(),
    }
}

/// Make `analysis` the session's current analysis: upload every sidecar for
/// all faces and reset the per-render caches so the next render re-applies
/// the active face and geometry exactly as after a fresh analysis.
pub(crate) fn install_analysis(
    guard: &mut Session,
    analysis: Arc<PhotoAnalysis>,
) -> anyhow::Result<()> {
    guard.cancel.check()?;
    let analysis_payload_key = crate::snapshot::analysis_payload_key(&analysis);
    guard.cancel.check()?;
    if let Some(engine) = guard.engine.as_ref() {
        upload_analysis_to_engine(engine.as_ref(), &analysis, -1.0)?;
        guard.sync.last_active_face = -1.0;
    }
    guard.sync.last_geometry_sig.clear();
    guard.retouch.clear();
    guard.events.emit(DomainEvent::RetouchInvalidated {
        reason: "analysis_installed",
    });
    guard.events.emit(DomainEvent::AnalysisInstalled {
        faces: analysis.context.faces.len() as u32,
        poses: analysis.context.poses.len() as u32,
        from_cache: false,
    });
    guard.doc.analysis = Some(analysis);
    guard.doc.analysis_payload_key = Some(analysis_payload_key);
    guard.sync.base_preview_cache = None;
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
    let target_stamp = cleaned.map(|p| source_stamp(Path::new(p))).transpose()?;
    if guard.sync.active_dcp_key == target_key && guard.sync.active_dcp_stamp == target_stamp {
        return Ok(false);
    }
    let Some(base) = guard.doc.decoded.clone() else {
        guard.sync.active_dcp_key = target_key;
        guard.sync.active_dcp_stamp = target_stamp;
        return Ok(false);
    };

    let profiled = match target_key.as_ref() {
        None => None,
        Some((path, amt)) => {
            let cached = (guard.sync.active_dcp_stamp == target_stamp
                && guard
                    .sync
                    .active_dcp_key
                    .as_ref()
                    .is_some_and(|(active, _)| active == path))
            .then(|| guard.sync.dcp_cache.get(path).cloned())
            .flatten();
            let loaded = match cached {
                Some(profile) => profile,
                None => Arc::new(dcp::load_dcp(Path::new(path))?),
            };
            guard.sync.dcp_cache.insert(path.clone(), loaded.clone());
            Some(Arc::new(loaded.apply_to_decoded(
                &base,
                guard.doc.raw_color_meta.as_ref(),
                *amt as f32,
            )))
        }
    };

    if cleaned.map(|p| source_stamp(Path::new(p))).transpose()? != target_stamp {
        bail!("DCP profile changed while developing the source; retry");
    }
    guard.cancel.check()?;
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

    #[cfg(feature = "wgpu-backend")]
    guard.sync.raw_owned.source_loaded(profiled.unwrap_or(base));
    guard.sync.active_dcp_key = target_key;
    guard.sync.active_dcp_stamp = target_stamp;
    guard.sync.denoise_ready = None;
    guard.sync.base_preview_cache = None;
    if let Some(analysis) = guard.doc.analysis.clone() {
        if let Some(engine) = guard.engine.as_ref() {
            upload_analysis_to_engine(engine.as_ref(), &analysis, -1.0)?;
        }
    }
    guard.retouch.clear();
    guard.events.emit(DomainEvent::RetouchInvalidated {
        reason: "dcp_profile_changed",
    });
    guard.sync.last_active_face = -2.0;
    guard.sync.last_geometry_sig.clear();
    guard.sync.last_curves_sig.clear();
    guard.sync.denoise_ready = None;
    Ok(true)
}
