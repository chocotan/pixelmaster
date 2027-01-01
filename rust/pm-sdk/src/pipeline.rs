use super::*;
#[cfg(feature = "wgpu-backend")]
#[path = "raw_owned/mod.rs"]
pub(crate) mod raw_owned;

pub(crate) fn uses_wgpu_backend(session: &Session) -> bool {
    session.engine.as_ref().is_some_and(|engine| engine.backend_identity().backend.starts_with("wgpu-"))
}

/// WGPU receives native controls only; the SDK composes model stages and overlays separately.
pub(crate) fn backend_params(session: &Session, params: &AdjustParams) -> AdjustParams {
    if !cfg!(feature = "wgpu-backend") || !uses_wgpu_backend(session) {
        return *params;
    }
    let d = AdjustParams::default();
    let params = retouch::without_retouch_model_params(*params, false, false, false, false);
    let relight_anchor = if params.is_relight_active() {
        params.relight_anchor.or(session.sync.active_relight_anchor)
    } else {
        params.relight_anchor
    };
    AdjustParams {
        relight_anchor,
        hair_color_catalog: d.hair_color_catalog,
        hair_color_preset: d.hair_color_preset, hair_color_amount: d.hair_color_amount,
        skin_picker_amount: d.skin_picker_amount, skin_picker_r: d.skin_picker_r,
        skin_picker_g: d.skin_picker_g, skin_picker_b: d.skin_picker_b,
        makeup_presets: None,
        makeup_lip_color: d.makeup_lip_color, makeup_lip_amount: d.makeup_lip_amount,
        makeup_blush_color: d.makeup_blush_color, makeup_blush_amount: d.makeup_blush_amount,
        makeup_contact_preset: d.makeup_contact_preset, makeup_contact_amount: d.makeup_contact_amount,
        makeup_theme: d.makeup_theme, makeup_theme_amount: d.makeup_theme_amount,
        ..params
    }
}

pub(crate) fn ensure_denoise_prepared(
    guard: &mut Session,
    params: &AdjustParams,
) -> anyhow::Result<()> {
    #[cfg(feature = "wgpu-backend")]
    let retained = guard.sync.raw_owned.has_source();
    #[cfg(not(feature = "wgpu-backend"))]
    let retained = false;
    if params.ai_denoise_amount <= 0.0 && !retained {
        return ensure_denoise_prepared_inner(guard, params);
    }
    let scope = pm_render_contract::raw_timing::RawRequestScope::start();
    let result = ensure_denoise_prepared_inner(guard, params);
    let timing = scope.finish(result.is_ok());
    guard.record_raw_prepare_timings(timing);
    result
}

fn rawnind_model_digest(model: &Path) -> anyhow::Result<[u8; 32]> {
    let mut digest = pm_cache::FileStamp::from_path(model)
        .with_context(|| format!("stat RawNIND model {}", model.display()))?
        .digest();
    if let Some(ext) = crate::cache_hub::external_weights_candidate(model) {
        let ext_digest = pm_cache::FileStamp::from_path(&ext)
            .with_context(|| format!("stat RawNIND external weights {}", ext.display()))?
            .digest();
        let mut combined = [0u8; 64];
        combined[..32].copy_from_slice(&digest);
        combined[32..].copy_from_slice(&ext_digest);
        digest = pm_cache::sha256_bytes(&combined);
    }
    Ok(digest)
}

fn ensure_denoise_prepared_inner(
    guard: &mut Session,
    params: &AdjustParams,
) -> anyhow::Result<()> {
    let _lease = guard.cancel.enter(None)?;
    #[cfg(feature = "wgpu-backend")]
    if uses_wgpu_backend(guard) {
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
    let model = ModelCatalogSnapshot::capture_runtime()?
        .verified_runtime_path(guard.config.models()?, "rawnind_bayer")?;
    let model_digest = rawnind_model_digest(&model)?;
    if guard.sync.denoise_ready == Some((id, revision, model_digest)) {
        return Ok(());
    }
    guard.configure_ai_runtime()?;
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
    anyhow::ensure!(
        rawnind_model_digest(&model)? == model_digest,
        "RawNIND model changed during denoise; retry"
    );
    guard.sync.denoise_ready = Some((id, revision, model_digest));
    Ok(())
}

fn recover_headless_renderer_after_device_loss(
    guard: &mut Session,
    gen_before: u64,
) -> anyhow::Result<()> {
    let gpu = guard.cache_hub.gpu_coordinator();
    if gpu.device_generation() == gen_before {
        gpu.device_lost();
    }
    let evicted_analysis =
        crate::runtime::analysis_models::unload_stale_device_generation_analysis_models(&gpu);
    let evicted_retouch = guard.retouch_pool.unload_stale_device_generation(&gpu);
    let new_gen = gpu.device_generation();

    // Isolate the lost device completely before creating the replacement renderer.
    guard.engine = None;
    guard.sync.gingiva_key = None;
    let (fresh, path) = guard.config.spawn()?;
    guard
        .cache_hub
        .update_gpu_device_identity(fresh.backend_identity())?;
    #[cfg(feature = "wgpu-backend")]
    fresh.set_node_cache_coordinator(Some(guard.materials.cache.clone()))?;
    guard
        .retouch_pool
        .ensure_reclaim_hook(&guard.cache_hub.gpu_coordinator());
    guard.engine = Some(fresh);
    guard.worker_path = path;

    // Rehydrate verified host materials only (never borrow old-generation GPU state).
    let saved_dcp = guard.sync.active_dcp_key.clone();
    let saved_dcp_wb = guard.sync.active_dcp_wb;
    guard.sync.active_dcp_key = None;
    guard.sync.active_dcp_wb = None;
    guard.sync.active_dcp_stamp = None;
    guard.sync.denoise_ready = None;
    guard.sync.base_preview_cache = None;
    guard.sync.last_active_face = -2.0;
    guard.sync.last_makeup_protect = false;
    guard.sync.last_geometry_sig.clear();
    guard.sync.body_support_sig.clear();
    guard.sync.gpu_warp_deferred = false;
    guard.sync.last_optical_lut_sig = None;
    guard.sync.last_optical_request = None;
    guard.sync.active_optical_lut = None;
    guard.sync.last_curves_sig.clear();
    guard.sync.active_luts = Default::default();
    guard.sync.last_local_pro_grading_sig = None;
    guard.sync.last_global_lut_path = None;
    guard.sync.last_ai_color_match_key = None;
    guard.sync.last_global_curves = None;
    guard.sync.last_local_curves.clear();

    if let Some((dcp_path, dcp_amt)) = saved_dcp {
        let (k_ov, t_ov) = saved_dcp_wb
            .map(|(k, t)| (Some(k as f32), Some(t as f32)))
            .unwrap_or((None, None));
        let _ = apply_dcp_to_session_with_wb(guard, Some(&dcp_path), dcp_amt as f32, k_ov, t_ov)?;
        if let Some(engine) = guard.engine.as_ref() {
            engine.set_creative_look_source(
                guard.doc.path.as_deref(),
                guard.doc.raw_color_meta.as_ref(),
            )?;
        }
    } else if let Some(decoded) = guard.doc.decoded.clone() {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("renderer missing after recovery"))?;
        engine.load_source(&decoded)?;
        engine.set_creative_look_source(
            guard.doc.path.as_deref(),
            guard.doc.raw_color_meta.as_ref(),
        )?;
        #[cfg(feature = "wgpu-backend")]
        guard.sync.raw_owned.source_loaded(decoded);
        if let Some(analysis) = guard.doc.analysis.clone() {
            upload_analysis_to_engine(engine.as_ref(), &analysis, -1.0, guard.doc.decoded.as_deref())?;
        }
    }
    pm_ai::portrait_trace::event("renderer_device_loss_recovery", || {
        serde_json::json!({
            "old_generation": gen_before,
            "new_generation": new_gen,
            "evicted_analysis_slots": evicted_analysis,
            "evicted_retouch_slots": evicted_retouch,
            "rehydrated_source": guard.doc.decoded.is_some(),
            "rehydrated_analysis": guard.doc.analysis.is_some(),
        })
    });
    Ok(())
}

pub(crate) fn run_with_renderer_retry<T>(
    guard: &mut Session,
    params: &AdjustParams,
    op: impl Fn(&dyn RenderBackend) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    guard.cancel.check()?;
    let gen_before = guard.cache_hub.gpu_coordinator().device_generation();
    let unavailable_retry = {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("renderer missing"))?;
        if engine.renderer_state().ok() == Some(pm_render_contract::RendererState::Unavailable) {
            Some(engine.explicit_retry_renderer())
        } else {
            None
        }
    };
    let was_unavailable = match unavailable_retry {
        None => false,
        Some(Ok(())) => true,
        Some(Err(err)) => {
            if guard.owns_renderer
                && uses_wgpu_backend(guard)
                && pm_ai::session::is_cuda_device_loss_message(&format!("{err:#}"))
            {
                recover_headless_renderer_after_device_loss(guard, gen_before)?;
                true
            } else {
                return Err(err);
            }
        }
    };
    if was_unavailable {
        restore_skin_texture(guard)?;
        guard.sync.denoise_ready = None;
    }
    ensure_denoise_prepared(guard, params)?;
    guard.cancel.check()?;
    let first_err = {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("renderer missing"))?;
        let readback_before=engine.readback_ms_total();
        engine.set_cancellation_flag(Some(guard.cancel.operation_flag()));
        let backend_started = Instant::now();
        let result = op(engine.as_ref());
        engine.set_cancellation_flag(None);
        let elapsed=backend_started.elapsed().as_secs_f64()*1000.0;
        let readback=readback_before.zip(engine.readback_ms_total()).map(|(before,after)|(after-before).max(0.0));
        record_backend_timings(guard,elapsed,readback);
        match result {
            Ok(val) => { guard.cancel.check()?; return Ok(val); }
            Err(err) if err.is::<SdkCancellation>() => return Err(err),
            Err(err) => err,
        }
    };
    guard.cancel.check()?;
    let retry_result = {
        let engine = guard
            .engine
            .as_ref()
            .ok_or_else(|| anyhow!("renderer missing"))?;
        engine.explicit_retry_renderer()
    };
    if let Err(retry_err) = retry_result {
        let device_lost = pm_ai::session::is_cuda_device_loss_message(&format!("{first_err:#}"))
            || pm_ai::session::is_cuda_device_loss_message(&format!("{retry_err:#}"))
            || guard.cache_hub.gpu_coordinator().device_generation() != gen_before;
        if guard.owns_renderer && uses_wgpu_backend(guard) && device_lost {
            recover_headless_renderer_after_device_loss(guard, gen_before)
                .map_err(|rec_err| anyhow!("{first_err}; retry failed: {rec_err}"))?;
        } else {
            return Err(anyhow!("{first_err}; retry failed: {retry_err}"));
        }
    }
    restore_skin_texture(guard)?;
    guard.sync.denoise_ready = None;
    ensure_denoise_prepared(guard, params)?;
    let engine = guard
        .engine
        .as_ref()
        .ok_or_else(|| anyhow!("renderer missing"))?;
    let readback_before=engine.readback_ms_total();
    engine.set_cancellation_flag(Some(guard.cancel.operation_flag()));
    let backend_started = Instant::now();
    let result = op(engine.as_ref()).map_err(|second| anyhow!("{first_err}; retry failed: {second}"));
    engine.set_cancellation_flag(None);
    let elapsed=backend_started.elapsed().as_secs_f64()*1000.0;
    let readback=readback_before.zip(engine.readback_ms_total()).map(|(before,after)|(after-before).max(0.0));
    record_backend_timings(guard,elapsed,readback);
    result
}

pub(crate) fn record_backend_timings(session:&mut Session,elapsed:f64,readback:Option<f64>) {
    let is_wgpu = uses_wgpu_backend(session);
    let timings=&mut session.diagnostics.timings;
    timings.backend_wall_ms+=elapsed;
    if let Some(engine)=&session.engine {
        timings.device_name=Some(engine.backend_identity().name.clone());
        if let Some((hits, dispatches, _bypasses, dirty)) = engine.graph_stats() {
            timings.gpu_hits = Some(timings.gpu_hits.unwrap_or(0) + hits);
            timings.gpu_dispatches = Some(timings.gpu_dispatches.unwrap_or(0) + dispatches);
            timings.gpu_dirty_mask = Some(timings.gpu_dirty_mask.unwrap_or(0) | dirty);
        }
        if is_wgpu {
            if let Some(readback)=readback {
                timings.wgpu_ms=Some(timings.wgpu_ms.unwrap_or(0.)+(elapsed-readback).max(0.));
                timings.readback_ms=Some(timings.readback_ms.unwrap_or(0.)+readback);
            }
        }
    }
}

pub(crate) fn geometry_sig(params: &AdjustParams) -> Vec<f32> {
    let mut sig = vec![
        params.active_face,
        params.role_beauty_enabled,
        f32::from(params.active_role_filter),
    ];
    for &ov in &params.face_role_overrides {
        sig.push(f32::from(ov));
    }
    sig.extend(crate::masks::liquify_params_from_adjust(params).as_sig_vec());
    sig
}

pub(crate) fn geometry_sidecar_required(params: &AdjustParams) -> bool {
    static DEFAULT_SIG: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    let default_sig = DEFAULT_SIG.get_or_init(|| geometry_sig(&AdjustParams::default()));
    geometry_sig(params)
        .iter()
        .map(|v| v.to_bits())
        .ne(default_sig.iter().map(|v| v.to_bits()))
}

pub(crate) fn apply_curves_if_changed(
    state: &mut Session,
    curves: &CurveBank,
    local_curves: &HashMap<u8, CurveBank>,
) -> anyhow::Result<()> {
    let ordered: std::collections::BTreeMap<_, _> = local_curves.iter().collect();
    let sig = format!("{:016x}",crate::structured_hash::structured_hash(&(curves,ordered))?);
    if sig == state.sync.last_curves_sig {
        return Ok(());
    }
    // A cached RGBA frame must not bypass input/device/auxiliary publication guards.
    // RAW-owned sources disable this cache at the preview boundary.
    state.sync.base_preview_cache = None;
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| anyhow!("renderer missing"))?;
    let identity_pts: &[(f32, f32)] = &[(0.0, 0.0), (1.0, 1.0)];
    for (channel, points) in curves.iter().enumerate() {
        let changed = state
            .sync
            .last_global_curves
            .as_ref()
            .is_none_or(|prev| prev[channel] != *points);
        if changed {
            engine.set_curve_points(channel as u8, points)?;
        }
    }
    for (record, prev_bank) in &state.sync.last_local_curves {
        if !local_curves.contains_key(record) {
            for (channel, prev_pts) in prev_bank.iter().enumerate() {
                if prev_pts.as_slice() != identity_pts {
                    engine.set_local_curve_points(*record, channel as u8, identity_pts)?;
                }
            }
        }
    }
    for (record, bank) in local_curves {
        let prev_bank = state.sync.last_local_curves.get(record);
        for (channel, points) in bank.iter().enumerate() {
            let prev_pts = prev_bank
                .map(|b| b[channel].as_slice())
                .unwrap_or(identity_pts);
            if points.as_slice() != prev_pts {
                engine.set_local_curve_points(*record, channel as u8, points)?;
            }
        }
    }
    state.sync.last_global_curves = Some(curves.clone());
    state.sync.last_local_curves = local_curves.clone();
    state.sync.last_curves_sig = sig;
    Ok(())
}

// Changed grading material invalidates only pixels downstream of L2. In
// particular, model deltas and geometric/semantic caches remain reusable.
fn invalidate_graded_frames(state: &mut Session) {
    state.sync.base_preview_cache = None;
    state.sync.base_preview_artifact = None;
    state.retouch.cached_live_l3 = None;
    state.retouch.cached_display_source = None;
    state.retouch.interactive_warp_base = None;
    state.retouch.clear_zoom_material();
}

pub(crate) fn sync_grading_inputs(
    state: &mut Session,
    bank: &pm_engine::local_pro_grading::LocalProGradingBank,
    luts: crate::lut_inputs::LutInputs,
) -> anyhow::Result<()> {
    let sig = crate::structured_hash::structured_hash(bank)?;
    let local_changed = state.sync.last_local_pro_grading_sig != Some(sig)
        || state.sync.active_luts.local != luts.local;
    if !local_changed && state.sync.active_luts == luts {
        return Ok(());
    }
    invalidate_graded_frames(state);
    if state.sync.active_luts != luts {
        state.invalidate_global_histogram();
    }
    if local_changed {
        // A replacement racing the upload must not be recorded as resident.
        state.sync.last_local_pro_grading_sig = None;
        let engine = state.engine.as_ref().context("renderer missing")?;
        engine.set_local_pro_grading(bank)?;
        if luts.local.is_some() {
            anyhow::ensure!(pm_engine::cube_lut::local_lut_digest(bank)? == luts.local,
                "local LUT changed during upload");
        }
        state.sync.last_local_pro_grading_sig = Some(sig);
    }
    state.sync.active_luts = luts;
    Ok(())
}

pub(crate) fn apply_global_lut_path_if_changed(
    state: &mut Session,
    path: Option<&Path>,
) -> anyhow::Result<()> {
    let target = path.map(Path::to_path_buf);
    if state.sync.last_global_lut_path.as_ref() == Some(&target) {
        return Ok(());
    }
    state.sync.base_preview_cache = None;
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| anyhow!("renderer missing"))?;
    engine.set_global_lut_path(target.as_deref())?;
    state.sync.last_global_lut_path = Some(target);
    Ok(())
}

/// Return true for a content-identical reference on both cold and cached calls.
/// The caller must bypass the statistics fallback as well as the AI sidecar.
pub(crate) fn apply_ai_color_match_if_changed(
    state: &mut Session,
    ref_path: Option<&Path>,
    strength: f32,
) -> anyhow::Result<bool> {
    let target_ref = (strength > 1e-4)
        .then_some(ref_path)
        .flatten()
        .map(Path::to_path_buf);
    let ref_sha = target_ref
        .as_deref()
        .filter(|p| p.is_file())
        .and_then(|p| state.cache_hub.source_sha256(p).ok());
    let key = (ref_sha.and(state.doc.source_sha256), ref_sha);
    let self_reference = ref_sha.is_some() && key.0 == ref_sha;
    if state.sync.last_ai_color_match_key.as_ref() == Some(&key) {
        return Ok(self_reference);
    }
    invalidate_graded_frames(state);
    let sidecar = match (
        state.doc.source_sha256,
        ref_sha,
        target_ref.as_ref(),
        state.doc.decoded.as_deref(),
    ) {
        (Some(src_sha), Some(r_sha), Some(ref_p), Some(decoded)) if !self_reference => {
            let cache_key = (src_sha, r_sha);
            if let Some(hit) = state.sync.ai_color_match_cache.get(&cache_key) {
                Some(hit.clone())
            } else {
                let model_path = state
                    .config
                    .models_dir
                    .as_deref()
                    .map(|dir| pm_ai::model_paths::resolve_model_file(dir, "ai_color_match"));
                if let Some(model_path) = model_path.filter(|p| p.is_file()) {
                    if state.tools.ai_color_matcher.is_none() {
                        if let Some(model_str) = model_path.to_str() {
                            if let Ok(matcher) = pm_ai::ai_color_match::AiColorMatcher::new(model_str) {
                                state.tools.ai_color_matcher = Some(matcher);
                            }
                        }
                    }
                    if let Some(matcher) = state.tools.ai_color_matcher.as_mut() {
                        match matcher.match_decoded_and_file(decoded, ref_p) {
                            // Never cache pixels decoded after a reference replacement
                            // under the digest of the previous file.
                            Ok(data) if state.cache_hub.source_sha256(ref_p).ok() == Some(r_sha) => {
                                if state.sync.ai_color_match_cache.len() >= 16 {
                                    state.sync.ai_color_match_cache.clear();
                                }
                                state.sync.ai_color_match_cache.insert(cache_key, data.clone());
                                Some(data)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        }
        _ => None,
    };
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| anyhow!("renderer missing"))?;
    engine.set_ai_color_match_sidecar(sidecar)?;
    state.sync.last_ai_color_match_key = Some(key);
    Ok(self_reference)
}

fn restore_skin_texture(guard: &Session) -> anyhow::Result<()> {
    if let Some(published) = &guard.sync.skin_texture {
        guard.engine.as_ref().context("renderer unavailable")?
            .set_skin_texture_bank(Some(&published.bank))?;
    }
    Ok(())
}

/// Return whether the portrait resource was replaced. S6 still needs a face
/// binding for landmark-only analysis, but that must not invent skin coverage.
pub(crate) fn upload_selected_portrait(
    engine: &dyn RenderBackend,
    analysis: &PhotoAnalysis,
    active_face: f32,
    decoded: Option<&pm_engine::DecodedImage>,
    makeup_protect: bool,
) -> anyhow::Result<bool> {
    let eyes = masks::build_eyelight_bank(analysis);
    let mask =
        masks::build_portrait_mask_rgba_protected(analysis, active_face, decoded, makeup_protect);
    if let Some((w, h, rgba)) = &mask {
        engine.set_selected_face_mask_rgba(*w, *h, rgba, active_face)?;
    } else if eyes.is_some() {
        engine.set_selected_face_mask_rgba(1, 1, &[0; 4], active_face)?;
    }
    engine.set_eyelight_bank(eyes.as_ref())?;
    Ok(mask.is_some() || eyes.is_some())
}

pub(crate) fn upload_analysis_to_engine(
    engine: &dyn RenderBackend,
    analysis: &PhotoAnalysis,
    active_face: f32,
    decoded: Option<&pm_engine::DecodedImage>,
) -> anyhow::Result<()> {
    let atlas = masks::build_hlf_atlas(analysis, active_face, decoded, false);
    upload_analysis_with_atlas(engine, analysis, active_face, decoded, atlas.as_ref())
}

fn upload_analysis_with_atlas(
    engine: &dyn RenderBackend,
    analysis: &PhotoAnalysis,
    active_face: f32,
    decoded: Option<&pm_engine::DecodedImage>,
    atlas: Option<&masks::HlfAtlas>,
) -> anyhow::Result<()> {
    if let (Some(bank), w, h) = (
        analysis.local_tone_bank.as_deref(),
        analysis.proxy_width,
        analysis.proxy_height,
    ) {
        if w > 0 && h > 0 {
            let layout = analysis.bank().context("invalid semantic bank")?.channels();
            engine.set_local_mask_bank(w, h, layout as u16, bank)?;
        }
    }
    upload_selected_portrait(engine, analysis, active_face, decoded, false)?;
    if let Some(atlas) = atlas {
        engine.set_hlf_data(atlas.width, atlas.height, &atlas.rgba, &atlas.regions, true)?;
    }
    if let Some(decoded) = decoded {
        // Catchlight ROIs are resolution independent: preview and tiled export share one bank.
        let bank = masks::build_eye_highlight_bank(analysis, decoded);
        engine.set_eye_highlight_bank(bank.as_ref())?;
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
    let face_roles = pm_ai::person_role::roles_for_analysis(analysis);
    pm_ai::person_role::record_active_photo_roles(face_roles.clone());
    let active_relight_anchor = (!analysis.context.faces.is_empty())
        .then(|| crate::overlays::relight::relight_anchor_for_analysis(Some(analysis), -1.0));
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
        slot_faces: analysis.slot_faces().to_vec(),
        face_roles,
        active_relight_anchor,
    }
}

/// Make `analysis` the session's current analysis: upload every sidecar for
/// all faces and reset the per-render caches so the next render re-applies
/// the active face and geometry exactly as after a fresh analysis.
#[cfg(test)]
pub(crate) fn install_analysis(
    guard: &mut Session,
    analysis: Arc<PhotoAnalysis>,
) -> anyhow::Result<()> {
    guard.cancel.check()?;
    let analysis_payload_key = crate::snapshot::analysis_payload_key_for_handle(&analysis);
    install_analysis_with_payload_key(guard, analysis, analysis_payload_key, || Ok(()))
}

pub(crate) fn install_analysis_with_payload_key(
    guard: &mut Session,
    analysis: Arc<PhotoAnalysis>,
    analysis_payload_key: String,
    publish: impl FnOnce() -> Result<()>,
) -> anyhow::Result<()> {
    guard.cancel.check()?;
    pm_ai::warp::register_analysis_warp_identity(&analysis);
    crate::overlays::register_analysis_handle(&analysis);
    if let (Some(models_dir), Some(decoded)) = (
        guard.config.models_dir.as_deref(),
        guard.doc.decoded.as_deref(),
    ) {
        if let Some(ort_lib) = guard.config.ort_library.as_deref() {
            let _ = pm_ai::session::configure_ort_library(ort_lib);
        }
        let roles = pm_ai::person_role::ensure_analysis_roles(models_dir, decoded, &analysis);
        pm_ai::person_role::record_active_photo_roles(roles);
    }
    let gingiva = guard.new_gingiva_install(analysis.context.faces.len())?;
    if guard.doc.analysis.is_some() && guard.doc.analysis_payload_key.as_ref()==Some(&analysis_payload_key) {
        publish()?;
        guard.events.emit(DomainEvent::AnalysisInstalled {
            faces:analysis.context.faces.len() as u32,poses:analysis.context.poses.len() as u32,from_cache:false,
        });
        guard.doc.gingiva = gingiva;
        guard.doc.hair.reinstalled();
        guard.sync.base_preview_cache = None;
        guard.sync.base_preview_artifact = None;
        guard.doc.analysis=Some(analysis);
        schedule_installed_analysis_prepare(guard);
        return Ok(());
    }
    if let Some(engine) = guard.engine.as_ref() {
        // GPU sidecars belong to the new source. Only the immutable all-person atlas is reusable.
        let atlas = guard.sync.preview_hlf.get(&analysis).cloned().or_else(|| {
            let atlas = Arc::new(masks::build_hlf_atlas(
                &analysis,
                -1.0,
                guard.doc.decoded.as_deref(),
                false,
            )?);
            let bytes = atlas.rgba.capacity() + atlas.regions.capacity() * std::mem::size_of::<pm_render_contract::semantics::FaceHlfRegion>();
            if guard.config.pipeline_cache_slot == Some(PipelineCacheSlotKind::Ui)
                && bytes as u64 <= guard.cache_hub.ram_budgets().semantic_lru_bytes / 16
            {
                guard.sync.preview_hlf.insert(&analysis, atlas.clone());
            }
            Some(atlas)
        });
        let upload = upload_analysis_with_atlas(engine.as_ref(), &analysis, -1.0, guard.doc.decoded.as_deref(), atlas.as_deref());
        let upload = upload.and_then(|()| engine.set_skin_texture_bank(None));
        if let Err(error) = upload.and_then(|()| publish()) {
            if let Some(old) = guard.doc.analysis.as_ref() {
                if let Err(restore) = upload_analysis_to_engine(engine.as_ref(), old, guard.sync.last_active_face, guard.doc.decoded.as_deref()) {
                    eprintln!("[pm-sdk] restore previous analysis sidecars: {restore:#}");
                }
            }
            if let Err(restore) = restore_skin_texture(guard) {
                guard.sync.skin_texture = None;
                return Err(anyhow!("{error}; skin texture rollback failed: {restore}"));
            }
            return Err(error);
        }
        guard.sync.last_active_face = -1.0;
        guard.sync.last_makeup_protect = false;
    } else {
        publish()?;
    }
    guard.sync.last_geometry_sig.clear();
    guard.sync.body_support_sig.clear();
    guard.sync.gpu_warp_deferred = false;
    guard.retouch.invalidate_active_photo_preserving_l2();
    guard.events.emit(DomainEvent::RetouchInvalidated {
        reason: "analysis_installed",
    });
    guard.events.emit(DomainEvent::AnalysisInstalled {
        faces: analysis.context.faces.len() as u32,
        poses: analysis.context.poses.len() as u32,
        from_cache: false,
    });
    guard.sync.skin_texture = None;
    guard.doc.gingiva = gingiva;
    guard.doc.hair.reinstalled();
    guard.doc.local_ai
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .invalidate_analysis_derived();
    guard.doc.analysis = Some(analysis);
    guard.doc.analysis_payload_key = Some(analysis_payload_key);
    guard.sync.base_preview_cache = None;
    schedule_installed_analysis_prepare(guard);
    Ok(())
}

fn schedule_installed_analysis_prepare(guard: &mut Session) {
    guard.doc.analysis_contract = None;
    if let Some(source_id) = guard.doc.source_sha256 {
        guard.materials.cache.invalidate_analysis(source_id);
    }
    if let Some(analysis) = guard.doc.analysis.as_ref() {
        guard.cache_hub.analysis_component_digest_cached(analysis);
    }
    if let Some(recipe) = guard.latest_recipe.as_ref() {
        if let Err(error) = guard.schedule_retouch_preprocess_for_current_recipe(recipe) {
            // The analysis is already published. Cancellation only stops speculative work.
            if error.is::<SdkCancellation>() { return; }
            eprintln!("[pm-sdk] semantic preparation unavailable: {error:#}");
        }
    }
}

#[allow(dead_code)]
pub(crate) fn apply_dcp_to_session(
    guard: &mut Session,
    dcp_path: Option<&str>,
    amount: f32,
) -> anyhow::Result<bool> {
    apply_dcp_to_session_with_wb(guard, dcp_path, amount, None, None)
}

pub(crate) fn apply_dcp_to_session_with_wb(
    guard: &mut Session,
    dcp_path: Option<&str>,
    amount: f32,
    kelvin_override: Option<f32>,
    tint_override: Option<f32>,
) -> anyhow::Result<bool> {
    let amt_i = amount.round().clamp(0.0, 200.0) as i32;
    let cleaned = dcp_path.map(str::trim).filter(|s| !s.is_empty());
    let target_key = cleaned.map(|p| (p.to_string(), amt_i));
    let requested_wb = kelvin_override
        .filter(|k| k.is_finite() && *k > 0.0)
        .map(|k| {
            (
                k.round().clamp(1500.0, 25000.0) as i32,
                tint_override
                    .filter(|t| t.is_finite())
                    .unwrap_or(0.0)
                    .round()
                    .clamp(-150.0, 150.0) as i32,
            )
        });
    let target_stamp = cleaned.map(|p| source_stamp(Path::new(p))).transpose()?;
    let digest = cleaned.map(|p| guard.cache_hub.dcp_sha256(Path::new(p))).transpose()?;
    let same_profile = guard.doc.dcp_content_sha256 == digest && guard.sync.active_dcp_stamp == target_stamp;
    let cached_multi = cleaned
        .and_then(|p| guard.sync.dcp_cache.get(p))
        .map(|prof| prof.is_multi_illuminant());
    let effective_wb = match (cleaned, cached_multi) {
        (None, _) | (_, Some(false)) => None,
        _ => requested_wb,
    };
    if guard.sync.active_dcp_key == target_key
        && same_profile
        && guard.sync.active_dcp_wb == effective_wb
    {
        return Ok(false);
    }
    let Some(base) = guard.doc.decoded.clone() else {
        guard.sync.active_dcp_key = target_key;
        guard.sync.active_dcp_wb = effective_wb;
        guard.sync.active_dcp_stamp = target_stamp;
        return Ok(false);
    };

    let mut applied_wb = effective_wb;
    let profiled = match target_key.as_ref() {
        None => {
            applied_wb = None;
            None
        }
        Some((path, amt)) => {
            if *amt == 0 {
                applied_wb = None;
                None
            } else {
                let cached = (same_profile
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
                if !loaded.is_multi_illuminant() {
                    applied_wb = None;
                }
                let eff_kelvin = applied_wb.map(|(k, _)| k as f32);
                let eff_tint = applied_wb.map(|(_, t)| t as f32);
                let base_ptr = Arc::as_ptr(&base) as usize;
                let image = if base.is_linear() && *amt <= 100 {
                    let cached_100 =
                        guard
                            .sync
                            .dcp_100_cache
                            .as_ref()
                            .and_then(|(p, d, ptr, wb, img)| {
                                (p == path && *d == digest && *ptr == base_ptr && *wb == applied_wb)
                                    .then(|| img.clone())
                            });
                    let dcp_100 = match cached_100 {
                        Some(img) => img,
                        None => {
                            let full = Arc::new(loaded.apply_to_decoded_with_wb(
                                &base,
                                guard.doc.raw_color_meta.as_ref(),
                                100.0,
                                eff_kelvin,
                                eff_tint,
                            ));
                            guard.sync.dcp_100_cache = Some((
                                path.clone(),
                                digest,
                                base_ptr,
                                applied_wb,
                                full.clone(),
                            ));
                            full
                        }
                    };
                    if *amt == 100 {
                        dcp_100
                    } else {
                        Arc::new(blend_linear_f16_decoded(&base, &dcp_100, *amt as f32 / 100.0))
                    }
                } else {
                    Arc::new(loaded.apply_to_decoded_with_wb(
                        &base,
                        guard.doc.raw_color_meta.as_ref(),
                        *amt as f32,
                        eff_kelvin,
                        eff_tint,
                    ))
                };
                if Some(guard.cache_hub.dcp_sha256(Path::new(path))?) != digest {
                    bail!("DCP profile changed while developing the source; retry");
                }
                guard.sync.dcp_cache.insert(path.clone(), loaded);
                Some(image)
            }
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

    guard.sync.gingiva_key = None;
    #[cfg(feature = "wgpu-backend")]
    guard.sync.raw_owned.source_loaded(profiled.unwrap_or(base));
    guard.doc.dcp_content_sha256 = digest;
    guard.invalidate_global_histogram();
    guard.sync.active_dcp_key = target_key;
    guard.sync.active_dcp_wb = applied_wb;
    guard.sync.active_dcp_stamp = target_stamp;
    guard.sync.denoise_ready = None;
    guard.sync.base_preview_cache = None;
    guard.sync.last_active_face = -2.0;
    guard.sync.last_makeup_protect = false;
    guard.sync.last_geometry_sig.clear();
    guard.sync.body_support_sig.clear();
    guard.sync.gpu_warp_deferred = false;
    guard.sync.last_optical_lut_sig = None;
    guard.sync.last_optical_request = None;
    guard.sync.active_optical_lut = None;
    guard.sync.last_curves_sig.clear();
    // load_source resets both curve banks. Invalidate the per-channel cache too,
    // or unchanged user curves are skipped on the newly developed DCP source.
    guard.sync.last_global_curves = None;
    guard.sync.last_local_curves.clear();
    guard.sync.active_luts = Default::default();
    guard.sync.last_local_pro_grading_sig = None;
    guard.sync.last_global_lut_path = None;
    guard.sync.last_ai_color_match_key = None;
    if let Some(analysis) = guard.doc.analysis.clone() {
        if let Some(engine) = guard.engine.as_ref() {
            upload_analysis_to_engine(engine.as_ref(), &analysis, -1.0, guard.doc.decoded.as_deref())?;
        }
    }
    if guard.sync.skin_texture.is_some() {
        guard.engine.as_ref().context("renderer unavailable")?.set_skin_texture_bank(None)?;
        guard.sync.skin_texture = None;
    }
    guard.events.emit(DomainEvent::RetouchInvalidated {
        reason: "dcp_profile_changed",
    });
    Ok(true)
}

#[inline]
fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 255 {
        return sign | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (frac | 0x0080_0000) >> (1 - e + 13);
        return sign | (m as u16);
    }
    let mant = (frac + 0x0000_1000) >> 13;
    if mant == 0x0400 {
        sign | (((e + 1) as u16) << 10)
    } else {
        sign | ((e as u16) << 10) | (mant as u16)
    }
}

/// Fast multi-threaded linear f16 blend `base + (dcp_100 - base) * k` for `profile_amount` drag.
fn blend_linear_f16_decoded(
    base: &pm_engine::DecodedImage,
    dcp_100: &pm_engine::DecodedImage,
    k: f32,
) -> pm_engine::DecodedImage {
    let src_a = &base.pixels_f16;
    let src_b = &dcp_100.pixels_f16;
    let mut dst = vec![0u8; src_a.len()];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let total_pixels = src_a.len() / 8;
    let chunk_bytes = total_pixels.div_ceil(threads).max(1) * 8;

    std::thread::scope(|scope| {
        for ((ca, cb), cd) in src_a
            .chunks(chunk_bytes)
            .zip(src_b.chunks(chunk_bytes))
            .zip(dst.chunks_mut(chunk_bytes))
        {
            scope.spawn(move || {
                for ((pa, pb), pd) in ca
                    .chunks_exact(8)
                    .zip(cb.chunks_exact(8))
                    .zip(cd.chunks_exact_mut(8))
                {
                    for c in 0..3 {
                        let i = c * 2;
                        let a = crate::decoded_pixels::read_f16_le([pa[i], pa[i + 1]]);
                        let b = crate::decoded_pixels::read_f16_le([pb[i], pb[i + 1]]);
                        let out = f32_to_f16_bits((a + (b - a) * k).max(0.0)).to_le_bytes();
                        pd[i] = out[0];
                        pd[i + 1] = out[1];
                    }
                    pd[6] = pa[6];
                    pd[7] = pa[7];
                }
            });
        }
    });

    pm_engine::DecodedImage {
        width: base.width,
        height: base.height,
        pixels_f16: dst,
        encoding: base.encoding,
        as_shot_wb: base.as_shot_wb,
        format: base.format.clone(),
        exif: base.exif.clone(),
        optical: base.optical.clone(),
    }
}
