use super::*;
use crate::runtime::ExecutionTarget;
use input::{RunningInput, StageInput};
use model::{GpuBudgetDegradeError, ModelRuntime};

/// Expand real post-detection ROIs for an ROI retouch stage and count how many intersect the
/// current cache canvas. Returns `None` when `features::Context` is absent (preserving the
/// existing missing-context error path).
fn expanded_roi_count(
    session: &Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
) -> Option<usize> {
    let cache = match frame.request.view {
        View::Region { .. } => session.retouch.region_caches.last(),
        view => session.retouch.caches[view.slot()].as_ref(),
    }?;
    let ctx = cache.features.as_ref()?;
    let (w, h) = (cache.base.width, cache.base.height);
    let origin = ctx.origin;
    let count = ctx
        .rois(stage.index())
        .iter()
        .filter(|roi| {
            let l = roi.rect[0].saturating_sub(origin[0]);
            let t = roi.rect[1].saturating_sub(origin[1]);
            let r = roi.rect[2].saturating_sub(origin[0]).min(w);
            let b = roi.rect[3].saturating_sub(origin[1]).min(h);
            r > l && b > t
        })
        .count();
    Some(count)
}

pub(super) fn process_stage(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    running: &mut RunningInput,
    runtime: &ModelRuntime,
) -> Result<ProcessedStage> {
    if matches!(stage.spec.id, StageId::HairSmooth | StageId::JawlineEnhance) {
        runtime.begin_stage_miss(session, stage)?;
        StageCache::new(session).invalidate(frame, stage);
        let input = running.prepare(session, frame, stage)?;
        let data = process_native(session, frame, stage.spec.id, None, None, input.rgb)?;
        return Ok(ProcessedStage {
            data, feature_deltas: None, provider: "CPU".into(), fallback: false,
            raw_hit: false, _model: None,
        });
    }
    // Expand real post-detection ROIs BEFORE acquiring ONNX sessions or GPU VRAM.
    // When detection/semantics produced 0 ROIs intersecting this canvas, skip model load entirely.
    if matches!(stage.spec.prepare(), PreparePolicy::RoiMask { .. })
        && stage.spec.id != StageId::Qyd
        && !(stage.spec.id == StageId::Hyq && frame.request.native_hyq())
        && expanded_roi_count(session, frame, stage) == Some(0)
    {
        session.cancel.check()?;
        StageCache::new(session).invalidate(frame, stage);
        let gpu = StageCache::new(session).use_gpu512(
            frame,
            stage,
            matches!(frame.request.view, View::Region { .. }),
        );
        pm_ai::portrait_trace::event("retouch_roi_pruned", || {
            serde_json::json!({
                "stage": stage.spec.id.component_id(),
                "preset": stage.spec.preset.key(),
                "wave": stage.wave,
                "reason": "zero_expanded_rois",
            })
        });
        let data = if gpu {
            StageData::Gpu512(Gpu512Batch {
                full_roi_rects: Vec::new(),
                deltas: Vec::new(),
            })
        } else {
            StageData::Sparse(Vec::new())
        };
        return Ok(ProcessedStage {
            data,
            feature_deltas: Some(Vec::new()),
            provider: "Cached".into(),
            fallback: false,
            raw_hit: false,
            _model: None,
        });
    }
    use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
    let raw = StageCache::new(session).raw_wrinkle_prefix(frame, stage);
    if raw.is_some_and(|(_, hit)| hit) {
        let target = runtime
            .targets_for(frame, stage)
            .first()
            .context("no retouch execution target available")?;
        let generation = target.gpu().device_generation();
        return process_once(session, frame, stage, running, runtime, target, generation, raw);
    }

    runtime.begin_stage_miss(session, stage)?;
    let targets = runtime.targets_for(frame, stage);
    for (target_idx, target) in targets.iter().enumerate() {
        let next_label = targets.get(target_idx + 1).map(ExecutionTarget::display_label);
        let max_attempts = if target.is_gpu() { 1 } else { 0 };
        let mut attempt = 0;
        loop {
            session.cancel.check()?;
            let gpu = target.gpu();
            let generation = gpu.device_generation();
            let result = process_once(session, frame, stage, running, runtime, target, generation, raw);
            let err = match result {
                Ok(processed) => return Ok(processed),
                Err(err) => err,
            };
            if err.is::<crate::SdkCancellation>() {
                return Err(err);
            }
            if !target.is_gpu() {
                return Err(err);
            }
            let err_msg = format!("{err:#}");
            let lost = gpu.device_generation() != generation
                || pm_ai::session::is_cuda_device_loss_message(&err_msg);
            if lost {
                if gpu.device_generation() == generation {
                    gpu.device_lost();
                }
                let evicted = session.retouch_pool.unload_stale_device_generation(gpu);
                session.cancel.check()?;
                let can_retry_same = attempt < max_attempts;
                let event = if can_retry_same {
                    "device_loss_recovery"
                } else if next_label.is_some() {
                    "device_loss_fallback"
                } else {
                    "device_loss_terminal"
                };
                pm_ai::portrait_trace::event(event, || serde_json::json!({
                    "model": stage.spec.preset.key(),
                    "phase": "retouch",
                    "device": target.display_label(),
                    "attempt": attempt + 1,
                    "old_generation": generation,
                    "new_generation": gpu.device_generation(),
                    "evicted_stale_slots": evicted,
                    "next_target": next_label,
                    "reason": err_msg,
                }));
                session.cancel.check()?;
                if can_retry_same {
                    attempt += 1;
                    continue;
                }
                if let Some(next) = &next_label {
                    eprintln!(
                        "[pm-sdk] retouch '{}' {} device lost after retry, degrading to {next}: {err_msg}",
                        stage.spec.preset.key(),
                        target.display_label(),
                    );
                    break;
                }
                bail!("device_loss_terminal: {}: {err_msg}", stage.spec.preset.key());
            }
            let degradable = err.downcast_ref::<GpuBudgetDegradeError>().is_some()
                || pm_ai::session::is_gpu_provider_failure_message(&err_msg);
            if degradable {
                let _ = session
                    .retouch_pool
                    .unload_idle_matching(gpu, |m| !m.session_loaded());
                if let Some(next) = &next_label {
                    eprintln!(
                        "[pm-sdk] retouch '{}' {} unavailable, degrading to {next}: {err_msg}",
                        stage.spec.preset.key(),
                        target.display_label(),
                    );
                    pm_ai::portrait_trace::event("retouch_gpu_fallback", || serde_json::json!({
                        "model": stage.spec.preset.key(),
                        "from": target.display_label(),
                        "to": next,
                        "reason": err_msg,
                    }));
                    break;
                }
            }
            return Err(err);
        }
    }
    bail!(
        "all execution targets exhausted for retouch stage '{}'",
        stage.spec.preset.key()
    )
}

fn process_once(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    running: &mut RunningInput,
    runtime: &ModelRuntime,
    target: &ExecutionTarget,
    generation: u64,
    raw: Option<(u64, bool)>,
) -> Result<ProcessedStage> {
    let raw_hit = raw.is_some_and(|(_, hit)| hit);
    let acquired = if raw_hit {
        session.diagnostics.timings.stage_hits += 1;
        session.diagnostics.detailed.stage_hits += 1;
        session.retouch.touch_model(stage.index());
        None
    } else {
        Some(pm_render_contract::span_timing::measure(
            "retouch.modelAcquire",
            "backend.total",
            || runtime.acquire_for_target(session, frame, stage, target),
        )?)
    };
    StageCache::new(session).invalidate(frame, stage);
    let input = pm_render_contract::span_timing::measure(
        "retouch.stageInput",
        "backend.total",
        || running.prepare(session, frame, stage),
    )?;
    let mut loaded = acquired
        .as_ref()
        .map(|m| {
            m.slot
                .lock()
                .map_err(|_| anyhow::anyhow!("retouch model lock poisoned"))
        })
        .transpose()?;
    let output_services = acquired.as_ref().map(|model| {
        let mut services = crate::execution::ModelOutputServices::new(session.material_cache(), model.key.clone());
        services.observation = Some(crate::execution::request_observation(session).clone());
        services
    });
    let started = Instant::now();
    let cache_before = session.cache_hub.request_cache_timings();
    let arena_before = loaded.as_deref().and_then(Option::as_ref)
        .and_then(RetouchEndpointModel::cuda_arena_stats);
    let inference_before = loaded
        .as_ref()
        .and_then(|g| g.as_ref())
        .map_or(0.0, |m| m.inference_ms());
    // These registered adapters keep numerical postprocessing forward, before publication/consumers.
    let stage_result = match (stage.spec.prepare(), stage.spec.post()) {
        _ if stage.spec.id == StageId::Qyd => {
            let auxiliary = runtime.acquire_qyd_wocan(session, frame, stage, target)?;
            let mut guard = auxiliary.slot.lock().map_err(|_| anyhow::anyhow!("Wocan model lock poisoned"))?;
            let wocan = guard.as_mut().context("missing Wocan model")?;
            let model = loaded.as_deref_mut().and_then(Option::as_mut).context("missing Qyd dual-head model")?;
            process_native(session, frame, StageId::Qyd, Some(model), Some(wocan), input.rgb).map(|data| (data, None))
        }
        _ if stage.spec.id == StageId::Hyq && frame.request.native_hyq() => {
            let model = loaded.as_deref_mut().and_then(Option::as_mut).context("missing HYQ eye model")?;
            process_native(session, frame, StageId::Hyq, Some(model), None, None).map(|data| (data, None))
        }
        (PreparePolicy::RoiMask { .. }, PostPolicy::RoiDelta { .. }) => {
            pm_render_contract::span_timing::measure(
                "retouch.roiStage",
                "backend.total",
                || {
                    // Do not retain a head's worth of 512px flyaway tiles in the
                    // face crop cache, including on error or cancellation.
                    let view = frame.request.view;
                    let saved_hd = if stage.spec.id == StageId::Qsf
                        && matches!(view, View::Preview | View::Comparison)
                    {
                        session.retouch.cache_mut(view)
                            .map(|cache| std::mem::take(&mut cache.native_hd_roi_inputs))
                    } else {
                        None
                    };
                    let result = process_roi(
                        session,
                        frame,
                        stage,
                        &input,
                        loaded.as_deref_mut().and_then(|m| m.as_mut()),
                        output_services.as_ref(),
                        raw.map(|(prefix, _)| prefix),
                        runtime,
                        target,
                    );
                    if let Some(previous) = saved_hd {
                        if let Some(cache) = session.retouch.cache_mut(view) {
                            cache.native_hd_roi_inputs = previous;
                        }
                    }
                    result
                },
            )
            .map(|(data, deltas)| (data, Some(deltas)))
        }
        (PreparePolicy::Aligned142, PostPolicy::TexturedApply127) => {
            let model = loaded
                .as_deref_mut()
                .and_then(|m| m.as_mut())
                .context("retouch model missing after aligned142 pool acquire")?;
            pm_render_contract::span_timing::measure(
                "retouch.aligned142Stage",
                "backend.total",
                || process_native(session, frame, StageId::Textured, Some(model), None, None),
            )
            .map(|data| (data, None))
        }
        (PreparePolicy::SkinMask(_), PostPolicy::TiledDelta) => {
            match loaded
                .as_deref_mut()
                .and_then(|m| m.as_mut())
                .context("retouch model missing after pool acquire")
            {
                Ok(model) => pm_render_contract::span_timing::measure(
                    "retouch.tiledStage",
                    "backend.total",
                    || process_tiled(session, frame, stage, &input, model, runtime, target),
                )
                .map(|data| (data, None)),
                Err(err) => Err(err),
            }
        }
        _ => Err(anyhow::anyhow!(
            "incompatible retouch prepare/post contract for {}",
            stage.spec.preset.key()
        )),
    };
    let (data, feature_deltas) = match stage_result {
        Ok(res) => res,
        Err(err) => {
            // Never allow a failed GPU session to be published as Ready when AcquiredModel drops.
            if target.is_gpu() && !err.is::<crate::SdkCancellation>() {
                let msg = format!("{err:#}");
                if pm_ai::session::is_gpu_provider_failure_message(&msg) {
                    if let Some(model) = loaded.as_deref_mut().and_then(|m| m.as_mut()) {
                        model.unload_session();
                    }
                }
            }
            return Err(err);
        }
    };
    let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
    let inference_after = loaded
        .as_ref()
        .and_then(|g| g.as_ref())
        .map_or(0.0, |m| m.inference_ms());
    let ort_ms = if acquired.is_some() {
        (inference_after - inference_before).max(0.0)
    } else {
        0.0
    };
    if let (Some(acquired), Some(model)) = (acquired.as_ref(), loaded.as_deref().and_then(Option::as_ref)) {
        if ort_ms > 0.0 {
            // ORT is loaded lazily by the adapter. Revalidate the FileStamp identity after
            // inference without re-hashing whole model files from disk.
            let post_digests = (if model.preset() == pm_ai::retouch_endpoint::RetouchPreset::Qyd {
                session.cache_hub.retouch_digests(
                    frame.request.dir.context("missing Qyd model root")?, model.preset(), true,
                )?.context("Qyd pair identity missing after inference")
            } else {
                session.cache_hub.model_digests(model.model_path())
            }).with_context(|| {
                format!(
                    "pinned retouch model '{}' unavailable after inference",
                    model.preset().key()
                )
            })?;
            anyhow::ensure!(
                post_digests
                    == (
                        acquired.key.actual_model_sha256,
                        acquired.key.external_weights_sha256,
                    ),
                "pinned retouch model '{}' changed during inference",
                model.preset().key()
            );
            runtime.calibrate(&acquired.target, generation, &acquired.key, model, arena_before);
        }
    }
    let cache_after = session.cache_hub.request_cache_timings();
    let cache_ms = (cache_after.key_build_ms - cache_before.key_build_ms)
        + (cache_after.restore_ms - cache_before.restore_ms)
        + (cache_after.persist_ms - cache_before.persist_ms);
    session.diagnostics.timings.ort_ms += ort_ms;
    session.diagnostics.detailed.ort_run_ms += ort_ms;
    session.diagnostics.detailed.cpu_resample_ms += (wall_ms - ort_ms - cache_ms).max(0.0);
    let provider = if ort_ms == 0.0 {
        "Cached".into()
    } else if let Some(model) = acquired.as_ref() {
        loaded
            .as_ref()
            .and_then(|g| g.as_ref())
            .and_then(|m| m.execution_provider())
            .map(|p| format!("{p:?}"))
            .unwrap_or_else(|| {
                if model.cpu {
                    "Cpu".into()
                } else {
                    "Cuda".into()
                }
            })
    } else {
        "Cached".into()
    };
    let fallback =
        acquired.as_ref().is_some_and(|m| m.fallback) || (provider == "Cpu" && !runtime.cpu);
    drop(loaded);
    Ok(ProcessedStage {
        data,
        feature_deltas,
        provider,
        fallback,
        raw_hit,
        _model: acquired,
    })
}

/// Populate native full-resolution L1 RGB crops into `cache.native_hd_roi_inputs` for
/// face and hair patches smaller than their model input
/// when `cache.base` is a downscaled preview canvas (`PREVIEW_EDGE`).
fn populate_native_hd_roi_inputs(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
) -> Result<()> {
    if !stage.spec.id.supports_native_hd_roi()
        || !matches!(frame.request.view, View::Preview | View::Comparison)
    {
        return Ok(());
    }
    let Some(edge) = stage.spec.square_edge() else {
        return Ok(());
    };
    let (full_w, full_h) = frame.request.full;
    let mut cpu_reused: Vec<([u32; 4], Arc<SourceRgb>)> = Vec::new();
    let pending: Vec<([u32; 4], [u32; 4])> = {
        let Some(cache) = session.retouch.caches[frame.request.view.slot()].as_ref() else {
            return Ok(());
        };
        let (base_w, base_h) = (cache.base.width, cache.base.height);
        if full_w <= base_w && full_h <= base_h {
            return Ok(());
        }
        let Some(ctx) = cache.features.as_ref() else {
            return Ok(());
        };
        let origin = ctx.origin;
        ctx.rois(stage.index())
            .iter()
            .filter_map(|roi| {
                let rect = [
                    roi.rect[0].saturating_sub(origin[0]),
                    roi.rect[1].saturating_sub(origin[1]),
                    roi.rect[2].saturating_sub(origin[0]).min(base_w),
                    roi.rect[3].saturating_sub(origin[1]).min(base_h),
                ];
                if rect[2] <= rect[0] || rect[3] <= rect[1] {
                    return None;
                }
                if (rect[2] - rect[0]).max(rect[3] - rect[1]) >= edge as u32 {
                    return None;
                }
                if cache.native_hd_roi_inputs.contains_key(&(rect, edge)) {
                    return None;
                }
                // Reuse an already-fetched higher-resolution native HD crop for the same rect
                // (e.g. 1024px Blemish -> 512px Qyg) via fast CPU area downsample, avoiding a
                // redundant GPU region readback.
                if let Some((_, higher)) = cache
                    .native_hd_roi_inputs
                    .iter()
                    .find(|((r, e), _)| *r == rect && *e > edge)
                {
                    if let Ok(down) = downsample_source_rgb_area(higher, edge) {
                        cpu_reused.push((rect, Arc::new(down)));
                        return None;
                    }
                }
                let sx0 = ((rect[0] as f64 * full_w as f64 / base_w as f64).floor() as u32)
                    .min(full_w.saturating_sub(1));
                let sy0 = ((rect[1] as f64 * full_h as f64 / base_h as f64).floor() as u32)
                    .min(full_h.saturating_sub(1));
                let sx1 = ((rect[2] as f64 * full_w as f64 / base_w as f64).ceil() as u32)
                    .clamp(sx0 + 1, full_w);
                let sy1 = ((rect[3] as f64 * full_h as f64 / base_h as f64).ceil() as u32)
                    .clamp(sy0 + 1, full_h);
                if (sx1 - sx0) <= (rect[2] - rect[0]) && (sy1 - sy0) <= (rect[3] - rect[1]) {
                    return None;
                }
                Some((rect, [sx0, sy0, sx1 - sx0, sy1 - sy0]))
            })
            .collect()
    };
    if !cpu_reused.is_empty() {
        if let Some(cache) = session.retouch.caches[frame.request.view.slot()].as_mut() {
            for (rect, rgb) in cpu_reused {
                cache.native_hd_roi_inputs.insert((rect, edge), rgb);
            }
        }
    }
    if pending.is_empty() {
        return Ok(());
    }
    // Ensure neutral curves before rendering L1 native crops (matching `prepare_retouch_base`).
    let neutral_curves = Recipe::default().curves;
    let empty_local = HashMap::new();
    apply_curves_if_changed(session, &neutral_curves, &empty_local)?;
    let l1_p = l1_params(frame.request.params);
    let l1_hp = backend_params(
        session,
        &crate::masks::strip_halide_vertical_stretch_if_pose(
            session.doc.analysis.as_deref(),
            &l1_p,
        ),
    );
    // Cluster spatially adjacent native HD crops (e.g. tiled BodyBlemish) into <= 2200px source
    // regions so GPU L1 readbacks run in 2-3 batches instead of one round-trip per tile.
    let clusters = cluster_native_hd_pending(&pending, 2200);
    let mut prepared = Vec::with_capacity(pending.len());
    for cluster in clusters {
        session.cancel.check()?;
        let [cx, cy, cw, ch] = cluster.source_box;
        let region = run_with_renderer_retry(session, &l1_hp, |engine| {
            super::super::base::render_base_region(engine, cx, cy, cw, ch, &l1_hp)
        })?;
        let reg_w = region.width as usize;
        let reg_h = region.height as usize;
        for &idx in &cluster.indices {
            let (rect, [sx, sy, sw, sh]) = pending[idx];
            let rgb = if cluster.indices.len() == 1 && sx == cx && sy == cy && sw == cw && sh == ch {
                resample_rgba_to_source_rgb(&region.rgba, reg_w, reg_h, edge)?
            } else {
                let ox = (sx - cx) as usize;
                let oy = (sy - cy) as usize;
                let sub_w = (sw as usize).min(reg_w.saturating_sub(ox));
                let sub_h = (sh as usize).min(reg_h.saturating_sub(oy));
                let mut sub_rgba = vec![0u8; sub_w * sub_h * 4];
                for y in 0..sub_h {
                    let src_off = ((oy + y) * reg_w + ox) * 4;
                    let dst_off = y * sub_w * 4;
                    sub_rgba[dst_off..dst_off + sub_w * 4]
                        .copy_from_slice(&region.rgba[src_off..src_off + sub_w * 4]);
                }
                resample_rgba_to_source_rgb(&sub_rgba, sub_w, sub_h, edge)?
            };
            prepared.push((rect, Arc::new(rgb)));
        }
    }
    if let Some(cache) = session.retouch.caches[frame.request.view.slot()].as_mut() {
        for (rect, rgb) in prepared {
            cache.native_hd_roi_inputs.insert((rect, edge), rgb);
        }
    }
    Ok(())
}

struct NativeHdCluster {
    source_box: [u32; 4], // [x, y, w, h]
    indices: Vec<usize>,
}

fn cluster_native_hd_pending(pending: &[([u32; 4], [u32; 4])], max_span: u32) -> Vec<NativeHdCluster> {
    let mut clusters: Vec<NativeHdCluster> = Vec::new();
    for (idx, &(_, [sx, sy, sw, sh])) in pending.iter().enumerate() {
        let sx1 = sx.saturating_add(sw);
        let sy1 = sy.saturating_add(sh);
        let mut best: Option<(usize, u64, [u32; 4])> = None;
        for (ci, c) in clusters.iter().enumerate() {
            let [cx, cy, cw, ch] = c.source_box;
            let nx0 = cx.min(sx);
            let ny0 = cy.min(sy);
            let nx1 = cx.saturating_add(cw).max(sx1);
            let ny1 = cy.saturating_add(ch).max(sy1);
            let nw = nx1 - nx0;
            let nh = ny1 - ny0;
            if nw <= max_span && nh <= max_span {
                let merged_area = nw as u64 * nh as u64;
                let sum_area = cw as u64 * ch as u64 + sw as u64 * sh as u64;
                // Only merge when the bounding box does not waste > 2.2x pixels in empty space.
                if merged_area * 10 <= sum_area * 22 {
                    let overhead = merged_area.saturating_sub(sum_area);
                    if best.is_none_or(|b| overhead < b.1) {
                        best = Some((ci, overhead, [nx0, ny0, nw, nh]));
                    }
                }
            }
        }
        if let Some((ci, _, merged_box)) = best {
            clusters[ci].source_box = merged_box;
            clusters[ci].indices.push(idx);
        } else {
            clusters.push(NativeHdCluster {
                source_box: [sx, sy, sw, sh],
                indices: vec![idx],
            });
        }
    }
    clusters
}

/// Area-averaging downsample from a higher-resolution `SourceRgb` into `edge x edge`.
fn downsample_source_rgb_area(src: &SourceRgb, edge: usize) -> Result<SourceRgb> {
    let (sw, sh) = (src.width(), src.height());
    anyhow::ensure!(sw > 0 && sh > 0 && edge > 0, "invalid SourceRgb downsample");
    let px_in = src.pixels();
    let mut pixels = vec![0.0f32; edge * edge * 3];
    let sx_scale = sw as f64 / edge as f64;
    let sy_scale = sh as f64 / edge as f64;
    pixels.par_chunks_exact_mut(edge * 3).enumerate().for_each(|(y, row)| {
        let y0 = y as f64 * sy_scale;
        let y1 = (y as f64 + 1.0) * sy_scale;
        let iy0 = y0.floor() as usize;
        let iy1 = (y1.ceil() as usize).min(sh);
        for x in 0..edge {
            let x0 = x as f64 * sx_scale;
            let x1 = (x as f64 + 1.0) * sx_scale;
            let ix0 = x0.floor() as usize;
            let ix1 = (x1.ceil() as usize).min(sw);
            let mut sum = [0.0f64; 3];
            let mut wsum = 0.0f64;
            for py in iy0..iy1 {
                let wy = (y1.min(py as f64 + 1.0) - y0.max(py as f64)).max(0.0);
                let row_off = py * sw;
                for px in ix0..ix1 {
                    let w = wy * (x1.min(px as f64 + 1.0) - x0.max(px as f64)).max(0.0);
                    let i = (row_off + px) * 3;
                    sum[0] += w * px_in[i] as f64;
                    sum[1] += w * px_in[i + 1] as f64;
                    sum[2] += w * px_in[i + 2] as f64;
                    wsum += w;
                }
            }
            let inv = if wsum > 0.0 { (1.0 / wsum) as f32 } else { 0.0 };
            row[x * 3] = (sum[0] as f32 * inv).clamp(0.0, 1.0);
            row[x * 3 + 1] = (sum[1] as f32 * inv).clamp(0.0, 1.0);
            row[x * 3 + 2] = (sum[2] as f32 * inv).clamp(0.0, 1.0);
        }
    });
    SourceRgb::new(edge, edge, pixels)
}

/// Area-averaging downsample (or bilinear upsample) from an RGBA region into `edge x edge` `SourceRgb`.
fn resample_rgba_to_source_rgb(rgba: &[u8], sw: usize, sh: usize, edge: usize) -> Result<SourceRgb> {
    anyhow::ensure!(sw > 0 && sh > 0 && edge > 0 && rgba.len() == sw * sh * 4, "invalid native ROI frame");
    let inv255 = 1.0f32 / 255.0;
    let mut pixels = vec![0.0f32; edge * edge * 3];
    let sx_scale = sw as f64 / edge as f64;
    let sy_scale = sh as f64 / edge as f64;
    let use_area = sx_scale > 1.0 || sy_scale > 1.0;
    pixels.par_chunks_exact_mut(edge * 3).enumerate().for_each(|(y, row)| {
        if use_area {
            let y0 = y as f64 * sy_scale;
            let y1 = (y as f64 + 1.0) * sy_scale;
            let iy0 = y0.floor() as usize;
            let iy1 = (y1.ceil() as usize).min(sh);
            for x in 0..edge {
                let x0 = x as f64 * sx_scale;
                let x1 = (x as f64 + 1.0) * sx_scale;
                let ix0 = x0.floor() as usize;
                let ix1 = (x1.ceil() as usize).min(sw);
                let mut sum = [0.0f64; 3];
                let mut wsum = 0.0f64;
                for py in iy0..iy1 {
                    let wy = (y1.min(py as f64 + 1.0) - y0.max(py as f64)).max(0.0);
                    let row_off = py * sw;
                    for px in ix0..ix1 {
                        let w = wy * (x1.min(px as f64 + 1.0) - x0.max(px as f64)).max(0.0);
                        let i = (row_off + px) * 4;
                        sum[0] += w * rgba[i] as f64;
                        sum[1] += w * rgba[i + 1] as f64;
                        sum[2] += w * rgba[i + 2] as f64;
                        wsum += w;
                    }
                }
                let inv = if wsum > 0.0 { (1.0 / (wsum * 255.0)) as f32 } else { 0.0 };
                row[x * 3] = (sum[0] as f32 * inv).clamp(0.0, 1.0);
                row[x * 3 + 1] = (sum[1] as f32 * inv).clamp(0.0, 1.0);
                row[x * 3 + 2] = (sum[2] as f32 * inv).clamp(0.0, 1.0);
            }
        } else {
            let fy = ((y as f64 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f64);
            let iy0 = fy.floor() as usize;
            let iy1 = (iy0 + 1).min(sh - 1);
            let ty = (fy - iy0 as f64) as f32;
            for x in 0..edge {
                let fx = ((x as f64 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f64);
                let ix0 = fx.floor() as usize;
                let ix1 = (ix0 + 1).min(sw - 1);
                let tx = (fx - ix0 as f64) as f32;
                let i00 = (iy0 * sw + ix0) * 4;
                let i10 = (iy0 * sw + ix1) * 4;
                let i01 = (iy1 * sw + ix0) * 4;
                let i11 = (iy1 * sw + ix1) * 4;
                for c in 0..3 {
                    let top = rgba[i00 + c] as f32 * (1.0 - tx) + rgba[i10 + c] as f32 * tx;
                    let bot = rgba[i01 + c] as f32 * (1.0 - tx) + rgba[i11 + c] as f32 * tx;
                    row[x * 3 + c] = (top * (1.0 - ty) + bot * ty) * inv255;
                }
            }
        }
    });
    SourceRgb::new(edge, edge, pixels)
}

fn process_native(
    session: &Session,
    frame: &FrameExchange<'_>,
    stage_id: StageId,
    model: Option<&mut RetouchEndpointModel>,
    wocan: Option<&mut RetouchEndpointModel>,
    running: Option<&[f32]>,
) -> Result<StageData> {
    let request = &frame.request;
    let cache = match request.view {
        View::Region { .. } => session.retouch.region_caches.last(),
        view => session.retouch.caches[view.slot()].as_ref(),
    }.context("missing native stage cache")?;
    let ctx = cache.features.as_ref().context("native stage requires semantic analysis")?;
    let hp = backend_params(session, &crate::masks::strip_halide_vertical_stretch_if_pose(
        session.doc.analysis.as_deref(), &l1_params(request.params),
    ));
    let engine = session.engine.as_deref().context("native source unavailable")?;
    let fetch = |rect @ [x, y, r, b]: [u32; 4]| {
        let (w, h) = (r - x, b - y);
        let mut rgb = Vec::with_capacity(w as usize * h as usize * 3);
        let patch;
        let (base, x, y) = if matches!(request.view, View::Full) {
            (&cache.base, x, y)
        } else {
            patch = render_base_region(engine, x, y, w, h, &hp)?;
            anyhow::ensure!((patch.width, patch.height) == (w, h), "native ROI mismatch");
            (&patch, 0, 0)
        };
        for row in y..y+h {
            let start = (row as usize * base.width as usize + x as usize) * 4;
            for px in base.rgba[start..][..w as usize * 4].chunks_exact(4) {
                rgb.extend_from_slice(&px[..3]);
            }
        }
        if let Some(running) = running {
            let base = cache.base_rgb_f32.as_deref().context("missing native upstream base")?;
            let (cw, ch) = request.canvas;
            let (bw, bh) = (cache.base.width as usize, cache.base.height as usize);
            let [ox, oy] = cache.origin;
            for (i, pixel) in rgb.chunks_exact_mut(3).enumerate() {
                let u = ((i % w as usize) as u32 + rect[0]) as f64 + 0.5;
                let v = ((i / w as usize) as u32 + rect[1]) as f64 + 0.5;
                let px = u * cw as f64 / request.full.0 as f64 - 0.5 - ox as f64;
                let py = v * ch as f64 / request.full.1 as f64 - 0.5 - oy as f64;
                if px < -0.5 || py < -0.5 || px >= bw as f64 - 0.5 || py >= bh as f64 - 0.5 { continue; }
                for (c, value) in pixel.iter_mut().enumerate() {
                    let change = crate::retouch::dsp::bilinear(px, py, bw, bh, |x, y| {
                        let k = (y * bw + x) * 3 + c;
                        running[k] - base[k]
                    });
                    *value = (*value as f32 + change * 255.).round_ties_even() as u8;
                }
            }
        }
        Ok(rgb)
    };
    if stage_id == StageId::HairSmooth {
        let dir = request.dir.context("missing Hair Smooth model root")?;
        return features::HairSmooth::detect(dir, ctx, request.full, fetch, &session.cancel).map(StageData::HairSmooth);
    }
    if stage_id == StageId::JawlineEnhance {
        let dir = request.dir.context("missing Jawline model root")?;
        return features::Jawline::detect(dir, ctx, request.full, fetch, &session.cancel).map(StageData::Jawline);
    }
    let model = model.context("missing native face model")?;
    if stage_id == StageId::Hyq {
        return features::Hyq::detect(model, ctx, request.full, fetch, &session.cancel).map(StageData::Hyq);
    }
    if stage_id == StageId::Qyd {
        return features::Qyd::detect(model, wocan.context("missing Wocan model")?, ctx, request.full, fetch, &session.cancel).map(StageData::Qyd);
    }
    let models = session.config.models_dir.as_deref().context("missing Textured parser root")?;
    features::Textured::detect(model, ctx, models, request.full, fetch, &session.cancel).map(StageData::Textured)
}

/// ROI adapter already returns protected/refined/normalized deltas. Resume entries are kept
/// separately from complete feature caches on every inference/cancellation failure.
fn process_roi(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    input: &StageInput<'_>,
    mut model: Option<&mut RetouchEndpointModel>,
    outputs: Option<&crate::execution::ModelOutputServices>,
    raw_prefix: Option<u64>,
    runtime: &ModelRuntime,
    target: &ExecutionTarget,
) -> Result<(StageData, Vec<features::CachedFeatureDelta512>)> {
    populate_native_hd_roi_inputs(session, frame, stage)?;
    let (partial_key, mut completed) = StageCache::new(session).take_partial(frame, stage, input);
    let resumed = !completed.is_empty();
    let gpu = StageCache::new(session).use_gpu512(
        frame,
        stage,
        matches!(frame.request.view, View::Region { .. }),
    );
    let mut attempt = 0;
    let result = loop {
        let rt = &mut session.retouch;
        let cache = match frame.request.view {
            View::Region { .. } => rt.region_caches.last_mut().unwrap(),
            view => rt.caches[view.slot()].as_mut().unwrap(),
        };
        let raw = raw_prefix.map(|prefix| (&mut rt.raw_wrinkles_512, prefix));
        // Resumed hair patches need one joint projection below, including the already completed tiles.
        let defer_projection = resumed && stage.spec.id == StageId::HairStrand;
        let result = if gpu || defer_projection {
            features::gpu512_deltas(
                model.as_deref_mut(),
                outputs,
                cache,
                stage.index(),
                frame.request.strengths,
                frame.sub,
                input.rgb,
                &mut completed,
                raw,
                &session.cancel,
            )
            .map(|(rects, deltas)| {
                // Cached deltas contain Arc arrays; this duplicates handles, not their pixels.
                let data = StageData::Gpu512(Gpu512Batch {
                    full_roi_rects: rects,
                    deltas: deltas.clone(),
                });
                (data, deltas)
            })
        } else {
            features::sparse_deltas(
                model.as_deref_mut(),
                outputs,
                cache,
                stage.index(),
                frame.request.strengths,
                frame.sub,
                input.rgb,
                &mut completed,
                raw,
                &session.cancel,
            )
            .map(|(patches, deltas)| (StageData::Sparse(patches), deltas))
        };
        match result {
            Err(ref error) if attempt == 0 && runtime.reclaim_for_oom(target, session, error) => {
                attempt += 1;
            }
            result => break result,
        }
    };
    let (data, deltas) = match result {
        Ok(output) => output,
        Err(error) => {
            StageCache::new(session).retain_partial(partial_key, completed);
            return Err(error);
        }
    };
    if resumed && !gpu {
        let cache = session.retouch.cache_mut(frame.request.view).unwrap();
        let patches =
            features::sparse_deltas_from_cached(cache, stage.index(), &deltas, &session.cancel)?;
        Ok((StageData::Sparse(patches), deltas))
    } else {
        Ok((data, deltas))
    }
}

fn process_tiled(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    input: &StageInput<'_>,
    model: &mut RetouchEndpointModel,
    runtime: &ModelRuntime,
    target: &ExecutionTarget,
) -> Result<StageData> {
    let request = &frame.request;
    let (need_rect, halo, feature_rects) = {
        let cache = session.retouch.cache_mut(request.view).unwrap();
        let (need_rect, halo) = compute_tiled_need_rect(
            request.view,
            stage.exec_pos,
            stage.index(),
            frame.rect.x,
            frame.rect.y,
            request.strengths,
            cache,
            request.any_features,
        );
        let rects = if request.any_features
            && matches!(request.view, View::Full | View::Preview | View::Comparison)
        {
            cache
                .features
                .as_ref()
                .map(|f| f.rects_for_strengths(request.strengths))
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        (need_rect, halo, rects)
    };
    let upstream_bits = (!request.interactive && matches!(request.view, View::Region { .. }))
        .then(|| dependency_bits(&stage.upstream));
    let mut attempt = 0;
    let (pixels, blocks) = loop {
        let (result, blocks) = {
            let rt = &mut session.retouch;
            let cache = match request.view {
                View::Region { .. } => rt.region_caches.last_mut().unwrap(),
                view => rt.caches[view.slot()].as_mut().unwrap(),
            };
            let mut blocks = upstream_bits.as_deref().map(|upstream_bits| TiledBlockCtx {
                geom_key: frame.geom_key,
                upstream_bits,
                full_w: request.full.0,
                full_h: request.full.1,
                hits: &rt.tiled_block_cache,
                new_blocks: Vec::new(),
            });
            let result = tiled_endpoint(
                model,
                cache,
                stage.index(),
                request.strengths,
                frame.sub,
                input.rgb,
                need_rect,
                halo,
                &feature_rects,
                blocks.as_mut(),
                &session.cancel,
            );
            (result, blocks.map(|b| b.new_blocks).unwrap_or_default())
        };
        match result {
            Ok(pixels) => break (pixels, blocks),
            Err(ref error) if attempt == 0 && runtime.reclaim_for_oom(target, session, error) => {
                attempt += 1;
            }
            Err(error) => return Err(error),
        }
    };
    StageCache::new(session).commit_tiled(frame, stage, need_rect, &pixels, blocks)?;
    Ok(StageData::Full(pixels))
}
