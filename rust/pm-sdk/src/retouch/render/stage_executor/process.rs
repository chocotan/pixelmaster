use super::*;
use input::{RunningInput, StageInput};
use model::ModelRuntime;

pub(super) fn process_stage(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    running: &mut RunningInput,
    runtime: &ModelRuntime,
) -> Result<ProcessedStage> {
    let raw = StageCache::new(session).raw_wrinkle_prefix(frame, stage);
    let raw_hit = raw.is_some_and(|(_, hit)| hit);
    let acquired = if raw_hit {
        session.render_timings.stage_hits += 1;
        session.detailed_timings.stage_hits += 1;
        session.retouch.touch_model(stage.index());
        None
    } else {
        Some(pm_render_contract::span_timing::measure(
            "retouch.modelAcquire",
            "backend.total",
            || runtime.acquire(session, frame, stage),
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
    let inference_before = loaded
        .as_ref()
        .and_then(|g| g.as_ref())
        .map_or(0.0, |m| m.inference_ms());
    // These registered adapters keep numerical postprocessing forward, before publication/consumers.
    let (data, feature_deltas) = match (stage.spec.prepare(), stage.spec.post()) {
        (PreparePolicy::RoiMask { .. }, PostPolicy::RoiDelta { .. }) => {
            let (data, deltas) = pm_render_contract::span_timing::measure(
                "retouch.roiStage",
                "backend.total",
                || {
                    process_roi(
                        session,
                        frame,
                        stage,
                        &input,
                        loaded.as_deref_mut().and_then(|m| m.as_mut()),
                        output_services.as_ref(),
                        raw.map(|(prefix, _)| prefix),
                        runtime,
                    )
                },
            )?;
            (data, Some(deltas))
        }
        (PreparePolicy::SkinMask(_), PostPolicy::TiledDelta) => {
            let model = loaded
                .as_deref_mut()
                .and_then(|m| m.as_mut())
                .context("retouch model missing after pool acquire")?;
            (
                pm_render_contract::span_timing::measure(
                    "retouch.tiledStage",
                    "backend.total",
                    || process_tiled(session, frame, stage, &input, model, runtime),
                )?,
                None,
            )
        }
        _ => bail!(
            "incompatible retouch prepare/post contract for {}",
            stage.spec.preset.key()
        ),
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
    let cache_after = session.cache_hub.request_cache_timings();
    let cache_ms = (cache_after.key_build_ms - cache_before.key_build_ms)
        + (cache_after.restore_ms - cache_before.restore_ms)
        + (cache_after.persist_ms - cache_before.persist_ms);
    session.render_timings.ort_ms += ort_ms;
    session.detailed_timings.ort_run_ms += ort_ms;
    session.detailed_timings.cpu_resample_ms += (wall_ms - ort_ms - cache_ms).max(0.0);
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
) -> Result<(StageData, Vec<features::CachedFeatureDelta512>)> {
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
        let result = if gpu {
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
            Err(ref error) if attempt == 0 && runtime.reclaim_for_oom(session, error) => {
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
            Err(ref error) if attempt == 0 && runtime.reclaim_for_oom(session, error) => {
                attempt += 1;
            }
            Err(error) => return Err(error),
        }
    };
    StageCache::new(session).commit_tiled(frame, stage, need_rect, &pixels, blocks)?;
    Ok(StageData::Full(pixels))
}
