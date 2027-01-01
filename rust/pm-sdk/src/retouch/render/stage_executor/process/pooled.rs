//! The slot stays pinned through inference, postprocessing and producer verification.
use super::*;

pub(super) fn process_once(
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
    let native_strip = if stage.route == StageRoute::StripCandidate {
        let mut slot = acquired
            .as_ref()
            .context("missing strip model slot")?
            .slot
            .lock()
            .map_err(|_| anyhow::anyhow!("retouch model lock poisoned"))?;
        let model = slot.as_mut().context("missing strip model")?;
        model.is_native_teeth()? || model.is_native_glasses()?
    } else {
        false
    };
    let input =
        pm_render_contract::span_timing::measure("retouch.stageInput", "backend.total", || {
            if native_strip && stage.spec.id == StageId::TeethEdge {
                let cache = session
                    .retouch
                    .cache_mut(frame.request.view)
                    .context("missing teeth cache")?;
                if features::Teeth::prior(cache, frame.request.strengths).is_some() {
                    return Ok(StageInput {
                        origin: cache.origin,
                        extent: (cache.base.width, cache.base.height),
                        rgb: None,
                    });
                }
            }
            running.prepare(session, frame, stage)
        })?;
    let mut loaded = acquired
        .as_ref()
        .map(|m| {
            m.slot
                .lock()
                .map_err(|_| anyhow::anyhow!("retouch model lock poisoned"))
        })
        .transpose()?;
    let output_services = acquired.as_ref().map(|model| {
        let mut services =
            crate::execution::ModelOutputServices::new(session.material_cache(), model.key.clone());
        services.observation = Some(crate::execution::request_observation(session).clone());
        services
    });
    let started = Instant::now();
    let cache_before = session.cache_hub.request_cache_timings();
    let arena_before = loaded
        .as_deref()
        .and_then(Option::as_ref)
        .and_then(RetouchEndpointModel::cuda_arena_stats);
    let inference_before = loaded
        .as_ref()
        .and_then(|g| g.as_ref())
        .map_or(0.0, |m| m.inference_ms());
    // These registered adapters keep numerical postprocessing forward, before publication/consumers.
    let stage_result = match (stage.spec.prepare(), stage.spec.post()) {
        _ if native_strip => {
            let model = loaded
                .as_deref_mut()
                .and_then(Option::as_mut)
                .context("missing native strip model")?;
            process_native(
                session,
                frame,
                stage,
                input.rgb,
                NativeModels::Endpoint(model),
            )
            .map(|data| (data, None))
        }
        _ if stage.route == StageRoute::EyeBag => {
            let auxiliary = runtime.acquire_qyd_wocan(session, frame, stage, target)?;
            let mut guard = auxiliary
                .slot
                .lock()
                .map_err(|_| anyhow::anyhow!("Wocan model lock poisoned"))?;
            let wocan = guard.as_mut().context("missing Wocan model")?;
            let model = loaded
                .as_deref_mut()
                .and_then(Option::as_mut)
                .context("missing Qyd dual-head model")?;
            process_native(
                session,
                frame,
                stage,
                input.rgb,
                NativeModels::EyePair { model, wocan },
            )
            .map(|data| (data, None))
        }
        _ if stage.route == StageRoute::DarkCircles => {
            let model = loaded
                .as_deref_mut()
                .and_then(Option::as_mut)
                .context("missing HYQ eye model")?;
            process_native(
                session,
                frame,
                stage,
                input.rgb,
                NativeModels::Endpoint(model),
            )
            .map(|data| (data, None))
        }
        (PreparePolicy::RoiMask { .. }, PostPolicy::RoiDelta { .. }) => {
            pm_render_contract::span_timing::measure("retouch.roiStage", "backend.total", || {
                roi::with_hd_inputs(session, frame, stage, |session| {
                    roi::process_roi(
                        session,
                        frame,
                        stage,
                        &input,
                        loaded.as_deref_mut().and_then(Option::as_mut),
                        output_services.as_ref(),
                        raw.map(|(prefix, _)| prefix),
                        runtime,
                        target,
                    )
                })
            })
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
                || {
                    process_native(
                        session,
                        frame,
                        stage,
                        input.rgb,
                        NativeModels::Endpoint(model),
                    )
                },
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
                    || tiled::process_tiled(session, frame, stage, &input, model, runtime, target),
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
    if let (Some(acquired), Some(model)) = (
        acquired.as_ref(),
        loaded.as_deref().and_then(Option::as_ref),
    ) {
        if ort_ms > 0.0 {
            // ORT is loaded lazily by the adapter. Revalidate the FileStamp identity after
            // inference without re-hashing whole model files from disk.
            let post_digests = session
                .cache_hub
                .retouch_digests(
                    frame.request.dir.context("missing retouch model root")?,
                    model.preset(),
                    true,
                )?
                .with_context(|| {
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
            runtime.calibrate(
                &acquired.target,
                generation,
                &acquired.key,
                model,
                arena_before,
            );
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
