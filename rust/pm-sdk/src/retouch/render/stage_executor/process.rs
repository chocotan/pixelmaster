//! Scheduling, resource preparation and device-loss recovery for a stage.
use super::*;
use crate::runtime::ExecutionTarget;
use input::{RunningInput, StageInput};
use model::{GpuBudgetDegradeError, ModelRuntime};
use pm_ai::session::standalone::StandaloneTarget;

mod hd_inputs;
mod native;
mod pooled;
mod roi;
mod tiled;

use native::{process_native, NativeModels};
use pooled::process_once;

/// A missing context must reach the adapter and report its normal diagnostic.
fn has_visible_roi(
    session: &Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
) -> Option<bool> {
    let cache = session.retouch.cache(frame.request.view)?;
    let ctx = cache.features.as_ref()?;
    let [ox, oy] = ctx.origin;
    let (w, h) = (cache.base.width, cache.base.height);
    Some(ctx.rois(stage.index()).iter().any(|roi| {
        let [l, t, r, b] = roi.rect;
        r.saturating_sub(ox).min(w) > l.saturating_sub(ox)
            && b.saturating_sub(oy).min(h) > t.saturating_sub(oy)
    }))
}

pub(super) fn process_stage(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    running: &mut RunningInput,
    runtime: &ModelRuntime,
) -> Result<ProcessedStage> {
    if stage.route.model_source() == ModelSource::Dedicated {
        runtime.begin_stage_miss(session, stage)?;
        StageCache::new(session).invalidate(frame, stage);
        let input = running.prepare(session, frame, stage)?;
        let data = process_native(session, frame, stage, input.rgb, NativeModels::Dedicated)?;
        let provider = native::dedicated_provider(stage.route)?;
        return Ok(ProcessedStage {
            data,
            feature_deltas: None,
            provider: provider.into(),
            fallback: false,
            raw_hit: false,
            _model: None,
        });
    }
    let standalone = stage.route.model_source() == ModelSource::Standalone;
    // Prune empty square patches before acquiring any model or VRAM. Native
    // detectors and strip candidates compute their own support.
    if stage.route == StageRoute::Standard
        && matches!(stage.spec.prepare(), PreparePolicy::RoiMask { .. })
        && has_visible_roi(session, frame, stage) == Some(false)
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
        return process_once(
            session, frame, stage, running, runtime, target, generation, raw,
        );
    }

    runtime.begin_stage_miss(session, stage)?;
    // Windows Auto may only learn the verified CUDA primary when begin_stage_miss binds the renderer.
    let refresh = standalone || (cfg!(target_os = "windows") && !runtime.cpu);
    let refreshed = refresh.then(|| {
        let cpu_only =
            runtime.cpu || (standalone && pm_ai::session::low_vram_standalone_cpu_active());
        let targets = session.cache_hub.execution_targets(cpu_only);
        for target in &targets {
            if target.is_gpu() {
                session.retouch_pool.ensure_reclaim_hook(target.gpu());
            }
        }
        targets
    });
    let targets = refreshed
        .as_deref()
        .unwrap_or_else(|| runtime.targets_for(frame, stage));
    for (target_idx, target) in targets.iter().enumerate() {
        let next_label = targets
            .get(target_idx + 1)
            .map(ExecutionTarget::display_label);
        let max_attempts = if target.is_gpu() { 1 } else { 0 };
        let mut attempt = 0;
        loop {
            session.cancel.check()?;
            let gpu = target.gpu();
            let generation = gpu.device_generation();
            let result = if standalone {
                process_standalone(
                    session,
                    frame,
                    stage,
                    running,
                    target,
                    generation,
                    runtime.cpu,
                )
            } else {
                process_once(
                    session, frame, stage, running, runtime, target, generation, raw,
                )
            };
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
                pm_ai::portrait_trace::event(event, || {
                    serde_json::json!({
                        "model": stage.spec.preset.key(),
                        "phase": "retouch",
                        "device": target.display_label(),
                        "attempt": attempt + 1,
                        "old_generation": generation,
                        "new_generation": gpu.device_generation(),
                        "evicted_stale_slots": evicted,
                        "next_target": next_label,
                        "reason": err_msg,
                    })
                });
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
                bail!(
                    "device_loss_terminal: {}: {err_msg}",
                    stage.spec.preset.key()
                );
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
                    pm_ai::portrait_trace::event("retouch_gpu_fallback", || {
                        serde_json::json!({
                            "model": stage.spec.preset.key(),
                            "from": target.display_label(),
                            "to": next,
                            "reason": err_msg,
                        })
                    });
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

fn process_standalone(
    session: &mut Session,
    frame: &FrameExchange<'_>,
    stage: &StageExchange,
    running: &mut RunningInput,
    target: &ExecutionTarget,
    generation: u64,
    requested_cpu: bool,
) -> Result<ProcessedStage> {
    let mut attempt = StandaloneTarget::for_device(
        target.is_explicit_cpu(),
        target.ep(),
        target.cuda_device_id(),
        target.device_uuid(),
        generation,
    )?;
    StageCache::new(session).invalidate(frame, stage);
    let input = running.prepare(session, frame, stage)?;
    let data = process_native(
        session,
        frame,
        stage,
        input.rgb,
        NativeModels::Standalone(&mut attempt),
    )?;
    let provider = attempt.observed_provider();
    Ok(ProcessedStage {
        data,
        feature_deltas: None,
        provider: provider.into(),
        fallback: provider == "Cpu" && !requested_cpu,
        raw_hit: false,
        _model: None,
    })
}
