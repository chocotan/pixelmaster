use super::*;
use crate::retouch::model_pool::{AcquireSlotOutcome, PoolSlotLease, RetouchModelKey};
use crate::runtime::GlobalGpuBudgetCoordinator;
use pm_render_contract::gpu_budget::{
    GpuAdmissionDecision, GpuConsumerKind, GpuPriority, GpuReservationLease, GpuReservationRequest,
};

pub(super) struct ModelRuntime {
    pub gpu: Arc<GlobalGpuBudgetCoordinator>,
    pub cpu: bool,
    device_uuid: String,
}

/// Holds both pool residency and transient workspace until processing AND publication finish.
pub(super) struct AcquiredModel {
    pub slot: Arc<Mutex<Option<RetouchEndpointModel>>>,
    pub key: RetouchModelKey,
    _slot_lease: PoolSlotLease,
    _workspace: Option<GpuReservationLease>,
    pub cpu: bool,
    pub fallback: bool,
}

impl ModelRuntime {
    pub(super) fn new(session: &mut Session, _frame: &FrameExchange<'_>) -> Self {
        let gpu = session.cache_hub.gpu_coordinator();
        session.retouch_pool.ensure_reclaim_hook(&gpu);
        let device_uuid = gpu.device_key().canonical_uuid_or_key();
        let cpu = session.config.backend == crate::config::Backend::Cpu
            || std::env::var_os("PM_AI_CPU").is_some();
        Self {
            gpu,
            cpu,
            device_uuid,
        }
    }

    pub(super) fn reclaim_for_oom(&self, session: &Session, error: &anyhow::Error) -> bool {
        if self.cpu {
            return false;
        }
        let message = error.to_string();
        let oom = message.contains("CUDA VRAM exhausted")
            || message.contains("Failed to allocate memory")
            || message.contains("BFCArena");
        oom && session.retouch_pool.unload_idle_models(&self.gpu) > 0
    }

    pub(super) fn acquire(
        &self,
        session: &mut Session,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
    ) -> Result<AcquiredModel> {
        let i = stage.index();
        let preset = stage.spec.preset;
        session.render_timings.stage_misses += 1;
        session.detailed_timings.stage_misses += 1;
        let started = Instant::now();
        session.configure_ai_runtime()?;
        session.tools.ai_remove.unload_heavy_models();
        session.retouch.touch_model(i);
        session.notify(
            "render",
            preset.key(),
            0.2 + (stage.exec_pos as f32 / COUNT as f32) * 0.7,
        );
        let dir = frame
            .request
            .dir
            .context("retouch models directory unavailable")?;
        let paths = pm_ai::model_paths::resolve_retouch_paths(dir, preset.key());
        let (model_sha, ext_sha) = session
            .cache_hub
            .model_digests(&paths.model)
            .unwrap_or(([0; 32], None));
        let resident_bytes = crate::retouch::model_pool::estimate_model_resident_bytes(preset);
        let tiling = if stage.spec.id.is_tiled() {
            "tiled"
        } else {
            "single_pass"
        };
        let preferred_ep = if self.cpu {
            "cpu"
        } else {
            #[cfg(target_os = "macos")]
            {
                "coreml"
            }
            #[cfg(not(target_os = "macos"))]
            {
                "cuda"
            }
        };
        let key = RetouchModelKey::build_with_contract(
            preset.key(),
            model_sha,
            ext_sha,
            preferred_ep,
            &self.device_uuid,
            tiling,
            true,
        );
        let mut fallback = false;
        let (slot, slot_lease, workspace, cpu) = match session.retouch_pool.acquire_or_begin_load(
            &key,
            Arc::clone(&session.retouch.models[i]),
            &self.gpu,
        ) {
            AcquireSlotOutcome::Hit { slot, lease, .. } => {
                if self.cpu {
                    (slot, lease, None, true)
                } else {
                    let (mut rejected, mut workspace) =
                        session.reserve_foreground_workspace_only(preset);
                    if rejected {
                        let _ = session.retouch_pool.unload_idle_models(&self.gpu);
                        (rejected, workspace) = session.reserve_foreground_workspace_only(preset);
                    }
                    if rejected {
                        drop(lease);
                        bail!("GPU VRAM workspace exhausted for pooled retouch stage '{}' after LRU eviction", preset.key());
                    }
                    (slot, lease, workspace, false)
                }
            }
            AcquireSlotOutcome::LoadOwner(ticket) => {
                let admission = if !self.cpu {
                    Some(ticket.reserve_gpu_slot(&GpuReservationRequest {
                        consumer: GpuConsumerKind::ModelLoad,
                        priority: GpuPriority::Foreground,
                        resident_bytes,
                        verified_peak_workspace_bytes: Some(
                            preset.model_bytes().max(48 * 1024 * 1024),
                        ),
                        fallback_workspace_bytes: 96 * 1024 * 1024,
                        adds_model_session: true,
                        allow_cpu_fallback: false,
                        label: format!("fg:{}", preset.key()),
                    }))
                } else {
                    None
                };
                match admission {
                    Some(
                        GpuAdmissionDecision::DegradeToCpu { reason }
                        | GpuAdmissionDecision::Rejected { reason },
                    ) => {
                        ticket.cancel();
                        bail!("GPU VRAM budget rejected retouch stage '{}' (CPU fallback disabled): {}", preset.key(), reason);
                    }
                    decision => {
                        let (cpu, workspace) = match decision {
                            Some(GpuAdmissionDecision::Granted { reservation_id }) => (
                                false,
                                Some(GpuReservationLease::new(reservation_id, self.gpu.clone())),
                            ),
                            None => (true, None),
                            _ => unreachable!(),
                        };
                        let slot = Arc::clone(ticket.slot());
                        let load = (|| -> Result<bool> {
                            let mut guard = slot
                                .lock()
                                .map_err(|_| anyhow::anyhow!("retouch model lock poisoned"))?;
                            if guard.as_ref().is_none_or(|m| !m.session_loaded()) {
                                let mut model = if cpu {
                                    RetouchEndpointModel::new_research(preset, paths)
                                } else {
                                    RetouchEndpointModel::new_accelerated(preset, paths)
                                }
                                .with_context(|| format!("load retouch model {}", preset.key()))?;
                                model.set_cache_dir(session.config.cache_dir.clone());
                                model.set_cache_store(session.cache_hub.store().cloned());
                                *guard = Some(model);
                            }
                            Ok(guard.as_ref().is_some_and(|m| {
                                m.execution_provider()
                                    == Some(pm_ai::retouch_endpoint::RetouchExecutionProvider::Cpu)
                            }))
                        })();
                        match load {
                            Ok(actual_cpu) => {
                                fallback = !cpu && actual_cpu;
                                let lease =
                                    ticket.finish_running(resident_bytes, cpu || actual_cpu);
                                (slot, lease, workspace, cpu || actual_cpu)
                            }
                            Err(error) => {
                                ticket.cancel();
                                return Err(error);
                            }
                        }
                    }
                }
            }
        };
        session.retouch.models[i] = Arc::clone(&slot);
        session.detailed_timings.ort_load_ms += started.elapsed().as_secs_f64() * 1000.0;
        Ok(AcquiredModel {
            slot,
            key,
            _slot_lease: slot_lease,
            _workspace: workspace,
            cpu,
            fallback,
        })
    }
}
