use super::*;
use crate::retouch::model_pool::{AcquireSlotOutcome, PoolSlotLease, RetouchModelKey};
use crate::runtime::{GlobalGpuBudgetCoordinator, LoadingTicket};
use pm_ai::retouch_endpoint::RetouchExecutionProvider;
use pm_render_contract::gpu_budget::{
    GpuAdmissionDecision, GpuBudgetCoordinator, GpuConsumerKind, GpuPriority, GpuReservationLease, GpuReservationRequest,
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
    _slot_lease: Option<PoolSlotLease>,
    pending: Option<(LoadingTicket<RetouchEndpointModel>, u64)>,
    _workspace: Option<GpuReservationLease>,
    pub cpu: bool,
    pub fallback: bool,
}

impl Drop for AcquiredModel {
    fn drop(&mut self) {
        let Some((ticket, bytes)) = self.pending.take() else { return };
        // Inference releases the model lock before this guard. A cache-only stage never loaded it.
        let provider = self.slot.try_lock().ok().and_then(|slot| {
            slot.as_ref().filter(|m| m.session_loaded())?.execution_provider()
        });
        if let Some(provider) = provider {
            let _ = ticket.finish_ready_checked(bytes, provider == RetouchExecutionProvider::Cpu);
        }
    }
}

impl ModelRuntime {
    /// Reserve ONLY transient GPU workspace (`adds_model_session = false`) when reusing an
    /// already-resident ORT session from `RetouchModelPool`, preventing slot #9 CPU fallback.
    fn reserve_foreground_workspace_only(
        &self,
        preset: pm_ai::retouch_endpoint::RetouchPreset,
    ) -> (bool, Option<GpuReservationLease>) {
        let gpu = &self.gpu;
        let workspace_bytes = preset.model_bytes().max(48 * 1024 * 1024);
        match gpu.try_acquire(&GpuReservationRequest {
            consumer: GpuConsumerKind::ModelLoad,
            priority: GpuPriority::Foreground,
            resident_bytes: 0,
            verified_peak_workspace_bytes: Some(workspace_bytes),
            fallback_workspace_bytes: 96 * 1024 * 1024,
            adds_model_session: false,
            allow_cpu_fallback: false,
            label: format!("fg-ws:{}", preset.key()),
        }) {
            GpuAdmissionDecision::Granted { reservation_id } => {
                (false, Some(GpuReservationLease::new(reservation_id, gpu.clone())))
            }
            GpuAdmissionDecision::DegradeToCpu { .. } => (true, None),
            GpuAdmissionDecision::Rejected { .. } => (true, None),
        }
    }

    pub(super) fn new(session: &mut Session, _frame: &FrameExchange<'_>) -> Self {
        let gpu = session.cache_hub.gpu_coordinator();
        session.retouch_pool.ensure_reclaim_hook(&gpu);
        let device_uuid = gpu.device_key().canonical_uuid_or_key();
        let cpu = session.config.backend == crate::config::Backend::Cpu
            || pm_ai::session::pm_ai_cpu_enabled();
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
        session.diagnostics.timings.stage_misses += 1;
        session.diagnostics.detailed.stage_misses += 1;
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
        let (model_sha, ext_sha) = session.retouch.last_model_digests[i]
            .context("active retouch model identity unavailable")?;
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
        let mut pending = None;
        let (slot, slot_lease, workspace, cpu) = match session.retouch_pool.acquire_or_begin_load_checked(
            &key,
            Arc::clone(&session.retouch.models[i]),
            &self.gpu,
            &|| session.cancel.check(),
        )? {
            AcquireSlotOutcome::Hit { slot, lease, .. } => {
                if self.cpu {
                    (slot, Some(lease), None, true)
                } else {
                    let (mut rejected, mut workspace) =
                        self.reserve_foreground_workspace_only(preset);
                    if rejected {
                        let _ = session.retouch_pool.unload_idle_models(&self.gpu);
                        (rejected, workspace) = self.reserve_foreground_workspace_only(preset);
                    }
                    if rejected {
                        drop(lease);
                        bail!("GPU VRAM workspace exhausted for pooled retouch stage '{}' after LRU eviction", preset.key());
                    }
                    (slot, Some(lease), workspace, false)
                }
            }
            AcquireSlotOutcome::LoadOwner(ticket) => {
                let slot = Arc::clone(ticket.slot());
                let loaded = {
                    let mut guard = slot
                        .lock()
                        .map_err(|_| anyhow::anyhow!("retouch model lock poisoned"))?;
                    if guard.as_ref().is_none_or(|m| !m.session_loaded()) {
                        let mut model = if self.cpu {
                            RetouchEndpointModel::new_research(preset, paths)
                        } else {
                            RetouchEndpointModel::new_accelerated(preset, paths)
                        }
                        .with_context(|| format!("load retouch model {}", preset.key()))?;
                        model.set_cache_dir(session.config.cache_dir.clone());
                        model.set_cache_store(session.cache_hub.store().cloned());
                        *guard = Some(model);
                    }
                    guard.as_ref().filter(|m| m.session_loaded()).map(|m| {
                        m.execution_provider() == Some(RetouchExecutionProvider::Cpu)
                    })
                };
                session.cancel.check()?;
                let workspace = if self.cpu {
                    None
                } else {
                    match ticket.reserve_gpu_slot(&GpuReservationRequest {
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
                    }) {
                        GpuAdmissionDecision::Granted { reservation_id } => {
                            Some(GpuReservationLease::new(reservation_id, self.gpu.clone()))
                        }
                        GpuAdmissionDecision::DegradeToCpu { reason }
                        | GpuAdmissionDecision::Rejected { reason } => {
                            bail!("GPU VRAM budget rejected retouch stage '{}' (CPU fallback disabled): {}", preset.key(), reason);
                        }
                    }
                };
                if let Some(actual_cpu) = loaded {
                    let lease = ticket.finish_running_checked(resident_bytes, actual_cpu)?;
                    fallback = !self.cpu && actual_cpu;
                    (slot, Some(lease), workspace, actual_cpu)
                } else {
                    // Constructors only verify files. Keep Loading and its budget until first use.
                    ticket.check_device_generation()?;
                    pending = Some((ticket, resident_bytes));
                    (slot, None, workspace, self.cpu)
                }
            }
        };
        debug_assert_ne!(slot_lease.is_some(), pending.is_some());
        session.retouch.models[i] = Arc::clone(&slot);
        session.diagnostics.detailed.ort_load_ms += started.elapsed().as_secs_f64() * 1000.0;
        Ok(AcquiredModel {
            slot,
            key,
            _slot_lease: slot_lease,
            pending,
            _workspace: workspace,
            cpu,
            fallback,
        })
    }
}
