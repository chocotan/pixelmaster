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
    fn canonical_shape_and_transfer(
        preset: pm_ai::retouch_endpoint::RetouchPreset,
    ) -> (String, u64) {
        let (h, w) = RetouchEndpointModel::canonical_shape(preset);
        let shape = format!("1x{}x{h}x{w}", preset.input_channels());
        let transfer = (h * w * (preset.input_channels() + preset.output_channels()) * 4) as u64;
        (shape, transfer)
    }

    pub(super) fn calibrate(
        &self,
        generation: u64,
        key: &RetouchModelKey,
        model: &RetouchEndpointModel,
        before: Option<pm_ai::session::CudaArenaStats>,
    ) {
        if self.cpu || self.gpu.device_generation() != generation
            || model.execution_provider() != Some(RetouchExecutionProvider::Cuda) {
            return;
        }
        let preset = model.preset();
        let (h, w) = RetouchEndpointModel::canonical_shape(preset);
        if model.last_inferred_shape() != Some((preset.input_channels(), h, w)) {
            return;
        }
        let (Some(baseline), Some(after)) = (model.post_load_arena_stats(), model.cuda_arena_stats()) else {
            return;
        };
        // The first real run lazily constructs ORT. Its post-load snapshot is also
        // the pre-run sample. Hot sessions use the counter taken under this lease.
        let delta_allocs = after.num_allocs.saturating_sub(before.unwrap_or(baseline).num_allocs);
        let peak = after.max_in_use_bytes.max(after.total_allocated_bytes)
            .saturating_sub(baseline.in_use_bytes).max(after.max_alloc_size_bytes);
        if delta_allocs == 0 || peak == 0 || baseline.device_id != after.device_id {
            return;
        }
        let (shape, _) = Self::canonical_shape_and_transfer(preset);
        let label = key.slot_label();
        let recorded = self.gpu.record_verified_shape_peak_for_generation(
            generation, &label, &shape, peak, "ort_cuda_arena_stats",
        );
        pm_ai::portrait_trace::event("cuda_calibrate", || serde_json::json!({
            "model": preset.key(), "slot": label, "shape_bound": shape,
            "device_generation": generation, "cuda_device": after.device_id,
            "baseline_in_use": baseline.in_use_bytes, "after_max_in_use": after.max_in_use_bytes,
            "after_total_allocated": after.total_allocated_bytes, "after_max_alloc_size": after.max_alloc_size_bytes,
            "delta_allocs": delta_allocs, "verified_peak_workspace_bytes": peak,
            "source": "ort_cuda_arena_stats", "recorded": recorded,
        }));
    }

    /// Reserve ONLY transient GPU workspace (`adds_model_session = false`) when reusing an
    /// already-resident ORT session from `RetouchModelPool`, preventing slot #9 CPU fallback.
    /// Never fabricates `verified_peak_workspace_bytes` from weight file sizes.
    fn reserve_foreground_workspace_only(
        &self,
        preset: pm_ai::retouch_endpoint::RetouchPreset,
        key: &RetouchModelKey,
    ) -> (bool, Option<GpuReservationLease>) {
        let gpu = &self.gpu;
        let (shape, transfer) = Self::canonical_shape_and_transfer(preset);
        let generation = gpu.device_generation();
        let verified_peak = gpu.verified_shape_peak_for_generation(generation, &key.slot_label(), &shape);
        let fallback_workspace = 96 * 1024 * 1024;
        match gpu.try_acquire_with_transfer(
            &GpuReservationRequest {
                consumer: GpuConsumerKind::ModelLoad,
                priority: GpuPriority::Foreground,
                resident_bytes: 0,
                verified_peak_workspace_bytes: verified_peak,
                fallback_workspace_bytes: fallback_workspace,
                adds_model_session: false,
                allow_cpu_fallback: false,
                label: format!("fg-ws:{}", preset.key()),
            },
            transfer,
        ) {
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
        if pm_ai::session::is_cuda_device_loss_message(&format!("{error:#}")) {
            return false;
        }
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
        let catalog = pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?;
        let binding = catalog.verified_retouch_binding(dir, preset.key()).map_err(anyhow::Error::msg)?;
        let paths = pm_ai::retouch_endpoint::RetouchPaths::from_model(&binding.path);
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
                        self.reserve_foreground_workspace_only(preset, &key);
                    if rejected {
                        let _ = session.retouch_pool.unload_idle_models(&self.gpu);
                        (rejected, workspace) =
                            self.reserve_foreground_workspace_only(preset, &key);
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
                        // Delayed load must strictly honor the pinned weight+external-data digest;
                        // if the pinned version was replaced or vanished, fail instead of borrowing a newer file.
                        let current_digests = session
                            .cache_hub
                            .model_digests(&paths.model)
                            .with_context(|| {
                                format!(
                                    "pinned retouch model '{}' unavailable during delayed load: {}",
                                    preset.key(),
                                    paths.model.display()
                                )
                            })?;
                        anyhow::ensure!(
                            current_digests == (model_sha, ext_sha),
                            "pinned retouch model '{}' version changed during delayed load (refusing newer weights)",
                            preset.key()
                        );
                        let mut model = if self.cpu {
                            RetouchEndpointModel::new_research(preset, paths)
                        } else {
                            RetouchEndpointModel::new_accelerated(preset, paths)
                        }
                        .with_context(|| format!("load retouch model {}", preset.key()))?;
                        let post_digests = session
                            .cache_hub
                            .model_digests(model.model_path())
                            .with_context(|| {
                                format!(
                                    "pinned retouch model '{}' missing after load",
                                    preset.key()
                                )
                            })?;
                        anyhow::ensure!(
                            post_digests == (model_sha, ext_sha)
                                && catalog.verified_retouch_binding(dir, preset.key()).map_err(anyhow::Error::msg)? == binding,
                            "pinned retouch model '{}' changed during load (refusing mismatched weights)",
                            preset.key()
                        );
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
                    let (shape, transfer) = Self::canonical_shape_and_transfer(preset);
                    let generation = self.gpu.device_generation();
                    let verified_peak = self.gpu.verified_shape_peak_for_generation(
                        generation,
                        &key.slot_label(),
                        &shape,
                    );
                    let fallback_workspace = 96 * 1024 * 1024;
                    match ticket.reserve_gpu_slot_with_transfer(
                        &GpuReservationRequest {
                            consumer: GpuConsumerKind::ModelLoad,
                            priority: GpuPriority::Foreground,
                            resident_bytes,
                            verified_peak_workspace_bytes: verified_peak,
                            fallback_workspace_bytes: fallback_workspace,
                            adds_model_session: true,
                            allow_cpu_fallback: false,
                            label: format!("fg:{}", preset.key()),
                        },
                        transfer,
                    ) {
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
