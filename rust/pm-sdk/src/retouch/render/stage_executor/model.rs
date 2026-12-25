use super::*;
use crate::retouch::model_pool::{AcquireSlotOutcome, PoolSlotLease, RetouchModelKey};
use crate::runtime::{ExecutionTarget, GlobalGpuBudgetCoordinator, LoadingTicket};
use pm_ai::retouch_endpoint::RetouchExecutionProvider;
use pm_render_contract::gpu_budget::{
    GpuAdmissionDecision, GpuBudgetCoordinator, GpuConsumerKind, GpuPriority, GpuReservationLease,
    GpuReservationRequest,
};

const CPU_RETOUCH_RESIDENT_BUDGET: u64 = 1536 * 1024 * 1024;

/// Typed VRAM-budget rejection returned by a GPU candidate so `process_stage` can
/// degrade cleanly to the next ordered GPU candidate or CPU.
#[derive(Debug)]
pub(super) struct GpuBudgetDegradeError {
    pub stage: &'static str,
    pub device: String,
    pub reason: String,
}

impl std::fmt::Display for GpuBudgetDegradeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "GPU VRAM budget rejected retouch stage '{}' on {}: {}",
            self.stage, self.device, self.reason
        )
    }
}

impl std::error::Error for GpuBudgetDegradeError {}

pub(super) struct ModelRuntime {
    pub primary_gpu: Arc<GlobalGpuBudgetCoordinator>,
    pub cpu: bool,
    targets: Vec<ExecutionTarget>,
}

/// Holds both pool residency and transient workspace until processing AND publication finish.
pub(super) struct AcquiredModel {
    pub slot: Arc<Mutex<Option<RetouchEndpointModel>>>,
    pub key: RetouchModelKey,
    pub target: ExecutionTarget,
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

fn target_matches_model(target: &ExecutionTarget, model: &RetouchEndpointModel) -> bool {
    match target {
        ExecutionTarget::Cpu { .. } => {
            !model.prefers_cuda()
                && model
                    .execution_provider()
                    .is_none_or(|ep| ep == RetouchExecutionProvider::Cpu)
        }
        ExecutionTarget::Gpu {
            ep,
            cuda_device_id,
            ..
        } => {
            if !model.prefers_cuda() {
                return false;
            }
            if let Some(actual_ep) = model.execution_provider() {
                if !actual_ep.label().eq_ignore_ascii_case(ep) {
                    return false;
                }
            }
            if ep.eq_ignore_ascii_case("cuda") {
                model.cuda_device_id() == *cuda_device_id
            } else {
                true
            }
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

    pub(super) fn targets_for(
        &self,
        _frame: &FrameExchange<'_>,
        _stage: &StageExchange,
    ) -> &[ExecutionTarget] {
        &self.targets
    }

    pub(super) fn calibrate(
        &self,
        target: &ExecutionTarget,
        generation: u64,
        key: &RetouchModelKey,
        model: &RetouchEndpointModel,
        before: Option<pm_ai::session::CudaArenaStats>,
    ) {
        if target.is_cpu()
            || target.gpu().device_generation() != generation
            || model.execution_provider() != Some(RetouchExecutionProvider::Cuda)
        {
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
        let recorded = target.gpu().record_verified_shape_peak_for_generation(
            generation,
            &label,
            &shape,
            peak,
            "ort_cuda_arena_stats",
        );
        pm_ai::portrait_trace::event("cuda_calibrate", || serde_json::json!({
            "model": preset.key(), "slot": label, "shape_bound": shape,
            "device": target.display_label(),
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
        target: &ExecutionTarget,
        preset: pm_ai::retouch_endpoint::RetouchPreset,
        key: &RetouchModelKey,
    ) -> std::result::Result<GpuReservationLease, String> {
        let gpu = target.gpu();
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
                allow_cpu_fallback: true,
                label: format!("fg-ws:{}", preset.key()),
            },
            transfer,
        ) {
            GpuAdmissionDecision::Granted { reservation_id } => {
                Ok(GpuReservationLease::new(reservation_id, gpu.clone()))
            }
            GpuAdmissionDecision::DegradeToCpu { reason }
            | GpuAdmissionDecision::Rejected { reason } => Err(reason),
        }
    }

    pub(super) fn new(session: &mut Session, _frame: &FrameExchange<'_>) -> Self {
        let primary_gpu = session.cache_hub.gpu_coordinator();
        let cpu = session.config.backend == crate::config::Backend::Cpu
            || pm_ai::session::pm_ai_cpu_enabled();
        let targets = session.cache_hub.execution_targets(cpu);
        for target in &targets {
            if target.is_gpu() {
                session.retouch_pool.ensure_reclaim_hook(target.gpu());
            }
        }
        Self {
            primary_gpu,
            cpu,
            targets,
        }
    }

    pub(super) fn begin_stage_miss(&self, session: &mut Session, stage: &StageExchange) -> Result<()> {
        let i = stage.index();
        let preset = stage.spec.preset;
        session.diagnostics.timings.stage_misses += 1;
        session.diagnostics.detailed.stage_misses += 1;
        session.configure_ai_runtime()?;
        session.tools.ai_remove.unload_heavy_models();
        session.retouch.touch_model(i);
        session.notify(
            "render",
            preset.key(),
            0.2 + (stage.exec_pos as f32 / COUNT as f32) * 0.7,
        );
        Ok(())
    }

    pub(super) fn reclaim_for_oom(
        &self,
        target: &ExecutionTarget,
        session: &Session,
        error: &anyhow::Error,
    ) -> bool {
        if target.is_cpu() {
            return false;
        }
        let message = format!("{error:#}");
        if pm_ai::session::is_cuda_device_loss_message(&message) {
            return false;
        }
        pm_ai::session::is_cuda_oom_message(&message)
            && session.retouch_pool.unload_idle_models(target.gpu()) > 0
    }

    pub(super) fn acquire_for_target(
        &self,
        session: &mut Session,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
        target: &ExecutionTarget,
    ) -> Result<AcquiredModel> {
        self.acquire_model(session, frame, stage, target, stage.spec.preset, false)
    }

    pub(super) fn acquire_qyd_wocan(
        &self,
        session: &mut Session,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
        target: &ExecutionTarget,
    ) -> Result<AcquiredModel> {
        self.acquire_model(session, frame, stage, target, pm_ai::retouch_endpoint::RetouchPreset::EyeAegyosalSeg, true)
    }

    fn acquire_model(
        &self,
        session: &mut Session,
        frame: &FrameExchange<'_>,
        stage: &StageExchange,
        target: &ExecutionTarget,
        preset: pm_ai::retouch_endpoint::RetouchPreset,
        auxiliary: bool,
    ) -> Result<AcquiredModel> {
        let i = stage.index();
        let started = Instant::now();
        let dir = frame
            .request
            .dir
            .context("retouch models directory unavailable")?;
        if stage.spec.id == StageId::EyeBag {
            pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?.verify_qyd_pair(dir)?;
        }
        let paths = pm_ai::model_paths::resolve_retouch_paths(dir, preset.key());
        let (model_sha, ext_sha) = if auxiliary {
            session.cache_hub.model_digests(&paths.model)?
        } else {
            session.retouch.last_model_digests[i].context("active retouch model identity unavailable")?
        };
        let resident_bytes = crate::retouch::model_pool::estimate_model_resident_bytes(preset);
        let tiling = if stage.spec.id == StageId::EyeBag {
            "qyd_1024_dual_head_wocan_v1"
        } else if stage.spec.id == StageId::EyeDarkCircles && frame.request.native_hyq() {
            "hyq_eye_194"
        } else if stage.spec.id.is_tiled() {
            "tiled"
        } else {
            "single_pass"
        };
        let key = RetouchModelKey::build_with_contract(
            preset.key(),
            model_sha,
            ext_sha,
            target.ep(),
            target.device_uuid(),
            tiling,
            true,
        );
        let target_gpu = target.gpu();
        let target_is_cpu = target.is_cpu();
        let mut fallback = target_is_cpu && !target.is_explicit_cpu();
        let mut pending = None;
        let new_slot = if auxiliary || target_is_cpu || !target.is_gpu() {
            Arc::new(Mutex::new(None))
        } else {
            Arc::clone(&session.retouch.models[i])
        };
        let (slot, slot_lease, workspace, cpu) = match session.retouch_pool.acquire_or_begin_load_checked(
            &key,
            new_slot,
            target_gpu,
            &|| session.cancel.check(),
        )? {
            AcquireSlotOutcome::Hit { slot, lease, .. } => {
                if target_is_cpu {
                    (slot, Some(lease), None, true)
                } else {
                    let mut ws_result = Self::reserve_foreground_workspace_only(target, preset, &key);
                    if let Err(ref reason) = ws_result {
                        if reason.contains("requires exclusive execution")
                            && target_gpu.wait_until_exclusive_clear(
                                std::time::Duration::from_secs(2),
                                || session.cancel.check(),
                            )?
                        {
                            ws_result = Self::reserve_foreground_workspace_only(target, preset, &key);
                        }
                    }
                    let workspace = match ws_result {
                        Ok(ws) => ws,
                        Err(_) => {
                            let _ = session.retouch_pool.unload_idle_models(target_gpu);
                            match Self::reserve_foreground_workspace_only(target, preset, &key) {
                                Ok(ws) => ws,
                                Err(reason) => {
                                    drop(lease);
                                    return Err(anyhow::Error::new(GpuBudgetDegradeError {
                                        stage: preset.key(),
                                        device: target.display_label(),
                                        reason: format!(
                                            "pooled workspace exhausted after LRU eviction: {reason}"
                                        ),
                                    }));
                                }
                            }
                        }
                    };
                    (slot, Some(lease), Some(workspace), false)
                }
            }
            AcquireSlotOutcome::LoadOwner(ticket) => {
                session.cancel.check()?;
                // Check GPU VRAM admission BEFORE hashing/verifying ONNX weights on disk so
                // rejecting an overloaded primary GPU degrades to the next GPU in < 0.1 ms.
                let workspace = if target_is_cpu {
                    session.retouch_pool.trim_idle_cpu_to_budget(
                        CPU_RETOUCH_RESIDENT_BUDGET.saturating_sub(resident_bytes),
                        &self.primary_gpu,
                    );
                    None
                } else {
                    let (shape, transfer) = Self::canonical_shape_and_transfer(preset);
                    let generation = target_gpu.device_generation();
                    let verified_peak = target_gpu.verified_shape_peak_for_generation(
                        generation,
                        &key.slot_label(),
                        &shape,
                    );
                    let fallback_workspace = 96 * 1024 * 1024;
                    let gpu_req = GpuReservationRequest {
                        consumer: GpuConsumerKind::ModelLoad,
                        priority: GpuPriority::Foreground,
                        resident_bytes,
                        verified_peak_workspace_bytes: verified_peak,
                        fallback_workspace_bytes: fallback_workspace,
                        adds_model_session: true,
                        allow_cpu_fallback: true,
                        label: format!("fg:{}", preset.key()),
                    };
                    let mut decision = ticket.reserve_gpu_slot_with_transfer(&gpu_req, transfer);
                    if matches!(
                        &decision,
                        GpuAdmissionDecision::DegradeToCpu { reason }
                            | GpuAdmissionDecision::Rejected { reason }
                            if reason.contains("requires exclusive execution")
                    ) && target_gpu.wait_until_exclusive_clear(
                        std::time::Duration::from_secs(2),
                        || session.cancel.check(),
                    )? {
                        decision = ticket.reserve_gpu_slot_with_transfer(&gpu_req, transfer);
                    }
                    match decision {
                        GpuAdmissionDecision::Granted { reservation_id } => {
                            Some(GpuReservationLease::new(reservation_id, target_gpu.clone()))
                        }
                        GpuAdmissionDecision::DegradeToCpu { reason }
                        | GpuAdmissionDecision::Rejected { reason } => {
                            drop(ticket);
                            return Err(anyhow::Error::new(GpuBudgetDegradeError {
                                stage: preset.key(),
                                device: target.display_label(),
                                reason,
                            }));
                        }
                    }
                };
                let slot = Arc::clone(ticket.slot());
                let loaded = {
                    let mut guard = slot
                        .lock()
                        .map_err(|_| anyhow::anyhow!("retouch model lock poisoned"))?;
                    if guard
                        .as_ref()
                        .is_none_or(|m| !m.session_loaded() || !target_matches_model(target, m))
                    {
                        // Delayed load must strictly honor the pinned weight+external-data digest;
                        // if the pinned version was replaced or vanished, fail instead of borrowing a newer file.
                        let current_digests = (if preset == pm_ai::retouch_endpoint::RetouchPreset::EyeBag {
                            session.cache_hub.retouch_digests(dir, preset, true)?.context("Qyd pair identity missing")
                        } else { session.cache_hub.model_digests(&paths.model) })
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
                        let mut model = match target {
                            ExecutionTarget::Cpu { .. } => {
                                RetouchEndpointModel::new_research(preset, paths)
                            }
                            ExecutionTarget::Gpu {
                                ep,
                                cuda_device_id: Some(dev),
                                ..
                            } if ep.eq_ignore_ascii_case("cuda") => {
                                RetouchEndpointModel::new_cuda_on_device(preset, paths, *dev)
                            }
                            ExecutionTarget::Gpu { .. } => {
                                RetouchEndpointModel::new_accelerated_strict(preset, paths)
                            }
                        }
                        .with_context(|| format!("load retouch model {}", preset.key()))?;
                        let post_digests = (if preset == pm_ai::retouch_endpoint::RetouchPreset::EyeBag {
                            session.cache_hub.retouch_digests(dir, preset, true)?.context("Qyd pair identity missing")
                        } else { session.cache_hub.model_digests(model.model_path()) })
                            .with_context(|| {
                                format!(
                                    "pinned retouch model '{}' missing after load",
                                    preset.key()
                                )
                            })?;
                        anyhow::ensure!(
                            post_digests == (model_sha, ext_sha),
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
                if let Some(actual_cpu) = loaded {
                    let lease = ticket.finish_running_checked(resident_bytes, actual_cpu)?;
                    fallback = !self.cpu && actual_cpu;
                    (slot, Some(lease), workspace, actual_cpu)
                } else {
                    // Constructors only verify files. Keep Loading and its budget until first use.
                    ticket.check_device_generation()?;
                    pending = Some((ticket, resident_bytes));
                    (slot, None, workspace, target_is_cpu)
                }
            }
        };
        debug_assert_ne!(slot_lease.is_some(), pending.is_some());
        if !auxiliary { session.retouch.models[i] = Arc::clone(&slot); }
        session.diagnostics.detailed.ort_load_ms += started.elapsed().as_secs_f64() * 1000.0;
        Ok(AcquiredModel {
            slot,
            key,
            target: target.clone(),
            _slot_lease: slot_lease,
            pending,
            _workspace: workspace,
            cpu,
            fallback,
        })
    }
}
