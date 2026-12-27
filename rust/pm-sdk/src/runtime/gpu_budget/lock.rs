use super::ledger::DEFAULT_LEGACY_OWNER_ID;
use super::{GlobalGpuBudgetCoordinator, NvmlPhysicalVramProbe};
use fs4::FileExt;
use pm_render_contract::gpu_budget::{
    ExportVramPlan, GpuAdmissionDecision, GpuBudgetCoordinator, GpuBudgetLedgerReport,
    GpuBudgetSnapshot, GpuComponentKind, GpuOwnerFootprint, GpuReservationRequest,
    PhysicalDeviceKey, EXPORT_MIN_PHYSICAL_FREE_FLOOR_BYTES,
};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};

pub struct CrossProcessGpuLock {
    file: Option<File>,
}

impl Drop for CrossProcessGpuLock {
    fn drop(&mut self) {
        if let Some(f) = self.file.take() {
            let _ = FileExt::unlock(&f);
        }
    }
}

impl GlobalGpuBudgetCoordinator {
    /// Cross-process advisory OS lock for heavy GPU model loads and heavy GPU execution segments.
    pub fn acquire_cross_process_gpu_lock(&self) -> anyhow::Result<Option<CrossProcessGpuLock>> {
        let Some(dir) = &self.lock_dir else {
            return Ok(None);
        };
        fs::create_dir_all(dir)?;
        let path = dir.join(format!("{}.lock", self.device_key.stable_lock_name()));
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .open(&path)?;
        FileExt::lock(&file)?;
        Ok(Some(CrossProcessGpuLock { file: Some(file) }))
    }
}

impl GpuBudgetCoordinator for GlobalGpuBudgetCoordinator {
    fn device_key(&self) -> &PhysicalDeviceKey {
        &self.device_key
    }

    fn device_generation(&self) -> u64 {
        self.device_generation.load(Ordering::Acquire)
    }

    fn device_lost(&self) {
        self.device_generation.fetch_add(1, Ordering::AcqRel);
        self.prewarm_epoch.fetch_add(1, Ordering::AcqRel);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.verified_shape_peaks.clear();
        self.trace(&st, "device_lost", || serde_json::Value::Null);
    }

    fn snapshot(&self) -> GpuBudgetSnapshot {
        let (tier, sample) = self.resolved_tier();
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        GpuBudgetSnapshot {
            tier_name: tier.tier_name.to_string(),
            conservative_mode: tier.conservative_mode,
            wgpu_working_set_bytes: st.wgpu_working_set_bytes,
            wgpu_idle_pool_bytes: st.wgpu_idle_pool_bytes,
            ort_session_bytes: st.ort_session_bytes,
            active_workspace_bytes: st.active_workspace_bytes,
            staging_bytes: st.staging_bytes,
            active_reservations: st.reservations.len(),
            pending_physical_bytes: st.pending_bytes(),
            device_generation: self.device_generation(),
            cuda_context_bytes: st.cuda_context_bytes,
            pipeline_build_bytes: st.pipeline_build_bytes,
            reserved_sessions: st.reserved_sessions,
            global_session_cap: tier.global_session_cap,
            app_cap_bytes: tier.app_cap_bytes,
            physical_free_bytes: sample.map(|s| s.free_bytes),
            ledger_peak_bytes: st.ledger_peak_bytes,
            physical_used_peak_bytes: st.physical_used_peak_bytes,
            pressure_active: self.pressure_active.load(Ordering::Acquire),
            speculative_paused: self.speculative_paused.load(Ordering::Acquire),
        }
    }

    fn try_acquire(&self, request: &GpuReservationRequest) -> GpuAdmissionDecision {
        self.try_acquire_inner(request, None, 0)
    }

    fn release(&self, reservation_id: u64, observed_peak_bytes: Option<u64>) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let Some(res) = st.reservations.remove(&reservation_id) else {
            return;
        };
        st.recompute_component_aggregates();
        if let Some(peak) = observed_peak_bytes {
            st.ledger_peak_bytes = st.ledger_peak_bytes.max(peak);
        }
        self.trace(&st, "release", || serde_json::json!({"id":reservation_id,
            "resident":res.resident_bytes, "workspace":res.workspace_bytes, "transfer":res.transfer_bytes}));
        self.reservations_changed.notify_all();
    }

    fn try_update_wgpu_pool(&self, owner: &GpuOwnerFootprint) -> Result<(), String> {
        self.try_update_wgpu_pool_with_pending(owner, None)
    }

    fn try_update_wgpu_pool_with_pending(
        &self, owner: &GpuOwnerFootprint, pending_bytes: Option<u64>,
    ) -> Result<(), String> {
        // Composition can grow after all inference leases are released. Recheck
        // the full ledger after each successful eviction, outside both locks.
        for round in 0..=16 {
            let _gate = self.admission.lock().unwrap_or_else(|p| p.into_inner());
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let before = st.owners.get(&owner.owner_id).map_or(0, GpuOwnerFootprint::total_bytes);
            let after = owner.total_bytes();
            let growth = after.saturating_sub(before);
            let previous = st.pending_pools.get(&owner.owner_id).copied().unwrap_or(0);
            let pending = pending_bytes.unwrap_or_else(|| {
                previous.saturating_sub(before.saturating_sub(after)).saturating_add(growth)
            });
            if pending > after || pending > previous.saturating_add(growth) {
                return Err("invalid pending GPU pool bytes".into());
            }
            let mut sample = None;
            if growth > 0 {
                drop(st);
                let (tier, physical) = self.resolved_tier();
                sample = physical;
                st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                self.prewarm_epoch.fetch_add(1, Ordering::AcqRel);
                let phys_delta = pending.saturating_sub(previous);
                // Rebinding charges all live bytes to the cap, but residency is already in the sample.
                if let Err(reason) = st.check_growth(growth, phys_delta, &tier, sample, 0) {
                    self.pressure_active.store(true, Ordering::Release);
                    self.speculative_paused.store(true, Ordering::Release);
                    self.trace(&st, "pool_deny", || serde_json::json!({"owner":owner.owner_id,
                        "requested":growth,"reason":reason,"round":round}));
                    // Only safe model-pool / standalone-ORT hooks and OTHER engines' non-blocking
                    // eviction hooks run here so we never re-enter the allocating engine's mutex.
                    let reclaim: Vec<_> = st.reclaim_hooks.iter().filter(|h| {
                        h.id.as_deref().is_some_and(|id| id.starts_with("retouch_model_pool:")
                            || id.starts_with("analysis_model_pool:")
                            || id.starts_with("standalone_ort:"))
                    }).map(|h| h.hook.clone())
                    .chain(
                        st.engine_evict_hooks.iter()
                            .filter(|(id, _)| id.as_str() != owner.owner_id.as_str())
                            .map(|(_, hook)| hook.clone()),
                    )
                    .collect();
                    drop(st);
                    drop(_gate);
                    if round < 16 && reclaim.iter().any(|hook| hook() > 0) {
                        continue;
                    }
                    // Tier 2: When an export scope is active and cache eviction has been attempted,
                    // dynamically relax the safety floor down to 256 MiB (when physical free >= 384 MiB)
                    // instead of hard-failing with a rigid 1 GiB floor on tight VRAM.
                    if self.export_active() {
                        let _gate = self.admission.lock().unwrap_or_else(|p| p.into_inner());
                        let (tier, fresh_sample) = self.resolved_tier();
                        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                        let before2 = st.owners.get(&owner.owner_id).map_or(0, GpuOwnerFootprint::total_bytes);
                        let growth2 = after.saturating_sub(before2);
                        let previous2 = st.pending_pools.get(&owner.owner_id).copied().unwrap_or(0);
                        let pending2 = pending_bytes.unwrap_or_else(|| {
                            previous2.saturating_sub(before2.saturating_sub(after)).saturating_add(growth2)
                        });
                        let phys_delta2 = pending2.saturating_sub(previous2);
                        let relaxed_floor = fresh_sample
                            .and_then(|s| tier.export_backoff_floor_bytes(s.free_bytes));
                        if let Some(floor) = relaxed_floor {
                            if st.check_growth_with_floor(
                                growth2,
                                phys_delta2,
                                &tier,
                                fresh_sample,
                                0,
                                Some(floor),
                            ).is_ok() {
                                if pending2 == 0 {
                                    st.pending_pools.remove(&owner.owner_id);
                                } else if pending2 != previous2 {
                                    st.pending_pools.insert(owner.owner_id.clone(), pending2);
                                }
                                st.owners.insert(owner.owner_id.clone(), owner.clone());
                                st.recompute_peaks(fresh_sample);
                                self.trace(&st, "pool_export_backoff", || serde_json::json!({
                                    "owner": owner.owner_id,
                                    "before": before2,
                                    "after": after,
                                    "physical_free": fresh_sample.map(|s| s.free_bytes),
                                    "nominal_floor": tier.min_physical_free_bytes,
                                    "relaxed_floor": floor,
                                }));
                                return Ok(());
                            }
                        }
                        let free_mib = fresh_sample
                            .map(|s| format!("{:.1}", s.free_bytes as f64 / (1024.0 * 1024.0)))
                            .unwrap_or_else(|| "unknown".into());
                        let min_floor_mib = EXPORT_MIN_PHYSICAL_FREE_FLOOR_BYTES / (1024 * 1024);
                        return Err(format!(
                            "{reason} [export_vram_exhausted: free_mib={free_mib}, pending_bytes={}, new_bytes={phys_delta2}, min_floor_mib={min_floor_mib}, eviction_attempted=true]",
                            st.pending_bytes()
                        ));
                    }
                    return Err(reason);
                }
            }
            if pending == 0 {
                st.pending_pools.remove(&owner.owner_id);
            } else if pending != previous {
                st.pending_pools.insert(owner.owner_id.clone(), pending);
            }
            st.owners.insert(owner.owner_id.clone(), owner.clone());
            st.recompute_peaks(sample);
            self.trace(&st, "pool", || serde_json::json!({"owner":owner,"before":before,
                "after":after,"physical_free":sample.map(|s|s.free_bytes)}));
            return Ok(());
        }
        unreachable!()
    }

    fn confirm_wgpu_pool(&self, owner_id: &str) {
        let _gate = self.admission.lock().unwrap_or_else(|p| p.into_inner());
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(bytes) = st.pending_pools.remove(owner_id) {
            self.trace(&st, "pool_applied", || serde_json::json!({"owner":owner_id,"bytes":bytes}));
        }
    }

    fn update_wgpu_footprint(
        &self,
        working_set_bytes: u64,
        idle_pool_bytes: u64,
        pipeline_build_bytes: u64,
    ) {
        self.update_wgpu_footprint_for_owner(
            DEFAULT_LEGACY_OWNER_ID,
            working_set_bytes,
            idle_pool_bytes,
            pipeline_build_bytes,
        );
    }

    fn update_cuda_context_bytes(&self, cuda_context_bytes: u64) {
        self.update_owner_component_bytes(
            DEFAULT_LEGACY_OWNER_ID,
            GpuComponentKind::CudaContext,
            cuda_context_bytes,
        );
    }

    fn update_wgpu_footprint_for_owner(
        &self,
        owner_id: &str,
        working_set_bytes: u64,
        idle_pool_bytes: u64,
        pipeline_build_bytes: u64,
    ) {
        let sample = self.probe.probe(&self.device_key);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let owner = st
            .owners
            .entry(owner_id.to_string())
            .or_insert_with(|| GpuOwnerFootprint {
                owner_id: owner_id.to_string(),
                ..Default::default()
            });
        owner.wgpu_working_set_bytes = working_set_bytes;
        owner.wgpu_idle_pool_bytes = idle_pool_bytes;
        owner.pipeline_build_bytes = pipeline_build_bytes;
        st.recompute_peaks(sample);
    }

    fn update_owner_component_bytes(
        &self,
        owner_id: &str,
        component: GpuComponentKind,
        bytes: u64,
    ) {
        let sample = self.probe.probe(&self.device_key);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let owner = st
            .owners
            .entry(owner_id.to_string())
            .or_insert_with(|| GpuOwnerFootprint {
                owner_id: owner_id.to_string(),
                ..Default::default()
            });
        match component {
            GpuComponentKind::WgpuWorkingSet => owner.wgpu_working_set_bytes = bytes,
            GpuComponentKind::WgpuIdlePool => owner.wgpu_idle_pool_bytes = bytes,
            GpuComponentKind::WgpuPipelineBuild => owner.pipeline_build_bytes = bytes,
            GpuComponentKind::OrtSession => owner.ort_session_bytes = bytes,
            GpuComponentKind::OrtWorkspace => owner.active_workspace_bytes = bytes,
            GpuComponentKind::PmAi => owner.pm_ai_bytes = bytes,
            GpuComponentKind::StagingBuffer => owner.staging_bytes = bytes,
            GpuComponentKind::CudaContext => owner.cuda_context_bytes = bytes,
        }
        st.recompute_peaks(sample);
    }

    fn release_owner(&self, owner_id: &str) {
        let _gate = self.admission.lock().unwrap_or_else(|p| p.into_inner());
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.pending_pools.remove(owner_id);
        st.owners.remove(owner_id);
        st.recompute_peaks(None);
        self.trace(&st, "owner_release", || serde_json::json!({"owner":owner_id}));
    }

    fn report(&self) -> GpuBudgetLedgerReport {
        let (tier, sample) = self.resolved_tier();
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let snapshot = GpuBudgetSnapshot {
            tier_name: tier.tier_name.to_string(),
            conservative_mode: tier.conservative_mode,
            wgpu_working_set_bytes: st.wgpu_working_set_bytes,
            wgpu_idle_pool_bytes: st.wgpu_idle_pool_bytes,
            ort_session_bytes: st.ort_session_bytes,
            active_workspace_bytes: st.active_workspace_bytes,
            staging_bytes: st.staging_bytes,
            active_reservations: st.reservations.len(),
            pending_physical_bytes: st.pending_bytes(),
            device_generation: self.device_generation(),
            cuda_context_bytes: st.cuda_context_bytes,
            pipeline_build_bytes: st.pipeline_build_bytes,
            reserved_sessions: st.reserved_sessions,
            global_session_cap: tier.global_session_cap,
            app_cap_bytes: tier.app_cap_bytes,
            physical_free_bytes: sample.map(|s| s.free_bytes),
            ledger_peak_bytes: st.ledger_peak_bytes,
            physical_used_peak_bytes: st.physical_used_peak_bytes,
            pressure_active: self.pressure_active.load(Ordering::Acquire),
            speculative_paused: self.speculative_paused.load(Ordering::Acquire),
        };
        let mut owners: Vec<GpuOwnerFootprint> = st.owners.values().cloned().collect();
        owners.sort_by(|a, b| a.owner_id.cmp(&b.owner_id));
        GpuBudgetLedgerReport {
            canonical_gpu_id: self.device_key.canonical_uuid_or_key(),
            device_key: self.device_key.clone(),
            snapshot,
            owners,
            pm_ai_bytes: st.pm_ai_bytes,
            staging_bytes: st.staging_bytes,
        }
    }

    fn foreground_active(&self) -> bool {
        self.foreground_active.load(Ordering::Acquire) || self.foreground_leases.load(Ordering::Acquire) != 0
    }

    fn set_foreground_active(&self, active: bool) {
        self.foreground_active.store(active, Ordering::Release);
        if active { self.prewarm_epoch.fetch_add(1, Ordering::AcqRel); }
    }

    fn pressure_trim_requested(&self) -> bool {
        self.pressure_active.load(Ordering::Acquire)
    }

    fn enter_export_scope(&self) {
        self.export_leases.fetch_add(1, Ordering::AcqRel);
        self.prewarm_epoch.fetch_add(1, Ordering::AcqRel);
    }

    fn leave_export_scope(&self) {
        let _ = self
            .export_leases
            .try_update(Ordering::AcqRel, Ordering::Acquire, |n| Some(n.saturating_sub(1)));
        self.clear_pressure_flags_if_relaxed();
    }

    fn export_active(&self) -> bool {
        self.export_leases.load(Ordering::Acquire) != 0
    }

    fn trigger_export_eviction(&self, exclude_owner: Option<&str>) -> usize {
        self.speculative_paused.store(true, Ordering::Release);
        self.prewarm_epoch.fetch_add(1, Ordering::AcqRel);
        let hooks: Vec<super::ProgressReclaimHook> = {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            st.reclaim_hooks
                .iter()
                .filter(|h| {
                    h.id.as_deref().is_some_and(|id| {
                        id.starts_with("retouch_model_pool:")
                            || id.starts_with("analysis_model_pool:")
                            || id.starts_with("standalone_ort:")
                    })
                })
                .map(|h| h.hook.clone())
                .chain(
                    st.engine_evict_hooks
                        .iter()
                        .filter(|(id, _)| exclude_owner.is_none_or(|ex| id.as_str() != ex))
                        .map(|(_, hook)| hook.clone()),
                )
                .collect()
        };
        let mut total = 0usize;
        for hook in hooks {
            total = total.saturating_add(hook());
        }
        if total > 0 {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            self.trace(&st, "export_evict", || serde_json::json!({
                "freed_units": total,
                "exclude_owner": exclude_owner,
            }));
        }
        total
    }

    fn export_vram_plan(&self) -> ExportVramPlan {
        let (tier, sample) = self.resolved_tier();
        tier.export_vram_plan(sample.map(|s| s.free_bytes))
    }

    fn register_engine_eviction_hook(
        &self,
        owner_id: &str,
        hook: Arc<dyn Fn() -> usize + Send + Sync>,
    ) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.engine_evict_hooks.insert(owner_id.to_string(), hook);
    }

    fn unregister_engine_eviction_hook(&self, owner_id: &str) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.engine_evict_hooks.remove(owner_id);
    }
}

static GLOBAL_COORDINATORS: OnceLock<Mutex<HashMap<String, Arc<GlobalGpuBudgetCoordinator>>>> =
    OnceLock::new();

pub fn global_gpu_coordinator(
    key: PhysicalDeviceKey,
    lock_dir: Option<PathBuf>,
) -> Arc<GlobalGpuBudgetCoordinator> {
    pm_render_contract::gpu_budget::install_gpu_budget_lookup(|id| {
        let map = GLOBAL_COORDINATORS.get()?.lock().unwrap_or_else(|p| p.into_inner());
        Some(map.get(id)?.clone())
    });
    let canonical = key.canonical_uuid_or_key();
    let map = GLOBAL_COORDINATORS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
    Arc::clone(guard.entry(canonical).or_insert_with(|| {
        let mut coordinator = GlobalGpuBudgetCoordinator::new(key, Arc::new(NvmlPhysicalVramProbe), lock_dir);
        // Explicit user overrides: `PM_GPU_TIER` (`8gb`/`12gb`/`16gb`/`20gb`/`24gb`/`conservative`),
        // `PM_GPU_BUDGET_MIB` (MiB app cap; also lifts conservative_unknown upward),
        // and `PM_GPU_SESSION_CAP` (max concurrent resident GPU sessions, 1..=64).
        if let Some(tier) = std::env::var("PM_GPU_TIER")
            .ok()
            .and_then(|value| pm_render_contract::gpu_budget::GpuBudgetTierConfig::from_tier_name(&value))
        {
            *coordinator.tier_override.lock().unwrap_or_else(|p| p.into_inner()) = Some(tier);
        }
        coordinator.app_limit = std::env::var("PM_GPU_BUDGET_MIB").ok().and_then(|value| {
            value.trim().parse::<u64>().ok()?.checked_mul(1024 * 1024)
        });
        coordinator.session_cap_override = std::env::var("PM_GPU_SESSION_CAP")
            .ok()
            .and_then(|value| value.trim().parse::<usize>().ok())
            .filter(|&cap| cap > 0)
            .map(|cap| cap.min(64));
        Arc::new(coordinator)
    }))
}

pub fn all_global_gpu_coordinators() -> Vec<Arc<GlobalGpuBudgetCoordinator>> {
    GLOBAL_COORDINATORS
        .get()
        .map(|m| {
            m.lock()
                .unwrap_or_else(|p| p.into_inner())
                .values()
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

pub fn global_gpu_coordinator_count_for_test() -> usize {
    GLOBAL_COORDINATORS
        .get()
        .map(|m| m.lock().unwrap_or_else(|p| p.into_inner()).len())
        .unwrap_or(0)
}
