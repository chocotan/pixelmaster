//! Physical-device GPU budget coordinator shared across UI Bridge, persistent worker Bridge,
//! model pool, semantic analysis, RAW AI denoise, and startup prewarm (`P0-1`).

mod ledger;
mod lock;
mod nvml;
#[cfg(test)]
mod tests;

pub use ledger::{ProgressReclaimHook, ReclaimHook};
pub use lock::{
    all_global_gpu_coordinators, global_gpu_coordinator, global_gpu_coordinator_count_for_test,
    CrossProcessGpuLock,
};
#[cfg(target_os = "macos")]
pub(crate) use nvml::macos_physical_ram_bytes;
pub use nvml::{NvmlPhysicalVramProbe, PhysicalVramProbe, PhysicalVramSample};

use ledger::{LedgerState, RegisteredReclaimHook, SlotLedgerEntry};
use pm_render_contract::gpu_budget::{
    GpuAdmissionDecision, GpuBudgetCoordinator, GpuBudgetTierConfig, GpuModelSlotState,
    GpuPriority, GpuReservationRequest, PhysicalDeviceKey,
};
#[cfg(test)]
use pm_render_contract::gpu_budget::{
    peak_reservation_bytes, GpuComponentKind, GpuConsumerKind,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Process-shared physical GPU budget coordinator (`P0-1`).
pub struct GlobalGpuBudgetCoordinator {
    device_key: PhysicalDeviceKey,
    probe: Arc<dyn PhysicalVramProbe>,
    app_limit: Option<u64>,
    session_cap_override: Option<usize>,
    lock_dir: Option<PathBuf>,
    foreground_active: AtomicBool,
    foreground_leases: AtomicUsize,
    export_leases: AtomicUsize,
    prewarm_epoch: AtomicU64,
    device_generation: AtomicU64,
    admission: Mutex<()>,
    pressure_active: AtomicBool,
    speculative_paused: AtomicBool,
    tier_override: Mutex<Option<GpuBudgetTierConfig>>,
    state: Mutex<LedgerState>,
    reservations_changed: Condvar,
}

impl GlobalGpuBudgetCoordinator {
    pub fn new(
        device_key: PhysicalDeviceKey,
        probe: Arc<dyn PhysicalVramProbe>,
        lock_dir: Option<PathBuf>,
    ) -> Self {
        Self {
            device_key,
            probe,
            app_limit: None,
            session_cap_override: None,
            lock_dir,
            foreground_active: AtomicBool::new(false),
            foreground_leases: AtomicUsize::new(0),
            export_leases: AtomicUsize::new(0),
            prewarm_epoch: AtomicU64::new(1),
            device_generation: AtomicU64::new(1),
            admission: Mutex::new(()),
            pressure_active: AtomicBool::new(false),
            speculative_paused: AtomicBool::new(false),
            tier_override: Mutex::new(None),
            state: Mutex::new(LedgerState {
                next_id: 1,
                ..Default::default()
            }),
            reservations_changed: Condvar::new(),
        }
    }

    /// Wait up to `timeout` for another thread's exclusive GPU reservation to release,
    /// checking cancellation between short slices. Returns `true` if contention cleared,
    /// or `false` immediately if no other thread holds a reservation (avoiding self-deadlock).
    pub(crate) fn wait_until_exclusive_clear(
        &self,
        timeout: std::time::Duration,
        check: impl Fn() -> anyhow::Result<()>,
    ) -> anyhow::Result<bool> {
        let current = std::thread::current().id();
        let deadline = std::time::Instant::now() + timeout;
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let has_other = |st: &LedgerState| st.reservations.values().any(|r| r.thread != current);
        if !has_other(&st) {
            return Ok(false);
        }
        loop {
            drop(st);
            check()?;
            let now = std::time::Instant::now();
            if now >= deadline {
                return Ok(false);
            }
            let slice = (deadline - now).min(std::time::Duration::from_millis(15));
            st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if !has_other(&st) {
                return Ok(true);
            }
            let (guard, _) = self
                .reservations_changed
                .wait_timeout(st, slice)
                .unwrap_or_else(|p| p.into_inner());
            st = guard;
            if !has_other(&st) {
                return Ok(true);
            }
        }
    }

    pub(crate) fn enter_foreground(&self) {
        self.foreground_leases.fetch_add(1, Ordering::AcqRel);
        self.prewarm_epoch.fetch_add(1, Ordering::AcqRel);
    }

    pub(crate) fn leave_foreground(&self) {
        self.foreground_leases.fetch_sub(1, Ordering::AcqRel);
    }

    pub(crate) fn prewarm_epoch(&self) -> u64 {
        self.prewarm_epoch.load(Ordering::Acquire)
    }

    pub(crate) fn can_prewarm(&self, epoch: u64) -> bool {
        !self.foreground_active()
            && !self.export_active()
            && !self.speculative_paused.load(Ordering::Acquire)
            && self.prewarm_epoch() == epoch
            && self
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .reservations
                .values()
                .all(|r| r.priority == GpuPriority::Speculative)
    }

    pub fn register_reclaim_hook(&self, hook: ReclaimHook) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.reclaim_hooks.push(RegisteredReclaimHook {
            id: None,
            hook: Arc::new(move || {
                hook();
                1
            }),
        });
    }

    /// Register or replace an idempotent, progress-reporting reclaim hook keyed by `id`
    /// (e.g., `"retouch_model_pool"` per physical GPU UUID).
    pub fn register_keyed_reclaim_hook(&self, id: impl Into<String>, hook: ProgressReclaimHook) {
        let id = id.into();
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(existing) = st
            .reclaim_hooks
            .iter_mut()
            .find(|h| h.id.as_deref() == Some(id.as_str()))
        {
            existing.hook = hook;
        } else {
            st.reclaim_hooks.push(RegisteredReclaimHook {
                id: Some(id),
                hook,
            });
        }
    }

    pub fn reclaim_hook_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .reclaim_hooks
            .len()
    }

    pub fn record_verified_shape_peak(&self, model_id: &str, shape_key: &str, peak_bytes: u64) {
        if peak_bytes == 0 {
            return;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let entry = st
            .verified_shape_peaks
            .entry((model_id.to_string(), shape_key.to_string()))
            .or_insert(0);
        *entry = (*entry).max(peak_bytes);
    }

    /// Record a genuinely observed workspace peak only if the device generation has not changed.
    /// Rejects zero-byte observations and traces provenance so calibration is strictly auditable.
    pub fn record_verified_shape_peak_for_generation(
        &self,
        expected_generation: u64,
        model_id: &str,
        shape_key: &str,
        peak_bytes: u64,
        source: &'static str,
    ) -> bool {
        if peak_bytes == 0 {
            return false;
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if self.device_generation() != expected_generation {
            return false;
        }
        let entry = st
            .verified_shape_peaks
            .entry((model_id.to_string(), shape_key.to_string()))
            .or_insert(0);
        let updated = (*entry).max(peak_bytes);
        *entry = updated;
        self.trace(&st, "calibrate", || {
            serde_json::json!({
                "slot": model_id,
                "shape": shape_key,
                "observed_peak_bytes": peak_bytes,
                "recorded_peak_bytes": updated,
                "source": source,
            })
        });
        true
    }

    pub fn verified_shape_peak(&self, model_id: &str, shape_key: &str) -> Option<u64> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .verified_shape_peaks
            .get(&(model_id.to_string(), shape_key.to_string()))
            .copied()
    }

    pub fn verified_shape_peak_for_generation(
        &self,
        expected_generation: u64,
        model_id: &str,
        shape_key: &str,
    ) -> Option<u64> {
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if self.device_generation() != expected_generation {
            return None;
        }
        st.verified_shape_peaks
            .get(&(model_id.to_string(), shape_key.to_string()))
            .copied()
            .filter(|&bytes| bytes > 0)
    }

    pub fn try_acquire_with_transfer(
        &self,
        request: &GpuReservationRequest,
        transfer_bytes: u64,
    ) -> GpuAdmissionDecision {
        self.try_acquire_inner(request, None, transfer_bytes)
    }

    /// Track a model slot transition (`Unloaded / Loading / Ready / Running / Evicting`).
    /// Both `Loading` and `Running` remain accounted toward `ort_session_bytes` & `reserved_sessions`!
    pub fn set_model_slot_state(
        &self,
        slot_key: &str,
        next_state: GpuModelSlotState,
        resident_bytes: u64,
    ) {
        let sample = self.probe.probe(&self.device_key);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if next_state.counts_toward_budget() {
            let gen = st
                .slot_states
                .get(slot_key)
                .map(|s| s.generation)
                .unwrap_or(1);
            st.slot_states.insert(
                slot_key.to_string(),
                SlotLedgerEntry {
                    state: next_state,
                    generation: gen,
                    resident_bytes,
                },
            );
        } else {
            st.slot_states.remove(slot_key);
        }
        st.recompute_peaks(sample);
    }

    /// Generation-checked slot state transition used by pooled sessions so a late
    /// `RunningModelSlotGuard::drop` can never resurrect an `Evicting` or `Unloaded` slot.
    pub fn transition_slot_if_generation(
        &self,
        slot_key: &str,
        expected_generation: u64,
        next_state: GpuModelSlotState,
        resident_bytes: u64,
    ) -> bool {
        let _gate = self.admission.lock().unwrap_or_else(|p| p.into_inner());
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let Some(existing) = st.slot_states.get(slot_key).cloned() else {
            return false;
        };
        if existing.generation != expected_generation || resident_bytes > existing.resident_bytes {
            return false;
        }
        if existing.state == GpuModelSlotState::Evicting
            && next_state != GpuModelSlotState::Unloaded
        {
            return false;
        }
        if next_state.counts_toward_budget() {
            st.slot_states.insert(
                slot_key.to_string(),
                SlotLedgerEntry {
                    state: next_state,
                    generation: expected_generation,
                    resident_bytes,
                },
            );
        } else {
            st.slot_states.remove(slot_key);
        }
        st.recompute_peaks(None);
        self.trace(&st, "slot", || {
            serde_json::json!({
                "slot": slot_key,
                "generation": expected_generation,
                "state": next_state,
                "resident": resident_bytes,
            })
        });
        true
    }

    /// Atomically admit a GPU session slot (`Loading`, `generation`) plus transient workspace
    /// reservation without double-counting `ort_session_bytes` or `reserved_sessions`.
    pub fn try_acquire_model_slot(
        &self,
        slot_key: &str,
        generation: u64,
        request: &GpuReservationRequest,
    ) -> GpuAdmissionDecision {
        self.try_acquire_inner(request, Some((slot_key, generation)), 0)
    }

    pub(super) fn trace_model(
        &self,
        action: &str,
        key: &super::model_manager::ModelKey,
        generation: u64,
        actual_ep: Option<&str>,
    ) {
        if !Self::trace_enabled() && !pm_ai::portrait_trace::active() {
            return;
        }
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        self.trace(&st, action, || {
            serde_json::json!({
                "slot": key.slot_label(),
                "generation": generation,
                "actual_ep": actual_ep,
                "precision": key.precision,
            })
        });
    }

    fn trace_enabled() -> bool {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("PM_GPU_BUDGET_TRACE").as_deref() == Ok("1"))
    }

    fn trace(&self, st: &LedgerState, action: &str, detail: impl FnOnce() -> serde_json::Value) {
        use std::time::Instant;
        static START: OnceLock<Instant> = OnceLock::new();
        let enabled = Self::trace_enabled();
        if !enabled && !pm_ai::portrait_trace::active() {
            return;
        }
        let row = serde_json::json!({
            "action": action,
            "elapsed_us": START.get_or_init(Instant::now).elapsed().as_micros(),
            "device": self.device_key.canonical_uuid_or_key(),
            "device_generation": self.device_generation(),
            "configured_cap": self.app_limit,
            "ledger": st.total_bytes(),
            "peak": st.ledger_peak_bytes,
            "pending": st.pending_bytes(),
            "sessions": st.reserved_sessions,
            "resident_bytes": st.ort_session_bytes,
            "workspace_bytes": st.active_workspace_bytes.saturating_sub(st.staging_bytes),
            "transfer_bytes": st.staging_bytes,
            "reservations": st.reservations.len(),
            "detail": detail(),
        });
        if enabled {
            use std::io::Write;
            let _ = writeln!(std::io::stderr().lock(), "[pm-gpu-budget] {row}");
        }
        pm_ai::portrait_trace::event("gpu_budget", || row);
    }
}
