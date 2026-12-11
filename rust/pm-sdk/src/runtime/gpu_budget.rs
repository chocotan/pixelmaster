//! Physical-device GPU budget coordinator shared across UI Bridge, persistent worker Bridge,
//! model pool, semantic analysis, RAW AI denoise, and startup prewarm (`P0-1`).

use fs4::FileExt;
use pm_render_contract::gpu_budget::{
    peak_reservation_bytes, GpuAdmissionDecision, GpuBudgetCoordinator, GpuBudgetLedgerReport,
    GpuBudgetSnapshot, GpuBudgetTierConfig, GpuComponentKind, GpuConsumerKind, GpuModelSlotState,
    GpuOwnerFootprint, GpuPriority, GpuReservationRequest, PhysicalDeviceKey,
};
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fs::{self, File, OpenOptions};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicalVramSample {
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub used_bytes: u64,
}

pub trait PhysicalVramProbe: Send + Sync {
    fn probe(&self, key: &PhysicalDeviceKey) -> Option<PhysicalVramSample>;
}

/// Real NVML physical VRAM probe via dynamic `libnvidia-ml.so.1` lookup.
/// Returns `None` cleanly whenever NVML is unavailable so the coordinator falls back to
/// conservative unknown-VRAM mode instead of guessing.
#[derive(Debug, Default)]
pub struct NvmlPhysicalVramProbe;

#[cfg(target_os = "linux")]
mod nvml_dl {
    use super::*;
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    struct NvmlSymbols {
        by_uuid: Option<unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int>,
        by_idx: Option<unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int>,
        mem_info: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
    }

    // Function pointers resolved from `RTLD_NODELETE` NVML handle live for process lifetime.
    unsafe impl Send for NvmlSymbols {}
    unsafe impl Sync for NvmlSymbols {}

    fn nvml_symbols() -> Option<&'static NvmlSymbols> {
        static SYMS: OnceLock<Option<NvmlSymbols>> = OnceLock::new();
        SYMS.get_or_init(|| unsafe {
            // RTLD_NOW (0x2) | RTLD_NODELETE (0x1000) keeps NVML initialized once per process.
            let handle = dlopen(c"libnvidia-ml.so.1".as_ptr(), 0x1002);
            if handle.is_null() {
                return None;
            }
            let init_sym = dlsym(handle, c"nvmlInit_v2".as_ptr());
            let by_uuid_sym = dlsym(handle, c"nvmlDeviceGetHandleByUUID".as_ptr());
            let by_idx_sym = dlsym(handle, c"nvmlDeviceGetHandleByIndex_v2".as_ptr());
            let mem_sym = dlsym(handle, c"nvmlDeviceGetMemoryInfo".as_ptr());
            if init_sym.is_null()
                || mem_sym.is_null()
                || (by_uuid_sym.is_null() && by_idx_sym.is_null())
            {
                return None;
            }
            let init: unsafe extern "C" fn() -> c_int = std::mem::transmute(init_sym);
            if init() != 0 {
                return None;
            }
            Some(NvmlSymbols {
                by_uuid: (!by_uuid_sym.is_null()).then(|| std::mem::transmute(by_uuid_sym)),
                by_idx: (!by_idx_sym.is_null()).then(|| std::mem::transmute(by_idx_sym)),
                mem_info: std::mem::transmute(mem_sym),
            })
        })
        .as_ref()
    }

    pub(super) fn query(key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
        let syms = nvml_symbols()?;
        unsafe {
            let mut dev = std::ptr::null_mut();
            let mut got = false;
            if let (Some(by_uuid), Some(uuid)) = (syms.by_uuid, &key.uuid) {
                if let Ok(c_uuid) = CString::new(uuid.as_str()) {
                    got = by_uuid(c_uuid.as_ptr(), &mut dev) == 0 && !dev.is_null();
                }
                if !got && !uuid.starts_with("GPU-") {
                    let prefixed = format!("GPU-{uuid}");
                    if let Ok(c_prefixed) = CString::new(prefixed) {
                        got = by_uuid(c_prefixed.as_ptr(), &mut dev) == 0 && !dev.is_null();
                    }
                }
            }
            if !got {
                if let (Some(by_idx), Some(idx)) = (syms.by_idx, key.device_index.filter(|i| *i >= 0))
                {
                    got = by_idx(idx as c_uint, &mut dev) == 0 && !dev.is_null();
                }
            }
            if !got {
                return None;
            }
            let mut mem = NvmlMemory::default();
            if (syms.mem_info)(dev, &mut mem) == 0 && mem.total > 0 {
                Some(PhysicalVramSample {
                    total_bytes: mem.total,
                    free_bytes: mem.free,
                    used_bytes: mem.used,
                })
            } else {
                None
            }
        }
    }
}

impl PhysicalVramProbe for NvmlPhysicalVramProbe {
    fn probe(&self, key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
        #[cfg(target_os = "linux")]
        {
            nvml_dl::query(key)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = key;
            None
        }
    }
}

pub type ReclaimHook = Arc<dyn Fn() + Send + Sync>;
pub type ProgressReclaimHook = Arc<dyn Fn() -> usize + Send + Sync>;

const DEFAULT_LEGACY_OWNER_ID: &str = "__legacy_default__";

#[derive(Clone)]
struct RegisteredReclaimHook {
    id: Option<String>,
    hook: ProgressReclaimHook,
}

#[derive(Clone, Debug)]
struct SlotLedgerEntry {
    state: GpuModelSlotState,
    generation: u64,
    resident_bytes: u64,
}

#[derive(Clone, Debug)]
struct ActiveReservation {
    resident_bytes: u64,
    workspace_bytes: u64,
    adds_model_session: bool,
    consumer: GpuConsumerKind,
}

#[derive(Default)]
struct LedgerState {
    wgpu_working_set_bytes: u64,
    wgpu_idle_pool_bytes: u64,
    ort_session_bytes: u64,
    active_workspace_bytes: u64,
    cuda_context_bytes: u64,
    pipeline_build_bytes: u64,
    pm_ai_bytes: u64,
    staging_bytes: u64,
    reserved_sessions: usize,
    active_heavy_gpu_segments: usize,
    ledger_peak_bytes: u64,
    physical_used_peak_bytes: u64,
    next_id: u64,
    reservations: HashMap<u64, ActiveReservation>,
    slot_states: HashMap<String, SlotLedgerEntry>,
    owners: HashMap<String, GpuOwnerFootprint>,
    verified_shape_peaks: HashMap<(String, String), u64>,
    reclaim_hooks: Vec<RegisteredReclaimHook>,
}

impl LedgerState {
    fn recompute_component_aggregates(&mut self) {
        let mut wgpu_work = 0u64;
        let mut wgpu_idle = 0u64;
        let mut pipe = 0u64;
        let mut cuda_ctx = 0u64;
        let mut pm_ai = 0u64;
        let mut staging = 0u64;
        let mut owner_ort = 0u64;
        let mut owner_ws = 0u64;
        for owner in self.owners.values() {
            wgpu_work = wgpu_work.saturating_add(owner.wgpu_working_set_bytes);
            wgpu_idle = wgpu_idle.saturating_add(owner.wgpu_idle_pool_bytes);
            pipe = pipe.saturating_add(owner.pipeline_build_bytes);
            cuda_ctx = cuda_ctx.saturating_add(owner.cuda_context_bytes);
            pm_ai = pm_ai.saturating_add(owner.pm_ai_bytes);
            staging = staging.saturating_add(owner.staging_bytes);
            owner_ort = owner_ort.saturating_add(owner.ort_session_bytes);
            owner_ws = owner_ws.saturating_add(owner.active_workspace_bytes);
        }

        let mut slot_ort = 0u64;
        let mut slot_count = 0usize;
        for slot in self.slot_states.values() {
            if slot.state.counts_toward_budget() {
                slot_ort = slot_ort.saturating_add(slot.resident_bytes);
                slot_count += 1;
            }
        }

        let mut res_ort = 0u64;
        let mut res_sessions = 0usize;
        let mut res_ws = 0u64;
        for res in self.reservations.values() {
            if res.adds_model_session {
                res_ort = res_ort.saturating_add(res.resident_bytes);
                res_sessions += 1;
            }
            res_ws = res_ws.saturating_add(res.workspace_bytes);
        }

        self.wgpu_working_set_bytes = wgpu_work;
        self.wgpu_idle_pool_bytes = wgpu_idle;
        self.pipeline_build_bytes = pipe;
        self.cuda_context_bytes = cuda_ctx;
        self.pm_ai_bytes = pm_ai;
        self.staging_bytes = staging;
        self.ort_session_bytes = slot_ort.saturating_add(res_ort).saturating_add(owner_ort);
        self.reserved_sessions = slot_count.saturating_add(res_sessions);
        // Roll pm-ai & staging into `active_workspace_bytes` so `GpuBudgetSnapshot::total_ledger_bytes`
        // accurately accounts all non-session GPU buffers without breaking snapshot fields.
        self.active_workspace_bytes = res_ws
            .saturating_add(owner_ws)
            .saturating_add(pm_ai)
            .saturating_add(staging);
    }

    fn total_bytes(&self) -> u64 {
        self.wgpu_working_set_bytes
            .saturating_add(self.wgpu_idle_pool_bytes)
            .saturating_add(self.ort_session_bytes)
            .saturating_add(self.active_workspace_bytes)
            .saturating_add(self.cuda_context_bytes)
            .saturating_add(self.pipeline_build_bytes)
    }

    fn recompute_peaks(&mut self, sample: Option<PhysicalVramSample>) {
        self.recompute_component_aggregates();
        let total = self.total_bytes();
        self.ledger_peak_bytes = self.ledger_peak_bytes.max(total);
        if let Some(s) = sample {
            self.physical_used_peak_bytes = self.physical_used_peak_bytes.max(s.used_bytes);
        }
    }
}

/// Process-shared physical GPU budget coordinator (`P0-1`).
pub struct GlobalGpuBudgetCoordinator {
    device_key: PhysicalDeviceKey,
    probe: Arc<dyn PhysicalVramProbe>,
    lock_dir: Option<PathBuf>,
    foreground_active: AtomicBool,
    pressure_active: AtomicBool,
    speculative_paused: AtomicBool,
    tier_override: Mutex<Option<GpuBudgetTierConfig>>,
    state: Mutex<LedgerState>,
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
            lock_dir,
            foreground_active: AtomicBool::new(false),
            pressure_active: AtomicBool::new(false),
            speculative_paused: AtomicBool::new(false),
            tier_override: Mutex::new(None),
            state: Mutex::new(LedgerState {
                next_id: 1,
                ..Default::default()
            }),
        }
    }

    pub fn set_tier_override_for_test(&self, tier: Option<GpuBudgetTierConfig>) {
        *self.tier_override.lock().unwrap_or_else(|p| p.into_inner()) = tier;
    }

    pub fn resolved_tier(&self) -> (GpuBudgetTierConfig, Option<PhysicalVramSample>) {
        // Probe strictly outside `self.state` and `self.tier_override` locks.
        let sample = self.probe.probe(&self.device_key);
        let override_tier = self
            .tier_override
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let tier = override_tier.unwrap_or_else(|| {
            GpuBudgetTierConfig::for_total_vram_bytes(sample.map(|s| s.total_bytes))
        });
        (tier, sample)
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
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let entry = st
            .verified_shape_peaks
            .entry((model_id.to_string(), shape_key.to_string()))
            .or_insert(0);
        *entry = (*entry).max(peak_bytes);
    }

    pub fn verified_shape_peak(&self, model_id: &str, shape_key: &str) -> Option<u64> {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .verified_shape_peaks
            .get(&(model_id.to_string(), shape_key.to_string()))
            .copied()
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
        let sample = self.probe.probe(&self.device_key);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let Some(existing) = st.slot_states.get(slot_key).cloned() else {
            return false;
        };
        if existing.generation != expected_generation {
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
        st.recompute_peaks(sample);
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
        self.try_acquire_inner(request, Some((slot_key, generation)))
    }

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

    pub fn clear_pressure_flags_if_relaxed(&self) {
        let (tier, sample) = self.resolved_tier();
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let under_app = st.total_bytes() <= (tier.app_cap_bytes * 4) / 5;
        let under_phys = sample
            .is_none_or(|s| s.free_bytes >= tier.min_physical_free_bytes);
        if under_app && under_phys {
            self.pressure_active.store(false, Ordering::Release);
            self.speculative_paused.store(false, Ordering::Release);
        }
    }

    fn evaluate_and_reserve(
        &self,
        request: &GpuReservationRequest,
        tier: &GpuBudgetTierConfig,
        sample: Option<PhysicalVramSample>,
        st: &mut LedgerState,
        slot_binding: Option<(&str, u64)>,
    ) -> std::result::Result<u64, String> {
        st.recompute_component_aggregates();
        if request.priority == GpuPriority::Speculative {
            if tier.conservative_mode {
                return Err("conservative unknown-VRAM mode forbids speculative GPU prewarm".into());
            }
            if self.foreground_active.load(Ordering::Acquire) {
                return Err("foreground activity blocks speculative GPU prewarm".into());
            }
            if self.speculative_paused.load(Ordering::Acquire) {
                return Err("speculative GPU prewarm paused under memory pressure".into());
            }
        }

        if matches!(
            request.priority,
            GpuPriority::BackgroundPrep | GpuPriority::Speculative
        ) && request.verified_peak_workspace_bytes.is_none()
            && matches!(
                request.consumer,
                GpuConsumerKind::ModelLoad | GpuConsumerKind::Warmup | GpuConsumerKind::RawAi
            )
        {
            return Err(format!(
                "unverified (model, shape) '{}' blocked from background/speculative GPU",
                request.label
            ));
        }

        if tier.conservative_mode
            && st.active_heavy_gpu_segments > 0
            && matches!(
                request.consumer,
                GpuConsumerKind::ModelLoad
                    | GpuConsumerKind::Analysis
                    | GpuConsumerKind::RawAi
                    | GpuConsumerKind::AiRemove
                    | GpuConsumerKind::WorkerExport
            )
        {
            return Err("conservative mode enforces serial heavy GPU segments".into());
        }

        let workspace_reserve = request
            .verified_peak_workspace_bytes
            .map(peak_reservation_bytes)
            .unwrap_or(request.fallback_workspace_bytes);

        let slot_already_counted = slot_binding
            .and_then(|(k, _)| st.slot_states.get(k))
            .is_some_and(|s| s.state.counts_toward_budget());

        let additional_session_bytes = if request.adds_model_session && !slot_already_counted {
            request.resident_bytes
        } else {
            0
        };
        let additional_session_slots = usize::from(request.adds_model_session && !slot_already_counted);

        if additional_session_slots > 0 {
            if st.reserved_sessions.saturating_add(additional_session_slots) > tier.global_session_cap {
                return Err(format!(
                    "global GPU session cap reached ({}/{})",
                    st.reserved_sessions, tier.global_session_cap
                ));
            }
            if st.ort_session_bytes.saturating_add(additional_session_bytes)
                > tier.session_resident_cap_bytes
            {
                return Err(format!(
                    "session resident bytes {} exceeds tier cap {}",
                    st.ort_session_bytes.saturating_add(additional_session_bytes),
                    tier.session_resident_cap_bytes
                ));
            }
        }

        let needed_total = if slot_binding.is_some() {
            additional_session_bytes.saturating_add(workspace_reserve)
        } else {
            request.resident_bytes.saturating_add(workspace_reserve)
        };
        let next_total = st.total_bytes().saturating_add(needed_total);
        if next_total > tier.app_cap_bytes {
            return Err(format!(
                "app GPU ledger {} exceeds {} cap {}",
                next_total, tier.tier_name, tier.app_cap_bytes
            ));
        }

        if let Some(s) = sample {
            if s.free_bytes.saturating_sub(needed_total) < tier.min_physical_free_bytes {
                return Err(format!(
                    "physical free VRAM {} after reserving {} falls below floor {}",
                    s.free_bytes, needed_total, tier.min_physical_free_bytes
                ));
            }
        }

        let id = st.next_id;
        st.next_id += 1;

        let res_adds_session = if let Some((slot_key, generation)) = slot_binding {
            if request.adds_model_session {
                st.slot_states.insert(
                    slot_key.to_string(),
                    SlotLedgerEntry {
                        state: GpuModelSlotState::Loading,
                        generation,
                        resident_bytes: request.resident_bytes,
                    },
                );
            }
            false
        } else {
            request.adds_model_session
        };

        if matches!(
            request.consumer,
            GpuConsumerKind::ModelLoad
                | GpuConsumerKind::Analysis
                | GpuConsumerKind::RawAi
                | GpuConsumerKind::AiRemove
                | GpuConsumerKind::WorkerExport
        ) {
            st.active_heavy_gpu_segments += 1;
        }
        let stored_workspace = if request.adds_model_session || slot_binding.is_some() {
            workspace_reserve
        } else {
            workspace_reserve.saturating_add(request.resident_bytes)
        };
        st.reservations.insert(
            id,
            ActiveReservation {
                resident_bytes: if res_adds_session {
                    request.resident_bytes
                } else {
                    0
                },
                workspace_bytes: stored_workspace,
                adds_model_session: res_adds_session,
                consumer: request.consumer,
            },
        );
        st.recompute_peaks(sample);
        Ok(id)
    }

    fn try_acquire_inner(
        &self,
        request: &GpuReservationRequest,
        slot_binding: Option<(&str, u64)>,
    ) -> GpuAdmissionDecision {
        let (tier, sample) = self.resolved_tier();
        let first_err = {
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            match self.evaluate_and_reserve(request, &tier, sample, &mut st, slot_binding) {
                Ok(id) => return GpuAdmissionDecision::Granted { reservation_id: id },
                Err(reason) => reason,
            }
        };

        // Fixed downgrade chain: halt speculative work & run registered reclaim hooks outside locks.
        // Repeat up to bounded rounds while hooks make concrete freeing progress.
        self.speculative_paused.store(true, Ordering::Release);
        self.pressure_active.store(true, Ordering::Release);

        let mut last_err = first_err.clone();
        const MAX_RECLAIM_ROUNDS: usize = 16;
        for _ in 0..MAX_RECLAIM_ROUNDS {
            let hooks: Vec<ProgressReclaimHook> = {
                let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                st.reclaim_hooks.iter().map(|h| h.hook.clone()).collect()
            };
            if hooks.is_empty() {
                break;
            }
            let mut freed_any = 0usize;
            for hook in hooks {
                freed_any = freed_any.saturating_add(hook());
            }

            let (tier_retry, sample_retry) = self.resolved_tier();
            {
                let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                match self.evaluate_and_reserve(
                    request,
                    &tier_retry,
                    sample_retry,
                    &mut st,
                    slot_binding,
                ) {
                    Ok(id) => return GpuAdmissionDecision::Granted { reservation_id: id },
                    Err(reason) => last_err = reason,
                }
            }

            if freed_any == 0 {
                break;
            }
        }

        let reason = format!("{first_err}; after reclaim: {last_err}");
        if request.allow_cpu_fallback {
            GpuAdmissionDecision::DegradeToCpu { reason }
        } else {
            GpuAdmissionDecision::Rejected { reason }
        }
    }
}

impl GpuBudgetCoordinator for GlobalGpuBudgetCoordinator {
    fn device_key(&self) -> &PhysicalDeviceKey {
        &self.device_key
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
        self.try_acquire_inner(request, None)
    }

    fn release(&self, reservation_id: u64, observed_peak_bytes: Option<u64>) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let Some(res) = st.reservations.remove(&reservation_id) else {
            return;
        };
        if matches!(
            res.consumer,
            GpuConsumerKind::ModelLoad
                | GpuConsumerKind::Analysis
                | GpuConsumerKind::RawAi
                | GpuConsumerKind::AiRemove
                | GpuConsumerKind::WorkerExport
        ) {
            st.active_heavy_gpu_segments = st.active_heavy_gpu_segments.saturating_sub(1);
        }
        st.recompute_component_aggregates();
        if let Some(peak) = observed_peak_bytes {
            st.ledger_peak_bytes = st.ledger_peak_bytes.max(peak);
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
        let sample = self.probe.probe(&self.device_key);
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        st.owners.remove(owner_id);
        st.recompute_peaks(sample);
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
        self.foreground_active.load(Ordering::Acquire)
    }

    fn set_foreground_active(&self, active: bool) {
        self.foreground_active.store(active, Ordering::Release);
    }

    fn pressure_trim_requested(&self) -> bool {
        self.pressure_active.load(Ordering::Acquire)
    }
}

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

static GLOBAL_COORDINATORS: OnceLock<Mutex<HashMap<String, Arc<GlobalGpuBudgetCoordinator>>>> =
    OnceLock::new();

pub fn global_gpu_coordinator(
    key: PhysicalDeviceKey,
    lock_dir: Option<PathBuf>,
) -> Arc<GlobalGpuBudgetCoordinator> {
    let canonical = key.canonical_uuid_or_key();
    let map = GLOBAL_COORDINATORS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
    Arc::clone(guard.entry(canonical).or_insert_with(|| {
        Arc::new(GlobalGpuBudgetCoordinator::new(
            key,
            Arc::new(NvmlPhysicalVramProbe),
            lock_dir,
        ))
    }))
}

pub fn global_gpu_coordinator_count_for_test() -> usize {
    GLOBAL_COORDINATORS
        .get()
        .map(|m| m.lock().unwrap_or_else(|p| p.into_inner()).len())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockProbe(Mutex<Option<PhysicalVramSample>>);

    impl PhysicalVramProbe for MockProbe {
        fn probe(&self, _key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
            *self.0.lock().unwrap()
        }
    }

    #[test]
    fn budget_tiers_peak_formula_and_conservative_fallback() {
        const GIB: u64 = 1024 * 1024 * 1024;
        assert_eq!(peak_reservation_bytes(400 * 1024 * 1024), 500 * 1024 * 1024 + 256 * 1024 * 1024);

        let key = PhysicalDeviceKey {
            adapter_name: "Test GPU".into(),
            backend: "vulkan".into(),
            ..Default::default()
        };
        let probe = Arc::new(MockProbe(Mutex::new(None)));
        let coord = Arc::new(GlobalGpuBudgetCoordinator::new(key, probe.clone(), None));

        // Unknown VRAM -> ConservativeUnknown (max 4 sessions, blocks speculative GPU)
        let snap0 = coord.snapshot();
        assert!(snap0.conservative_mode);
        assert_eq!(snap0.global_session_cap, 4);
        let spec_res = coord.try_acquire(&GpuReservationRequest {
            consumer: GpuConsumerKind::Warmup,
            priority: GpuPriority::Speculative,
            resident_bytes: 128 * 1024 * 1024,
            verified_peak_workspace_bytes: Some(128 * 1024 * 1024),
            fallback_workspace_bytes: 0,
            adds_model_session: true,
            allow_cpu_fallback: false,
            label: "warmup".into(),
        });
        assert!(matches!(spec_res, GpuAdmissionDecision::Rejected { .. }));

        // Verify 12GB / 16GB / 24GB presets
        *probe.0.lock().unwrap() = Some(PhysicalVramSample {
            total_bytes: 12 * GIB,
            free_bytes: 10 * GIB,
            used_bytes: 2 * GIB,
        });
        assert_eq!(coord.snapshot().tier_name, "12gb");
        assert_eq!(coord.snapshot().global_session_cap, 10);
        assert_eq!(coord.snapshot().app_cap_bytes, 8 * GIB);

        *probe.0.lock().unwrap() = Some(PhysicalVramSample {
            total_bytes: 16 * GIB,
            free_bytes: 14 * GIB,
            used_bytes: 2 * GIB,
        });
        assert_eq!(coord.snapshot().tier_name, "16gb");
        assert_eq!(coord.snapshot().global_session_cap, 12);
        assert_eq!(coord.snapshot().app_cap_bytes, 11 * GIB);

        *probe.0.lock().unwrap() = Some(PhysicalVramSample {
            total_bytes: 24 * GIB,
            free_bytes: 20 * GIB,
            used_bytes: 4 * GIB,
        });
        assert_eq!(coord.snapshot().tier_name, "24gb");
        assert_eq!(coord.snapshot().global_session_cap, 16);
        assert_eq!(coord.snapshot().app_cap_bytes, 16 * GIB);
    }

    #[test]
    fn loading_and_running_slots_count_and_reclaim_degrades_to_cpu() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let key = PhysicalDeviceKey::default();
        let probe = Arc::new(MockProbe(Mutex::new(Some(PhysicalVramSample {
            total_bytes: 12 * GIB,
            free_bytes: 3 * GIB,
            used_bytes: 9 * GIB,
        }))));
        let coord = Arc::new(GlobalGpuBudgetCoordinator::new(key, probe, None));
        let reclaimed = Arc::new(AtomicBool::new(false));
        let reclaimed_flag = Arc::clone(&reclaimed);
        coord.register_reclaim_hook(Arc::new(move || {
            reclaimed_flag.store(true, Ordering::SeqCst);
        }));

        // Loading slot immediately counts against session cap and resident cap!
        coord.set_model_slot_state("slot-a", GpuModelSlotState::Loading, 512 * MIB);
        assert_eq!(coord.snapshot().reserved_sessions, 1);
        assert_eq!(coord.snapshot().ort_session_bytes, 512 * MIB);

        // Transition Loading -> Running must NOT double count or lose count
        coord.set_model_slot_state("slot-a", GpuModelSlotState::Running, 512 * MIB);
        assert_eq!(coord.snapshot().reserved_sessions, 1);
        assert_eq!(coord.snapshot().ort_session_bytes, 512 * MIB);

        // Large foreground request that breaches 2 GiB physical free floor invokes reclaim hook then degrades cleanly to CPU
        let dec = coord.try_acquire(&GpuReservationRequest {
            consumer: GpuConsumerKind::Analysis,
            priority: GpuPriority::Foreground,
            resident_bytes: 2 * GIB,
            verified_peak_workspace_bytes: Some(512 * MIB),
            fallback_workspace_bytes: 0,
            adds_model_session: false,
            allow_cpu_fallback: true,
            label: "big-fg-analysis".into(),
        });
        assert!(reclaimed.load(Ordering::SeqCst));
        assert!(matches!(dec, GpuAdmissionDecision::DegradeToCpu { .. }));
        assert!(coord.pressure_trim_requested());

        // Unload cleanly zeroes slot accounting
        coord.set_model_slot_state("slot-a", GpuModelSlotState::Unloaded, 512 * MIB);
        assert_eq!(coord.snapshot().reserved_sessions, 0);
        assert_eq!(coord.snapshot().ort_session_bytes, 0);
    }

    #[test]
    fn canonical_uuid_merges_coordinators_and_owners_accumulate_without_overwrite() {
        const MIB: u64 = 1024 * 1024;
        let k_vulkan = PhysicalDeviceKey {
            adapter_name: "NVIDIA RTX 4090".into(),
            backend: "vulkan".into(),
            uuid: Some("GPU-11223344-5566-7788-99aa-bbccddeeff00".into()),
            device_index: Some(1),
            ..Default::default()
        };
        let k_cuda = PhysicalDeviceKey {
            adapter_name: "CUDA Device 1".into(),
            backend: "cuda".into(),
            uuid: Some("112233445566778899AABBCCDDEEFF00".into()),
            device_index: Some(1),
            ..Default::default()
        };
        let c1 = global_gpu_coordinator(k_vulkan.clone(), None);
        let c2 = global_gpu_coordinator(k_cuda.clone(), None);
        assert!(Arc::ptr_eq(&c1, &c2));

        c1.update_wgpu_footprint_for_owner("session:ui", 300 * MIB, 100 * MIB, 40 * MIB);
        c2.update_wgpu_footprint_for_owner("session:export", 200 * MIB, 50 * MIB, 10 * MIB);
        c2.update_owner_component_bytes("pm-ai:warp", GpuComponentKind::PmAi, 128 * MIB);
        c2.update_owner_component_bytes("staging:pyramid", GpuComponentKind::StagingBuffer, 64 * MIB);
        c2.update_owner_component_bytes("cuda:ctx", GpuComponentKind::CudaContext, 450 * MIB);

        let snap = c1.snapshot();
        assert_eq!(snap.wgpu_working_set_bytes, 500 * MIB);
        assert_eq!(snap.wgpu_idle_pool_bytes, 150 * MIB);
        assert_eq!(snap.pipeline_build_bytes, 50 * MIB);
        assert_eq!(snap.cuda_context_bytes, 450 * MIB);
        assert_eq!(snap.active_workspace_bytes, 192 * MIB);

        let rep = c1.report();
        assert_eq!(rep.pm_ai_bytes, 128 * MIB);
        assert_eq!(rep.staging_bytes, 64 * MIB);
        assert_eq!(rep.owners.len(), 5);

        c2.release_owner("session:export");
        let after = c1.snapshot();
        assert_eq!(after.wgpu_working_set_bytes, 300 * MIB);
        assert_eq!(after.wgpu_idle_pool_bytes, 100 * MIB);
        assert_eq!(after.pipeline_build_bytes, 40 * MIB);

        // Clean up global shared coordinator state for subsequent tests.
        c1.release_owner("session:ui");
        c1.release_owner("pm-ai:warp");
        c1.release_owner("staging:pyramid");
        c1.release_owner("cuda:ctx");
    }

    #[test]
    fn nvml_probe_never_runs_while_ledger_mutex_is_held() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;

        struct MutexCheckingProbe {
            coord_weak: std::sync::RwLock<Option<std::sync::Weak<GlobalGpuBudgetCoordinator>>>,
        }
        impl PhysicalVramProbe for MutexCheckingProbe {
            fn probe(&self, _key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
                if let Some(weak) = self.coord_weak.read().unwrap().as_ref() {
                    if let Some(coord) = weak.upgrade() {
                        assert!(
                            coord.state.try_lock().is_ok(),
                            "PhysicalVramProbe invoked while GlobalGpuBudgetCoordinator::state lock was held!"
                        );
                    }
                }
                Some(PhysicalVramSample {
                    total_bytes: 16 * GIB,
                    free_bytes: 12 * GIB,
                    used_bytes: 4 * GIB,
                })
            }
        }

        let probe = Arc::new(MutexCheckingProbe {
            coord_weak: std::sync::RwLock::new(None),
        });
        let coord = Arc::new(GlobalGpuBudgetCoordinator::new(
            PhysicalDeviceKey::default(),
            probe.clone(),
            None,
        ));
        *probe.coord_weak.write().unwrap() = Some(Arc::downgrade(&coord));

        coord.update_wgpu_footprint(100 * MIB, 20 * MIB, 10 * MIB);
        coord.update_wgpu_footprint_for_owner("ui", 200 * MIB, 30 * MIB, 5 * MIB);
        coord.update_cuda_context_bytes(300 * MIB);
        coord.set_model_slot_state("s1", GpuModelSlotState::Ready, 128 * MIB);
        let _ = coord.snapshot();
        let _ = coord.report();
    }
}
