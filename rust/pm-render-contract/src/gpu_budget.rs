//! Backend-agnostic physical-device GPU memory & concurrency budget contract.
//! Shared across UI Bridge, persistent worker Bridge, pm-gpu-engine, pm-ai, and pm-sdk
//! without introducing reverse dependencies from lower crates onto pm-ai or pm-sdk.

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

/// Canonical identifier for one physical GPU shared across wgpu and CUDA/ORT.
#[derive(Clone, Debug, Default, Eq, Hash, PartialEq, Serialize, Deserialize)]
pub struct PhysicalDeviceKey {
    pub adapter_name: String,
    pub backend: String,
    pub pci_bus_id: Option<String>,
    pub uuid: Option<String>,
    pub device_index: Option<i32>,
}

impl PhysicalDeviceKey {
    pub fn from_renderer(identity: &crate::GpuIdentity) -> Self {
        Self {
            adapter_name: identity.name.clone(),
            backend: identity.backend.clone(),
            pci_bus_id: None,
            uuid: (!identity.uuid.is_empty()).then(|| identity.uuid.clone()),
            device_index: (identity.device_index >= 0).then_some(identity.device_index),
        }
    }

    pub fn physical_uuid(&self) -> Option<String> {
        let uuid = self.uuid.as_deref()?.trim();
        let raw = uuid.strip_prefix("GPU-").or_else(|| uuid.strip_prefix("gpu-")).unwrap_or(uuid);
        let hex = raw.replace('-', "");
        (hex.len() == 32 && hex.bytes().all(|c| c.is_ascii_hexdigit()) && hex.bytes().any(|c| c != b'0'))
            .then(|| hex.to_ascii_lowercase())
    }

    pub fn stable_lock_name(&self) -> String {
        if let Some(uuid) = self.physical_uuid() {
            return format!("gpu-{uuid}");
        }
        if let Some(pci) = &self.pci_bus_id {
            return format!(
                "pci-{}",
                pci.chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect::<String>()
            );
        }
        let raw = format!("{}-{}", self.backend, self.adapter_name);
        format!(
            "name-{}",
            raw.chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect::<String>()
        )
    }

    /// Normalized physical GPU identifier used to merge wgpu, ORT, and CUDA ledgers on one GPU.
    pub fn canonical_uuid_or_key(&self) -> String {
        if let Some(uuid) = self.physical_uuid() {
            return format!("uuid:{uuid}");
        }
        if let Some(pci) = &self.pci_bus_id {
            let clean: String = pci
                .trim()
                .chars()
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if !clean.is_empty() {
                return format!("pci:{clean}");
            }
        }
        if let Some(idx) = self.device_index {
            return format!("idx:{}:{idx}:{}", self.backend.trim().to_ascii_lowercase(), self.adapter_name.trim().to_ascii_lowercase());
        }
        format!(
            "name:{}:{}",
            self.backend.trim().to_ascii_lowercase(),
            self.adapter_name.trim().to_ascii_lowercase()
        )
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuConsumerKind {
    UiRender,
    WorkerExport,
    Analysis,
    RawAi,
    AiRemove,
    ModelLoad,
    Warmup,
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuPriority {
    /// P0: interactive frame / settled preview / urgent spot-check
    Foreground = 0,
    /// P2: active batch export job
    ExportActive = 1,
    /// P3..P6: background analysis, RAW pre-decode, SyncPrebake, whole-project prep
    BackgroundPrep = 2,
    /// P7: startup ORT / pipeline warm-up when no photo request needs it yet
    Speculative = 3,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuModelSlotState {
    Unloaded,
    Loading,
    Ready,
    Running,
    Evicting,
}

impl GpuModelSlotState {
    pub const fn counts_toward_budget(self) -> bool {
        matches!(
            self,
            Self::Loading | Self::Ready | Self::Running | Self::Evicting
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct GpuBudgetTierConfig {
    pub tier_name: &'static str,
    pub total_vram_bytes: u64,
    pub app_cap_bytes: u64,
    pub min_physical_free_bytes: u64,
    pub global_session_cap: usize,
    pub session_resident_cap_bytes: u64,
    pub startup_top_k: usize,
    pub conservative_mode: bool,
}

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

impl GpuBudgetTierConfig {
    pub const fn tier_8gb(total_vram_bytes: u64) -> Self {
        let app_cap = if total_vram_bytes >= 8 * GIB {
            6 * GIB
        } else if total_vram_bytes >= 5 * GIB {
            4 * GIB
        } else {
            3 * GIB
        };
        Self {
            tier_name: "8gb",
            total_vram_bytes,
            app_cap_bytes: app_cap,
            min_physical_free_bytes: 512 * MIB,
            global_session_cap: 8,
            session_resident_cap_bytes: app_cap / 2,
            startup_top_k: 1,
            conservative_mode: false,
        }
    }

    pub const fn tier_12gb(total_vram_bytes: u64) -> Self {
        Self {
            tier_name: "12gb",
            total_vram_bytes,
            app_cap_bytes: 8 * GIB,
            min_physical_free_bytes: 768 * MIB,
            global_session_cap: 10,
            session_resident_cap_bytes: 4 * GIB,
            startup_top_k: 1,
            conservative_mode: false,
        }
    }

    pub const fn tier_16gb(total_vram_bytes: u64) -> Self {
        Self {
            tier_name: "16gb",
            total_vram_bytes,
            app_cap_bytes: 11 * GIB,
            min_physical_free_bytes: 768 * MIB,
            global_session_cap: 12,
            session_resident_cap_bytes: 5 * GIB,
            startup_top_k: 2,
            conservative_mode: false,
        }
    }

    pub const fn tier_24gb(total_vram_bytes: u64) -> Self {
        Self {
            tier_name: "24gb",
            total_vram_bytes,
            app_cap_bytes: 16 * GIB,
            min_physical_free_bytes: 1024 * MIB,
            global_session_cap: 16,
            session_resident_cap_bytes: 8 * GIB,
            startup_top_k: 3,
            conservative_mode: false,
        }
    }

    /// Fallback when reliable physical free VRAM cannot be queried.
    pub const fn conservative_unknown() -> Self {
        Self {
            tier_name: "conservative_unknown",
            total_vram_bytes: 0,
            app_cap_bytes: 4 * GIB,
            min_physical_free_bytes: 2 * GIB,
            global_session_cap: 4,
            session_resident_cap_bytes: 2 * GIB,
            startup_top_k: 0,
            conservative_mode: true,
        }
    }

    /// Select exact tier by rounding down strictly below higher tier thresholds.
    pub fn for_total_vram_bytes(total_vram_bytes: Option<u64>) -> Self {
        match total_vram_bytes {
            Some(total) if total >= 23 * GIB => Self::tier_24gb(total),
            Some(total) if total >= 19 * GIB => Self {
                tier_name: "20gb",
                session_resident_cap_bytes: 10 * GIB,
                ..Self::tier_16gb(total)
            },
            Some(total) if total >= 15 * GIB => Self::tier_16gb(total),
            Some(total) if total >= 11 * GIB => Self::tier_12gb(total),
            Some(total) if total > 0 => Self::tier_8gb(total),
            _ => Self::conservative_unknown(),
        }
    }

    /// Resolve an explicit user `PM_GPU_TIER` override (`8gb`, `12gb`, `16gb`, `20gb`, `24gb`, `conservative`).
    pub fn from_tier_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "8gb" | "8g" => Some(Self::tier_8gb(8 * GIB)),
            "12gb" | "12g" => Some(Self::tier_12gb(12 * GIB)),
            "16gb" | "16g" => Some(Self::tier_16gb(16 * GIB)),
            "20gb" | "20g" => Some(Self::for_total_vram_bytes(Some(20 * GIB))),
            "24gb" | "24g" => Some(Self::tier_24gb(24 * GIB)),
            "conservative" | "conservative_unknown" => Some(Self::conservative_unknown()),
            _ => None,
        }
    }
}

/// Standard peak reservation formula: `verified_peak * 1.25 + 256 MiB`.
pub const fn peak_reservation_bytes(verified_peak_bytes: u64) -> u64 {
    let quarter = verified_peak_bytes.div_ceil(4);
    verified_peak_bytes
        .saturating_add(quarter)
        .saturating_add(256 * MIB)
}

#[derive(Clone, Debug)]
pub struct GpuReservationRequest {
    pub consumer: GpuConsumerKind,
    pub priority: GpuPriority,
    /// New residency only. A reuse request sets this to zero. Legacy non-session
    /// callers may specify transient buffer bytes here; never retained as ORT.
    pub resident_bytes: u64,
    /// Exclusive workspace peak, excluding residency and separately charged transfers.
    pub verified_peak_workspace_bytes: Option<u64>,
    pub fallback_workspace_bytes: u64,
    pub adds_model_session: bool,
    pub allow_cpu_fallback: bool,
    pub label: String,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct GpuBudgetSnapshot {
    pub tier_name: String,
    pub conservative_mode: bool,
    pub wgpu_working_set_bytes: u64,
    pub wgpu_idle_pool_bytes: u64,
    pub ort_session_bytes: u64,
    pub active_workspace_bytes: u64,
    /// Subset of active_workspace_bytes, not another charge.
    #[serde(default)]
    pub staging_bytes: u64,
    #[serde(default)]
    pub active_reservations: usize,
    #[serde(default)]
    pub pending_physical_bytes: u64,
    #[serde(default)]
    pub device_generation: u64,
    pub cuda_context_bytes: u64,
    pub pipeline_build_bytes: u64,
    pub reserved_sessions: usize,
    pub global_session_cap: usize,
    pub app_cap_bytes: u64,
    pub physical_free_bytes: Option<u64>,
    pub ledger_peak_bytes: u64,
    pub physical_used_peak_bytes: u64,
    pub pressure_active: bool,
    pub speculative_paused: bool,
}

impl GpuBudgetSnapshot {
    pub const fn total_ledger_bytes(&self) -> u64 {
        self.wgpu_working_set_bytes
            .saturating_add(self.wgpu_idle_pool_bytes)
            .saturating_add(self.ort_session_bytes)
            .saturating_add(self.active_workspace_bytes)
            .saturating_add(self.cuda_context_bytes)
            .saturating_add(self.pipeline_build_bytes)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GpuAdmissionDecision {
    Granted { reservation_id: u64 },
    DegradeToCpu { reason: String },
    Rejected { reason: String },
}

pub struct GpuReservationLease {
    id: u64,
    coordinator: Arc<dyn GpuBudgetCoordinator>,
    released: AtomicBool,
}

impl GpuReservationLease {
    pub fn new(id: u64, coordinator: Arc<dyn GpuBudgetCoordinator>) -> Self {
        Self {
            id,
            coordinator,
            released: AtomicBool::new(false),
        }
    }

    pub const fn id(&self) -> u64 {
        self.id
    }

    pub fn release_with_observed_peak(self, observed_peak_bytes: Option<u64>) {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.coordinator.release(self.id, observed_peak_bytes);
        }
    }
}

impl Drop for GpuReservationLease {
    fn drop(&mut self) {
        if !self.released.swap(true, Ordering::AcqRel) {
            self.coordinator.release(self.id, None);
        }
    }
}

/// Component categories accumulated independently per `(gpu_uuid, owner_id)`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuComponentKind {
    WgpuWorkingSet,
    WgpuIdlePool,
    WgpuPipelineBuild,
    OrtSession,
    OrtWorkspace,
    PmAi,
    StagingBuffer,
    CudaContext,
}

/// Per-owner GPU memory ledger entry so distinct sessions, renderers, ORT pools, and CUDA
/// contexts accumulate instead of overwriting global singleton counters.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct GpuOwnerFootprint {
    pub owner_id: String,
    pub wgpu_working_set_bytes: u64,
    pub wgpu_idle_pool_bytes: u64,
    pub pipeline_build_bytes: u64,
    pub ort_session_bytes: u64,
    pub active_workspace_bytes: u64,
    pub pm_ai_bytes: u64,
    pub staging_bytes: u64,
    pub cuda_context_bytes: u64,
}

impl GpuOwnerFootprint {
    pub const fn total_bytes(&self) -> u64 {
        self.wgpu_working_set_bytes
            .saturating_add(self.wgpu_idle_pool_bytes)
            .saturating_add(self.pipeline_build_bytes)
            .saturating_add(self.ort_session_bytes)
            .saturating_add(self.active_workspace_bytes)
            .saturating_add(self.pm_ai_bytes)
            .saturating_add(self.staging_bytes)
            .saturating_add(self.cuda_context_bytes)
    }
}

/// Physical-UUID-keyed GPU budget report combining totals and per-owner breakdowns.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct GpuBudgetLedgerReport {
    pub canonical_gpu_id: String,
    pub device_key: PhysicalDeviceKey,
    pub snapshot: GpuBudgetSnapshot,
    pub owners: Vec<GpuOwnerFootprint>,
    pub pm_ai_bytes: u64,
    pub staging_bytes: u64,
}

// The SDK installs its device lookup before creating renderers. Resolve lazily:
// the actual adapter is only registered when the SDK accepts the renderer.
pub type GpuBudgetLookup = fn(&str) -> Option<Arc<dyn GpuBudgetCoordinator>>;
static GPU_BUDGET_LOOKUP: OnceLock<GpuBudgetLookup> = OnceLock::new();

pub fn install_gpu_budget_lookup(lookup: GpuBudgetLookup) {
    let _ = GPU_BUDGET_LOOKUP.set(lookup);
}

pub fn lookup_gpu_budget(canonical_key: &str) -> Option<Arc<dyn GpuBudgetCoordinator>> {
    GPU_BUDGET_LOOKUP.get()?(canonical_key)
}

pub trait GpuBudgetCoordinator: Send + Sync {
    fn device_key(&self) -> &PhysicalDeviceKey;
    fn snapshot(&self) -> GpuBudgetSnapshot;
    fn try_acquire(&self, request: &GpuReservationRequest) -> GpuAdmissionDecision;
    fn release(&self, reservation_id: u64, observed_peak_bytes: Option<u64>);
    fn update_wgpu_footprint(&self, working_set_bytes: u64, idle_pool_bytes: u64, pipeline_build_bytes: u64);
    fn update_cuda_context_bytes(&self, cuda_context_bytes: u64);
    fn foreground_active(&self) -> bool;
    fn set_foreground_active(&self, active: bool);
    fn pressure_trim_requested(&self) -> bool;

    fn device_generation(&self) -> u64 { 1 }
    fn device_lost(&self) {}

    /// Replace one pool's disjoint totals. Admit growth before allocation;
    /// moving existing bytes between classes and releasing must always succeed.
    fn try_update_wgpu_pool(&self, owner: &GpuOwnerFootprint) -> Result<(), String> {
        self.update_wgpu_footprint_for_owner(
            &owner.owner_id, owner.wgpu_working_set_bytes, owner.wgpu_idle_pool_bytes,
            owner.pipeline_build_bytes,
        );
        self.update_owner_component_bytes(&owner.owner_id, GpuComponentKind::StagingBuffer, owner.staging_bytes);
        Ok(())
    }

    /// Publish the outstanding subset of the footprint atomically with its totals.
    /// None lets legacy callers account for growth and rollback by net byte delta.
    fn try_update_wgpu_pool_with_pending(
        &self, owner: &GpuOwnerFootprint, _pending_bytes: Option<u64>,
    ) -> Result<(), String> {
        self.try_update_wgpu_pool(owner)
    }

    fn confirm_wgpu_pool(&self, _owner_id: &str) {}

    /// Accumulate WGPU bytes under `(gpu_uuid, owner_id)` so concurrent sessions/engines never
    /// overwrite each other. Default delegates to `update_wgpu_footprint`.
    fn update_wgpu_footprint_for_owner(
        &self,
        _owner_id: &str,
        working_set_bytes: u64,
        idle_pool_bytes: u64,
        pipeline_build_bytes: u64,
    ) {
        self.update_wgpu_footprint(working_set_bytes, idle_pool_bytes, pipeline_build_bytes);
    }

    /// Accumulate non-WGPU component bytes (`pm-ai`, staging, ORT, CUDA context) per owner.
    fn update_owner_component_bytes(
        &self,
        _owner_id: &str,
        _component: GpuComponentKind,
        _bytes: u64,
    ) {
    }

    /// Remove all owner-attributed counters when a session or runtime drops.
    fn release_owner(&self, _owner_id: &str) {}

    /// Structured per-GPU-UUID report including owner footprints.
    fn report(&self) -> GpuBudgetLedgerReport {
        GpuBudgetLedgerReport {
            canonical_gpu_id: self.device_key().canonical_uuid_or_key(),
            device_key: self.device_key().clone(),
            snapshot: self.snapshot(),
            owners: Vec::new(),
            pm_ai_bytes: 0,
            staging_bytes: 0,
        }
    }
}

/// Abstract process-wide temporary spool reservation hook (implemented by `pm_cache::SpoolBudget`)
/// so lower layers (`pm-gpu-engine`, `pm-sdk::raw_owned`) charge the global `24 GiB` spool cap
/// without reverse crate dependencies onto `pm-cache`.
pub trait ExternalDiskBudget: Send + Sync + std::fmt::Debug {
    fn try_reserve_spool(
        &self,
        bytes: u64,
        label: &str,
    ) -> std::result::Result<Box<dyn Send + Sync>, String>;
}
