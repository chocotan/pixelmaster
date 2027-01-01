//! Shared ONNX Runtime session construction: CUDA execution provider when
//! available, transparent CPU fallback otherwise. Uses load-dynamic ort, so
//! the dylib path is resolved once before the first session is created.
use anyhow::{Context, Result};
use ort::session::Session;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[path = "session/native.rs"]
pub(crate) mod native;
#[path = "session/slots.rs"]
pub(crate) mod slots;
#[path = "session/standalone.rs"]
pub mod standalone;

static CUDA_DEVICE: Mutex<Option<(String, Option<i32>)>> = Mutex::new(None);

/// Match the selected renderer to CUDA's visible physical UUIDs, including CVD reordering.
pub fn configure_render_device(identity: &pm_render_contract::GpuIdentity) -> Result<()> {
    select_render_device(identity, true).map(|_| ())
}

/// Validate the process choice without reserving it for a cache reader.
pub fn probe_render_device(identity: &pm_render_contract::GpuIdentity) -> Result<Option<i32>> {
    select_render_device(identity, false)
}

fn select_render_device(identity: &pm_render_contract::GpuIdentity, commit: bool) -> Result<Option<i32>> {
    let mut selection = CUDA_DEVICE.lock().map_err(|_| anyhow::anyhow!("CUDA device selection lock poisoned"))?;
    #[cfg(target_os = "linux")]
    let key = format!("{}:{}:{}", identity.backend, identity.uuid, identity.name);
    #[cfg(not(target_os = "linux"))]
    let key = pm_render_contract::gpu_budget::PhysicalDeviceKey::from_renderer(identity).canonical_uuid_or_key();
    if let Some((selected, device)) = selection.as_ref() {
        anyhow::ensure!(selected == &key, "ORT render adapter is already pinned to another device; use a separate process");
        if let Some(explicit) = explicit_cuda_device()? {
            anyhow::ensure!(*device == Some(explicit), "PM_CUDA_DEVICE_ID differs from pinned render device");
        }
        return Ok(*device);
    }
    let device = render_cuda_device(identity)?;
    if commit {
        eprintln!("[pm-ai] render adapter={} UUID={}; CUDA visible ordinal={device:?}", identity.name, identity.uuid);
        *selection = Some((key, device));
    }
    Ok(device)
}

fn explicit_cuda_device() -> Result<Option<i32>> {
    let Some(raw) = std::env::var_os("PM_CUDA_DEVICE_ID") else { return Ok(None) };
    let id = raw.to_str().context("invalid PM_CUDA_DEVICE_ID")?
        .trim().parse::<i32>().context("invalid PM_CUDA_DEVICE_ID")?;
    anyhow::ensure!(id >= 0, "invalid PM_CUDA_DEVICE_ID: must be non-negative");
    Ok(Some(id))
}

/// Identity/readiness probe only; initializes the driver but creates no CUDA context or model.
pub fn render_cuda_device(identity: &pm_render_contract::GpuIdentity) -> Result<Option<i32>> {
    let explicit = explicit_cuda_device()?;
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    if visible.as_deref().is_some_and(|value| value.trim().is_empty() || value.trim() == "-1")
        || !(identity.device_vendor.eq_ignore_ascii_case("0x10de") || identity.name.to_ascii_lowercase().contains("nvidia")) {
        anyhow::ensure!(explicit.is_none(), "PM_CUDA_DEVICE_ID cannot select a hidden or non-NVIDIA render device");
        return Ok(None);
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "wgpu-backend"))]
    let mapping = cached_cuda_visible_uuids().and_then(|visible| {
        pm_gpu_engine::device_identity::cuda_ordinal_for_uuid(&identity.uuid, &visible, explicit)
    });
    #[cfg(not(all(any(target_os = "linux", target_os = "windows"), feature = "wgpu-backend")))]
    let mapping: Result<i32> = Err(anyhow::anyhow!("verified renderer/CUDA physical UUID mapping is unavailable on this backend"));
    match mapping {
        Ok(device) => Ok(Some(device)),
        Err(error) if explicit.is_some() => Err(error.context("cannot verify PM_CUDA_DEVICE_ID")),
        #[cfg(not(target_os = "linux"))]
        Err(error) => {
            eprintln!("[pm-ai] skipping unverified CUDA device, trying platform provider or CPU: {error:#}");
            Ok(None)
        }
        #[cfg(target_os = "linux")]
        Err(error) => Err(error),
    }
}

pub(crate) fn render_device_cache_key()->String {
    format!("{:?}",CUDA_DEVICE.lock().unwrap_or_else(|p|p.into_inner()).as_ref())
}
pub(crate) fn cuda_device_id() -> Option<i32> {
    if let Some((_, id)) = CUDA_DEVICE.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
        return *id;
    }
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    if visible
        .as_deref()
        .is_some_and(|v| v.trim().is_empty() || v.trim() == "-1")
    {
        return None;
    }
    if let Some(id) = explicit_cuda_device().ok()? {
        return Some(id);
    }
    // Non-Linux Auto must not treat an unbound renderer index as a visible CUDA ordinal.
    #[cfg(not(target_os = "linux"))]
    return None;
    #[cfg(target_os = "linux")]
    if visible.is_none() {
        if let Some(idx) = std::env::var("PM_GPU_INDEX")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
        {
            return Some(idx);
        }
    }
    #[cfg(target_os = "linux")]
    Some(0)
}

/// Active visible CUDA ordinal, never inferred from a Windows adapter index.
pub fn active_cuda_device_id() -> Option<i32> {
    cuda_device_id()
}

/// One visible CUDA device candidate in strict degradation order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaDeviceCandidate {
    pub ordinal: i32,
    pub uuid: Option<String>,
}

#[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "wgpu-backend"))]
fn cached_cuda_visible_uuids() -> Result<Vec<String>> {
    static CACHE: Mutex<Option<(Option<String>, Vec<String>)>> = Mutex::new(None);
    let cvd = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    let mut guard = CACHE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some((cached_cvd, uuids)) = guard.as_ref() {
        if cached_cvd == &cvd {
            return Ok(uuids.clone());
        }
    }
    let uuids = pm_gpu_engine::device_identity::cuda_visible_uuids()?;
    *guard = Some((cvd, uuids.clone()));
    Ok(uuids)
}

/// Return CUDA devices in strict degradation order (NOT sorted by free VRAM):
/// 1. Primary/preferred CUDA device first (unbound index fallback is Linux-only).
/// 2. Remaining visible CUDA devices only with explicit multi-GPU fallback.
/// Returns empty when `PM_AI_CPU` is enabled, `CUDA_VISIBLE_DEVICES` disables CUDA, or a
/// non-NVIDIA render adapter was configured.
pub fn ordered_cuda_devices() -> Vec<CudaDeviceCandidate> {
    if pm_ai_cpu_enabled() {
        return Vec::new();
    }
    let Some(primary) = cuda_device_id() else {
        return Vec::new();
    };
    if primary < 0 {
        return Vec::new();
    }
    #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "wgpu-backend"))]
    {
        if let Ok(visible) = cached_cuda_visible_uuids() {
            if !visible.is_empty() {
                let mut ordered = Vec::with_capacity(visible.len());
                if let Ok(idx) = usize::try_from(primary) {
                    if let Some(uuid) = visible.get(idx) {
                        ordered.push(CudaDeviceCandidate {
                            ordinal: primary,
                            uuid: Some(uuid.clone()),
                        });
                    }
                }
                if ordered.is_empty() || std::env::var("PM_ALLOW_MULTI_GPU").as_deref() != Ok("1") {
                    return ordered;
                }
                for (idx, uuid) in visible.into_iter().enumerate() {
                    let ord = idx as i32;
                    if ordered.iter().all(|c| c.ordinal != ord) {
                        ordered.push(CudaDeviceCandidate {
                            ordinal: ord,
                            uuid: Some(uuid),
                        });
                    }
                }
                if !ordered.is_empty() {
                    return ordered;
                }
            }
        }
    }
    #[cfg(target_os = "windows")]
    return Vec::new();
    #[cfg(not(target_os = "windows"))]
    vec![CudaDeviceCandidate {
        ordinal: primary,
        uuid: None,
    }]
}

struct OrtState {
    selected: Option<PathBuf>,
    loaded: Option<std::result::Result<(), String>>,
}
static ORT_STATE: Mutex<OrtState> = Mutex::new(OrtState {
    selected: None,
    loaded: None,
});
/// Configure the process-wide ORT library without mutating environment variables.
/// ORT itself permits one library per process. Identical choices can be reused;
/// changing it after initialization is rejected explicitly.
pub fn configure_ort_library(path: &Path) -> Result<()> {
    let path =
        std::fs::canonicalize(path).with_context(|| format!("ORT library {}", path.display()))?;
    let mut state = ORT_STATE
        .lock()
        .map_err(|_| anyhow::anyhow!("ORT initialization lock poisoned"))?;
    if state.loaded.is_some() && state.selected.as_ref() != Some(&path) {
        anyhow::bail!(
            "ONNX Runtime is already initialized with another library; use a separate process"
        );
    }
    if let Some(selected) = &state.selected {
        if selected != &path {
            anyhow::bail!("conflicting ONNX Runtime library configuration");
        }
    }
    state.selected = Some(path);
    Ok(())
}

fn resolve_ort_dylib() -> PathBuf {
    #[cfg(target_os = "windows")]
    const LIBRARY: &str = "onnxruntime.dll";
    #[cfg(target_os = "macos")]
    const LIBRARY: &str = "libonnxruntime.dylib";
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    const LIBRARY: &str = "libonnxruntime.so";

    let path = std::env::var_os("ORT_DYLIB_PATH")
        .filter(|path| !path.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            let parent = exe.parent()?;
            let dirs = [
                parent.join("models/onnxruntime-gpu/lib"),
                parent.join("onnxruntime-gpu/lib"),
                parent.to_path_buf(),
            ];
            #[cfg(target_os = "linux")]
            let names = [LIBRARY, "libonnxruntime.so.1.32.0", "libonnxruntime.so.1.29.0"];
            #[cfg(not(target_os = "linux"))]
            let names = [LIBRARY];
            dirs.into_iter().find_map(|directory| {
                names
                    .into_iter()
                    .map(|name| directory.join(name))
                    .find(|path| path.is_file())
            })
        })
        .unwrap_or_else(|| LIBRARY.into());
    std::fs::canonicalize(&path).unwrap_or(path)
}

/// Load ORT explicitly so missing/incompatible dylibs return errors before ort::api panics.
pub(crate) fn ensure_ort_dylib() -> Result<()> {
    let mut state = ORT_STATE
        .lock()
        .map_err(|_| anyhow::anyhow!("ORT initialization lock poisoned"))?;
    if state.loaded.is_none() {
        let path = state.selected.clone().unwrap_or_else(resolve_ort_dylib);
        state.selected = Some(path.clone());
        // ort rc.13 marks its loader initialized even on Err; never retry it.
        state.loaded = Some(
            ort::init_from(&path)
                .map(|_| ())
                .map_err(|error| format!("load ONNX Runtime dylib {}: {error:#}", path.display())),
        );
    }
    state
        .loaded
        .as_ref()
        .expect("initialized above")
        .as_ref()
        .map(|_| ())
        .map_err(|error| anyhow::anyhow!("{error}"))
}

/// Resolve the loaded runtime body for callers pinning an active neural job, without inference.
/// A bare loader name is not a file identity; Linux verifies the actual mapped inode.
pub fn ensure_ort_library_file() -> Result<PathBuf> {
    ensure_ort_dylib()?;
    let selected = ORT_STATE.lock().map_err(|_| anyhow::anyhow!("ORT initialization lock poisoned"))?
        .selected.clone().context("loaded ORT has no selected library")?;
    #[cfg(target_os = "linux")] {
        use std::os::unix::fs::MetadataExt;
        let selected = selected.canonicalize().ok();
        let mut files = Vec::new();
        for line in std::fs::read_to_string("/proc/self/maps")?.lines() {
            let Some(start) = line.find('/') else { continue; };
            let path = Path::new(&line[start..]);
            if selected.as_deref() != Some(path) && !path.file_name().is_some_and(|name| name.to_string_lossy().starts_with("libonnxruntime.so")) { continue; }
            let inode = line[..start].split_whitespace().nth(4).context("ORT mapped inode missing")?.parse::<u64>()?;
            let file = path.canonicalize().context("loaded ORT backing path changed")?;
            anyhow::ensure!(std::fs::metadata(&file)?.ino() == inode, "loaded ORT backing inode changed");
            files.push(file);
        }
        files.sort(); files.dedup();
        anyhow::ensure!(files.len() == 1, "cannot identify the one actual loaded ORT body");
        Ok(files.remove(0))
    }
    #[cfg(not(target_os = "linux"))] { selected.canonicalize().context("loaded ORT body is not an explicit file") }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceleratedProvider {
    Cuda,
    CoreMl,
    DirectMl,
}

impl AcceleratedProvider {
    pub fn label(self) -> &'static str {
        match self {
            Self::Cuda => "CUDA",
            Self::CoreMl => "CoreML",
            Self::DirectMl => "DirectML",
        }
    }
}

/// True only when `PM_AI_CPU` explicitly requests CPU execution (`"0"`, `"false"`, `"off"`, `"no"`,
/// and empty values do NOT disable CUDA, preventing the desktop `PM_AI_CPU=0` silent-CPU hazard).
pub fn pm_ai_cpu_enabled() -> bool {
    match std::env::var("PM_AI_CPU") {
        Ok(val) => {
            let trimmed = val.trim();
            !trimmed.is_empty()
                && !trimmed.eq_ignore_ascii_case("0")
                && !trimmed.eq_ignore_ascii_case("false")
                && !trimmed.eq_ignore_ascii_case("off")
                && !trimmed.eq_ignore_ascii_case("no")
        }
        Err(_) => false,
    }
}

static LOW_VRAM_STANDALONE_CPU_LEASES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Scoped RAII guard routing unbudgeted standalone ONNX runners (e.g. `jw_v6`, `qyg_v21`,
/// `sxb_v2`, `wrinkles_323`, `cw_v6`, `skin_db`, `clothes_wrinkle`) to deterministic CPU ORT
/// while a constrained-VRAM export is active, preventing CUDA BFCArena OOMs and preserving
/// remaining GPU VRAM exclusively for WGPU rendering.
pub struct LowVramStandaloneCpuGuard {
    _private: (),
}

impl Drop for LowVramStandaloneCpuGuard {
    fn drop(&mut self) {
        let _ = LOW_VRAM_STANDALONE_CPU_LEASES.try_update(
            std::sync::atomic::Ordering::AcqRel,
            std::sync::atomic::Ordering::Acquire,
            |n| Some(n.saturating_sub(1)),
        );
    }
}

pub fn enter_low_vram_standalone_cpu_guard() -> LowVramStandaloneCpuGuard {
    LOW_VRAM_STANDALONE_CPU_LEASES.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    LowVramStandaloneCpuGuard { _private: () }
}

pub fn low_vram_standalone_cpu_active() -> bool {
    LOW_VRAM_STANDALONE_CPU_LEASES.load(std::sync::atomic::Ordering::Acquire) > 0
}

pub(crate) fn standalone_cpu_forced() -> bool {
    pm_ai_cpu_enabled() || low_vram_standalone_cpu_active()
}

/// Canonical, single-source CUDA EP execution policy shared by key construction,
/// ORT session creation, and `[pm-portrait]` diagnostic logs.
#[derive(Debug, Clone)]
pub struct CudaExecutionPolicy {
    pub conv_algo_search: ort::ep::cuda::ConvAlgorithmSearch,
    pub conv_max_workspace: bool,
    pub strict_fp32: bool,
}

impl CudaExecutionPolicy {
    pub fn conv_algo_label(&self) -> &'static str {
        match self.conv_algo_search {
            ort::ep::cuda::ConvAlgorithmSearch::Default => "Default",
            ort::ep::cuda::ConvAlgorithmSearch::Heuristic => "Heuristic",
            ort::ep::cuda::ConvAlgorithmSearch::Exhaustive => "Exhaustive",
        }
    }

    pub fn tf32_label(&self) -> &'static str {
        if self.strict_fp32 {
            "disabled"
        } else {
            "ort_default"
        }
    }

    pub fn precision_label(&self, ep: &str) -> &'static str {
        if self.strict_fp32 {
            "fp32_strict"
        } else if ep.eq_ignore_ascii_case("cuda") {
            "fp32_tf32_default"
        } else {
            "fp32"
        }
    }
}

/// Fingerprint of the actual ORT runtime dynamic library selected for this process
/// so `ModelKey.session_options_hash` differentiates library swaps.
pub fn ort_runtime_fingerprint() -> String {
    let path = ORT_STATE
        .lock()
        .ok()
        .and_then(|s| s.selected.clone())
        .unwrap_or_else(resolve_ort_dylib);
    fingerprint_library(std::fs::canonicalize(&path).unwrap_or(path))
}

/// Resolve a requested library without changing the first real ORT user's selection.
pub fn probe_ort_fingerprint(requested: Option<&Path>) -> Result<String> {
    let Some(path) = requested else { return Ok(ort_runtime_fingerprint()); };
    let path = std::fs::canonicalize(path).with_context(|| format!("ORT library {}", path.display()))?;
    let state = ORT_STATE.lock().map_err(|_| anyhow::anyhow!("ORT initialization lock poisoned"))?;
    anyhow::ensure!(state.selected.as_ref().is_none_or(|p| p == &path), "conflicting ONNX Runtime library configuration");
    drop(state);
    Ok(fingerprint_library(path))
}

fn fingerprint_library(canonical: PathBuf) -> String {
    match std::fs::metadata(&canonical) {
        Ok(meta) => {
            let mtime = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map_or(0, |d| d.as_nanos());
            format!("{}:{}:{}", canonical.display(), meta.len(), mtime)
        }
        Err(_) => canonical.display().to_string(),
    }
}

/// Parse explicit operator `PM_CUDA_CONV_ALGO` override.
/// Explicit `DEFAULT` returns `Some(Default)` so rollback overrides model defaults instead of
/// falling through as unset.
pub(crate) fn configured_conv_algo_override() -> Option<ort::ep::cuda::ConvAlgorithmSearch> {
    let raw = std::env::var("PM_CUDA_CONV_ALGO").ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => None,
        "default" => Some(ort::ep::cuda::ConvAlgorithmSearch::Default),
        "heuristic" => Some(ort::ep::cuda::ConvAlgorithmSearch::Heuristic),
        "exhaustive" => Some(ort::ep::cuda::ConvAlgorithmSearch::Exhaustive),
        _ => Some(ort::ep::cuda::ConvAlgorithmSearch::Default),
    }
}

pub(crate) fn configured_conv_algo_search() -> ort::ep::cuda::ConvAlgorithmSearch {
    if let Some(explicit) = configured_conv_algo_override() {
        return explicit;
    }
    #[cfg(target_os = "linux")]
    {
        ort::ep::cuda::ConvAlgorithmSearch::Heuristic
    }
    #[cfg(not(target_os = "linux"))]
    {
        ort::ep::cuda::ConvAlgorithmSearch::Default
    }
}

pub fn cuda_memory_limit_bytes() -> Option<usize> {
    std::env::var("PM_GPU_MEM_LIMIT_MB").ok()?
        .trim().parse::<usize>().ok()?.checked_mul(1 << 20).filter(|&n| n > 0)
}

fn default_cuda_arena_limit(_device_id: i32) -> usize {
    use pm_render_contract::gpu_budget::GpuBudgetTierConfig;
    let tier = std::env::var("PM_GPU_TIER").ok()
        .and_then(|s| GpuBudgetTierConfig::from_tier_name(&s));
    #[cfg(all(any(target_os = "linux", target_os = "windows"), feature = "wgpu-backend"))]
    let tier = tier.or_else(|| {
        use pm_render_contract::gpu_budget::{lookup_gpu_budget, PhysicalDeviceKey};
        let devices = cached_cuda_visible_uuids().ok()?;
        let uuid = devices.get(_device_id as usize)?.clone();
        let key = PhysicalDeviceKey { uuid: Some(uuid), ..Default::default() };
        let gpu = lookup_gpu_budget(&key.canonical_uuid_or_key())?;
        GpuBudgetTierConfig::from_tier_name(&gpu.snapshot().tier_name)
    });
    let cap = tier.unwrap_or_else(GpuBudgetTierConfig::conservative_unknown).session_resident_cap_bytes as usize;
    cuda_memory_limit_bytes().map_or(cap, |limit| limit.min(cap))
}

pub(crate) fn ensure_shared_cuda_env_allocator(device_id: i32) -> bool {
    use ort::{
        memory::{AllocationDevice, AllocatorType, MemoryInfo, MemoryType},
        AsPointer,
    };
    if std::env::var_os("PM_DISABLE_SHARED_CUDA_ALLOC").is_some() {
        return false;
    }
    static REGISTERED: std::sync::OnceLock<std::sync::Mutex<Vec<i32>>> = std::sync::OnceLock::new();
    let lock = REGISTERED.get_or_init(|| std::sync::Mutex::new(Vec::new()));
    let mut registered = lock.lock().unwrap_or_else(|p| p.into_inner());
    if registered.contains(&device_id) {
        return true;
    }
    let env = match ort::environment::Environment::current() {
        Ok(env) => env,
        Err(err) => {
            eprintln!("[pm-ai] CUDA env allocator skipped (no ORT Environment): {err:?}");
            return false;
        }
    };
    let mem_info = match MemoryInfo::new(
        AllocationDevice::CUDA,
        device_id,
        AllocatorType::Arena,
        MemoryType::Default,
    ) {
        Ok(info) => info,
        Err(err) => {
            eprintln!("[pm-ai] CUDA MemoryInfo creation failed: {err:?}");
            return false;
        }
    };
    let api = ort::api();
    let mut arena_cfg: *mut ort::sys::OrtArenaCfg = std::ptr::null_mut();
    let limit = default_cuda_arena_limit(device_id);
    let initial = limit.min(32 << 20) as i32;
    let cfg_res = unsafe {
        ort::Error::result_from_status((api.CreateArenaCfg)(limit, 1, initial, -1, &mut arena_cfg))
    };
    if let Err(err) = cfg_res {
        eprintln!("[pm-ai] CreateArenaCfg failed: {err}");
        return false;
    }
    if arena_cfg.is_null() {
        return false;
    }
    let ep_name = c"CUDAExecutionProvider";
    let ordinal = std::ffi::CString::new(device_id.to_string()).expect("decimal device ordinal");
    let reg_res = unsafe {
        ort::Error::result_from_status((api.CreateAndRegisterAllocatorV2)(
            env.ptr().cast_mut(), ep_name.as_ptr(), mem_info.ptr(), arena_cfg,
            &c"device_id".as_ptr(), &ordinal.as_ptr(), 1,
        ))
    };
    unsafe { (api.ReleaseArenaCfg)(arena_cfg) };
    match reg_res {
        Ok(()) => {
            registered.push(device_id);
            true
        }
        Err(err) => {
            eprintln!("[pm-ai] CUDA allocator registration failed for gpu:{device_id}: {err}");
            false
        }
    }
}

type ShrinkSessions = std::collections::HashMap<usize, (std::sync::Weak<ort::session::SharedSessionInner>, i32)>;
static CUDA_SHRINK_SESSIONS: std::sync::OnceLock<Mutex<ShrinkSessions>> = std::sync::OnceLock::new();

pub(crate) fn record_session_cuda_shrink_device(session: &Session, cuda_device: Option<i32>) {
    use ort::AsPointer;
    let map = CUDA_SHRINK_SESSIONS.get_or_init(|| std::sync::Mutex::new(Default::default()));
    let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
    let key = session.ptr() as usize;
    guard.retain(|_, (owner, _)| owner.strong_count() != 0);
    match cuda_device {
        Some(dev) => {
            guard.insert(key, (std::sync::Arc::downgrade(&session.inner()), dev));
        }
        None => {
            guard.remove(&key);
        }
    }
}

fn cuda_shrink_enabled() -> bool {
    std::env::var("PM_DISABLE_CUDA_SHRINK").as_deref() != Ok("1")
}

pub(crate) fn session_cuda_shrink_device(session: &Session) -> Option<i32> {
    use ort::AsPointer;
    if !cuda_shrink_enabled() {
        return None;
    }
    let map = CUDA_SHRINK_SESSIONS.get_or_init(|| std::sync::Mutex::new(Default::default()));
    let guard = map.lock().unwrap_or_else(|p| p.into_inner());
    let (owner, dev) = guard.get(&(session.ptr() as usize))?;
    (owner.strong_count() != 0).then_some(*dev)
}

pub(crate) fn apply_shared_session_options_for_device(
    builder: ort::session::builder::SessionBuilder,
    cuda_device_id: Option<i32>,
) -> Result<ort::session::builder::SessionBuilder> {
    if let Some(dev) = cuda_device_id {
        if ensure_shared_cuda_env_allocator(dev) {
            return builder
                .with_env_allocators()
                .map_err(|e| anyhow::anyhow!("ORT env allocators: {e:?}"));
        }
    }
    Ok(builder)
}

pub(crate) fn cuda_shrink_run_options_for_device(
    cuda_device: Option<i32>,
) -> Result<Option<ort::session::RunOptions>> {
    if !cuda_shrink_enabled() {
        return Ok(None);
    }
    let Some(dev) = cuda_device else {
        return Ok(None);
    };
    let mut ro =
        ort::session::RunOptions::new().map_err(|e| anyhow::anyhow!("ORT RunOptions: {e:?}"))?;
    ro.set("memory.enable_memory_arena_shrinkage", &format!("gpu:{dev}"))
        .map_err(|e| anyhow::anyhow!("ORT shrink config: {e:?}"))?;
    Ok(Some(ro))
}

pub(crate) fn cuda_shrink_run_options_for_session(
    session: &Session,
) -> Result<Option<ort::session::RunOptions>> {
    cuda_shrink_run_options_for_device(session_cuda_shrink_device(session))
}

/// RAII guard enabling x86_64 MXCSR FTZ (Flush-To-Zero) + DAZ (Denormals-Are-Zero)
/// during ONNX Runtime inference to avoid slow denormal trapping on CPU paths.
pub struct ScopedDenormalAsZero {
    #[cfg(target_arch = "x86_64")]
    saved_mxcsr: u32,
}

impl ScopedDenormalAsZero {
    #[inline]
    #[allow(deprecated)]
    pub fn enter() -> Self {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            let saved = std::arch::x86_64::_mm_getcsr();
            std::arch::x86_64::_mm_setcsr(saved | 0x8040);
            Self { saved_mxcsr: saved }
        }
        #[cfg(not(target_arch = "x86_64"))]
        Self {}
    }
}

impl Drop for ScopedDenormalAsZero {
    #[inline]
    #[allow(deprecated)]
    fn drop(&mut self) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            std::arch::x86_64::_mm_setcsr(self.saved_mxcsr);
        }
    }
}

pub(crate) trait SessionRunExt {
    fn run_shrunk<'i, 'v: 'i, T, const N: usize>(
        &mut self,
        inputs: impl Into<ort::session::SessionInputs<'i, 'v, N>>,
        map_err: impl FnOnce(ort::Error) -> anyhow::Error,
        extract: impl FnOnce(&ort::session::SessionOutputs<'_>) -> Result<T>,
    ) -> Result<T>;
}

impl SessionRunExt for ort::session::Session {
    fn run_shrunk<'i, 'v: 'i, T, const N: usize>(
        &mut self,
        inputs: impl Into<ort::session::SessionInputs<'i, 'v, N>>,
        map_err: impl FnOnce(ort::Error) -> anyhow::Error,
        extract: impl FnOnce(&ort::session::SessionOutputs<'_>) -> Result<T>,
    ) -> Result<T> {
        let _daz = ScopedDenormalAsZero::enter();
        let ro = cuda_shrink_run_options_for_session(self)?;
        let trace = crate::portrait_trace::SessionTrace::current(self);
        let started = trace.as_ref().map(|_| std::time::Instant::now());
        let outputs = match ro.as_ref() {
            Some(ro) => self.run_with_options(inputs, ro),
            None => self.run(inputs),
        };
        let run_ms = crate::portrait_trace::ms(started);
        let ok = outputs.is_ok();
        let result = outputs.map_err(map_err).and_then(|outputs| extract(&outputs));
        if let Some(trace) = trace {
            trace.finish_run(self, run_ms, ok);
        }
        result
    }
}

#[cfg(test)]
pub(crate) fn accelerated_providers(
    strict_fp32: bool,
) -> Vec<(
    AcceleratedProvider,
    ort::execution_providers::ExecutionProviderDispatch,
)> {
    accelerated_providers_for_policy(CudaExecutionPolicy {
        conv_algo_search: configured_conv_algo_search(),
        conv_max_workspace: false,
        strict_fp32,
    })
}

/// Platform-ordered list of GPU execution providers to attempt before CPU fallback.
/// - macOS: CoreML
/// - Windows: CUDA (NVIDIA) -> DirectML (AMD/Intel/NVIDIA universal)
/// - Linux: selected CUDA adapter, with optional explicit multi-GPU fallback
pub(crate) fn accelerated_providers_for_policy(
    policy: CudaExecutionPolicy,
) -> Vec<(AcceleratedProvider, ort::execution_providers::ExecutionProviderDispatch)> {
    accelerated_providers_with_limit(policy, None)
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn cuda_provider_for_device(
    policy: &CudaExecutionPolicy,
    device_id: i32,
    cuda_arena_bytes: Option<usize>,
) -> ort::execution_providers::ExecutionProviderDispatch {
    use ort::ep::ArbitrarilyConfigurableExecutionProvider;
    let mut cuda = ort::ep::CUDA::default()
        .with_device_id(device_id)
        .with_arbitrary_config("do_copy_in_default_stream", "1")
        .with_memory_limit(cuda_arena_bytes.unwrap_or_else(|| default_cuda_arena_limit(device_id)))
        .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
        .with_conv_max_workspace(policy.conv_max_workspace)
        .with_conv_algorithm_search(policy.conv_algo_search.clone());
    if policy.strict_fp32 {
        cuda = cuda.with_tf32(false);
    }
    cuda.build().error_on_failure()
}

/// Build ordered accelerated provider candidates with explicit CUDA device ordinals.
/// When `cuda_device_override` is `Some(dev)`, returns ONLY CUDA pinned to `dev`.
/// Otherwise respect the selected device and explicit fallback policy.
pub(crate) fn accelerated_providers_for_device(
    policy: CudaExecutionPolicy,
    cuda_device_override: Option<i32>,
    cuda_arena_bytes: Option<usize>,
) -> Vec<(
    AcceleratedProvider,
    Option<i32>,
    ort::execution_providers::ExecutionProviderDispatch,
)> {
    let mut eps = Vec::new();
    #[cfg(target_os = "macos")]
    {
        let _ = (policy, cuda_device_override, cuda_arena_bytes);
        eps.push((
            AcceleratedProvider::CoreMl,
            None,
            ort::ep::CoreML::default().build().error_on_failure(),
        ));
    }
    #[cfg(not(target_os = "macos"))]
    {
        if let Some(device_id) = cuda_device_override {
            eps.push((
                AcceleratedProvider::Cuda,
                Some(device_id),
                cuda_provider_for_device(&policy, device_id, cuda_arena_bytes),
            ));
            return eps;
        }
        for candidate in ordered_cuda_devices() {
            eps.push((
                AcceleratedProvider::Cuda,
                Some(candidate.ordinal),
                cuda_provider_for_device(&policy, candidate.ordinal, cuda_arena_bytes),
            ));
        }
    }
    #[cfg(target_os = "windows")]
    {
        eps.push((
            AcceleratedProvider::DirectMl,
            None,
            ort::ep::DirectML::default().build().error_on_failure(),
        ));
    }
    eps
}

pub(crate) fn accelerated_providers_with_limit(
    policy: CudaExecutionPolicy,
    cuda_arena_bytes: Option<usize>,
) -> Vec<(AcceleratedProvider, ort::execution_providers::ExecutionProviderDispatch)> {
    accelerated_providers_for_device(policy, None, cuda_arena_bytes)
        .into_iter()
        .map(|(kind, _, ep)| (kind, ep))
        .collect()
}

pub(crate) fn cpu_intra_threads() -> usize {
    // Half of logical CPUs clamped to [4, 8] gives ~33-40% faster ONNX CPU inference on
    // high-core hosts without regression from thread-barrier contention at 16+ threads.
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(4, 8))
        .unwrap_or(4)
}

fn is_heavy_oneshot_model(model_path: &str) -> bool {
    let lower = Path::new(model_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(model_path)
        .to_ascii_lowercase();
    lower.contains("sam2_encoder")
        || lower.contains("depth_anything")
        || lower.contains("lama")
        || lower.contains("body_parser")
        || lower.contains("face_parser")
        || lower.contains("scene_pet_seg")
}

fn build_session_with_provider(
    model_path: &str,
    ep: Option<ort::execution_providers::ExecutionProviderDispatch>,
    cuda_device_id: Option<i32>,
    verified_bytes: Option<&[u8]>,
    record_ep_assignments: bool,
    measured_cpu: bool,
) -> Result<Session> {
    let is_gpu = ep.is_some() && !measured_cpu;
    let builder = apply_shared_session_options_for_device(
        Session::builder().map_err(|e| anyhow::anyhow!("{e:?}"))?,
        cuda_device_id,
    )?;
    let builder = if let Some(provider) = ep {
        builder
            .with_no_environment_execution_providers()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_execution_providers([provider])
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
    } else {
        builder
    };
    let mut builder = builder
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .with_intra_threads(if is_gpu { 1 } else { cpu_intra_threads() })
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    if !is_gpu {
        if let Ok(next) = builder
            .clone()
            .with_config_entry("session.set_denormal_as_zero", "1")
        {
            builder = next;
        }
    }
    #[cfg(target_os = "windows")]
    if is_gpu && cuda_device_id.is_none() && is_heavy_oneshot_model(model_path) {
        if let Ok(next) = builder
            .clone()
            .with_config_entry("ep.dml.disable_memory_arena", "1")
        {
            builder = next;
        }
    }
    #[cfg(not(target_os = "windows"))]
    let _ = is_heavy_oneshot_model(model_path);
    if record_ep_assignments {
        builder = builder
            .with_config_entry("session.record_ep_graph_assignment_info", "1")
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    }
    let session = match verified_bytes {
        Some(bytes) => builder.commit_from_memory(bytes),
        None => builder.commit_from_file(model_path),
    }
    .map_err(|e| anyhow::anyhow!("load model {model_path}: {e:?}"))?;
    record_session_cuda_shrink_device(&session, cuda_device_id);
    Ok(session)
}

pub(crate) struct SessionSelection {
    pub registered_accelerator: Option<AcceleratedProvider>,
    pub selected_cuda_device_id: Option<i32>,
    pub accelerator_failures: Vec<String>,
    pub acceleration_requested: bool,
    pub runtime_library: PathBuf,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SessionModel {
    Registered,
    File,
    RawNind,
}

/// Optional immutable bytes must be nonempty; ORT validates model contents at commit.
pub(crate) fn pm_session_with_selection(
    model_path: &str,
    verified_bytes: Option<&[u8]>,
    cpu: bool,
) -> Result<(Session, SessionSelection)> {
    pm_session_with_precision(
        model_path,
        verified_bytes,
        cpu,
        false,
        verified_bytes.is_some(),
        SessionModel::Registered,
    )
}

/// File-backed session loader with EP graph assignment recording enabled.
pub(crate) fn pm_session_with_ep_assignments(
    model_path: &str,
    cpu: bool,
) -> Result<(Session, SessionSelection)> {
    pm_session_with_precision(model_path, None, cpu, false, true, SessionModel::File)
}

pub(crate) fn pm_rawnind_session(
    model_path: &str,
    cpu: bool,
) -> Result<(Session, SessionSelection)> {
    pm_session_with_precision(model_path, None, cpu, false, true, SessionModel::RawNind)
}

/// Model-scoped policy: CUDA TF32 is disabled and CPU fallback cannot inherit an EP.
pub(crate) fn pm_session_strict_fp32(model_path: &str, cpu: bool) -> Result<Session> {
    pm_session_with_precision(model_path, None, cpu, true, false, SessionModel::Registered)
        .map(|(session, _)| session)
}

fn pm_session_with_precision(
    model_path: &str,
    verified_bytes: Option<&[u8]>,
    cpu: bool,
    strict_fp32: bool,
    record_ep_assignments: bool,
    model: SessionModel,
) -> Result<(Session, SessionSelection)> {
    let filename = Path::new(model_path)
        .file_name()
        .and_then(|s| s.to_str())
        .context("模型路径缺少有效文件名")?;
    if let Some(bytes) = verified_bytes {
        let model = crate::model_manifest::find_by_filename(filename)?;
        anyhow::ensure!(!bytes.is_empty(), "模型 {} 不能为空", model.id);
    } else if model == SessionModel::Registered {
        crate::model_manifest::verify_model_path(filename, model_path)?;
    } else {
        crate::model_manifest::ensure_not_retired(filename)?;
        crate::model_manifest::verify_regular_nonempty_file(Path::new(model_path))?;
    }
    ensure_ort_dylib()?;
    let mut selection = SessionSelection {
        registered_accelerator: None,
        selected_cuda_device_id: None,
        accelerator_failures: Vec::new(),
        acceleration_requested: !cpu && !pm_ai_cpu_enabled(),
        runtime_library: ORT_STATE
            .lock()
            .map_err(|_| anyhow::anyhow!("ORT initialization lock poisoned"))?
            .selected
            .clone()
            .context("ORT library not selected")?,
    };
    if selection.acceleration_requested {
        let policy = CudaExecutionPolicy {
            conv_algo_search: configured_conv_algo_search(),
            conv_max_workspace: false,
            strict_fp32,
        };
        for (kind, cuda_dev, ep) in accelerated_providers_for_device(policy, None, None) {
            match build_session_with_provider(
                model_path,
                Some(ep),
                cuda_dev,
                verified_bytes,
                record_ep_assignments,
                false,
            ) {
                Ok(session) => {
                    selection.registered_accelerator = Some(kind);
                    selection.selected_cuda_device_id = cuda_dev;
                    return Ok((session, selection));
                }
                Err(error) => {
                    let dev_label = cuda_dev
                        .map(|d| format!("{}:{d}", kind.label()))
                        .unwrap_or_else(|| kind.label().to_string());
                    eprintln!(
                        "[pm-ai] {dev_label} session failed for {filename}, degrading to next provider: {error:#}"
                    );
                    selection
                        .accelerator_failures
                        .push(format!("{dev_label}: {error:#}"));
                }
            }
        }
    }
    let measured_cpu = model == SessionModel::RawNind && cpu;
    Ok((
        build_session_with_provider(
            model_path,
            (cpu || strict_fp32).then(|| {
                // ort's CPU::default() disables the arena. RawNIND requires the
                // session's measured TotalAllocated for host-budget admission.
                ort::ep::CPU::default()
                    .with_arena_allocator(measured_cpu)
                    .build()
                    .error_on_failure()
            }),
            None,
            verified_bytes,
            record_ep_assignments,
            measured_cpu,
        )
        .with_context(|| format!("load model {model_path}"))?,
        selection,
    ))
}

/// Load only a project-registered model, preferring platform GPU acceleration unless PM_AI_CPU=1.
pub fn pm_session(model_path: &str) -> Result<Session> {
    pm_session_with_selection(model_path, None, false).map(|(session, _)| session)
}

/// Load a project-registered model with only the CPU execution provider.
pub fn pm_session_cpu(model_path: &str) -> Result<Session> {
    pm_session_with_selection(model_path, None, true).map(|(session, _)| session)
}

/// Real ORT private CUDA BFC arena statistics queried directly from the session's
/// selected-device allocator (`OrtApi::AllocatorGetStats`). Never fabricated from
/// file sizes or whole-GPU VRAM sampling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct CudaArenaStats {
    pub device_id: i32,
    pub in_use_bytes: u64,
    pub max_in_use_bytes: u64,
    pub total_allocated_bytes: u64,
    pub max_alloc_size_bytes: u64,
    pub num_allocs: u64,
    pub limit_bytes: Option<u64>,
}

/// Query actual ORT CUDA BFC arena statistics on `cuda_device` for `session`.
/// Fails explicitly if the allocator does not match `("Cuda", cuda_device)` or
/// if any required statistic is missing/invalid.
pub fn session_cuda_arena_stats(session: &Session, cuda_device: i32) -> Result<CudaArenaStats> {
    use ort::{
        memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
        AsPointer,
    };
    use std::collections::BTreeMap;
    use std::ffi::CStr;

    anyhow::ensure!(cuda_device >= 0, "CUDA allocator device ordinal must be non-negative");
    let info = MemoryInfo::new(
        AllocationDevice::CUDA,
        cuda_device,
        AllocatorType::Arena,
        MemoryType::Default,
    )
    .map_err(|e| anyhow::anyhow!("CUDA arena MemoryInfo: {e:?}"))?;
    let allocator = Allocator::new(session, info)
        .map_err(|e| anyhow::anyhow!("CUDA arena Allocator: {e:?}"))?;

    let api = ort::api();
    let mut mem_info_ptr = std::ptr::null();
    let mut name_ptr = std::ptr::null();
    let mut actual_id = -1;
    let actual_name = unsafe {
        ort::Error::result_from_status((api.AllocatorGetInfo)(allocator.ptr(), &mut mem_info_ptr))
            .map_err(|e| anyhow::anyhow!("AllocatorGetInfo: {e}"))?;
        anyhow::ensure!(!mem_info_ptr.is_null(), "null allocator memory info");
        ort::Error::result_from_status((api.MemoryInfoGetName)(mem_info_ptr, &mut name_ptr))
            .map_err(|e| anyhow::anyhow!("MemoryInfoGetName: {e}"))?;
        ort::Error::result_from_status((api.MemoryInfoGetId)(mem_info_ptr, &mut actual_id))
            .map_err(|e| anyhow::anyhow!("MemoryInfoGetId: {e}"))?;
        anyhow::ensure!(!name_ptr.is_null(), "null allocator name");
        CStr::from_ptr(name_ptr).to_str()?.to_owned()
    };
    anyhow::ensure!(
        actual_name.eq_ignore_ascii_case("Cuda") && actual_id == cuda_device,
        "ORT allocator mismatch: expected Cuda/{cuda_device}, got {actual_name}/{actual_id}"
    );

    let mut pairs = std::ptr::null_mut();
    unsafe {
        ort::Error::result_from_status((api.AllocatorGetStats)(allocator.ptr(), &mut pairs))
            .map_err(|e| anyhow::anyhow!("AllocatorGetStats: {e}"))?;
    }
    anyhow::ensure!(!pairs.is_null(), "ORT CUDA allocator returned no statistics");
    let stats = (|| -> Result<BTreeMap<String, String>> {
        let mut keys = std::ptr::null();
        let mut values = std::ptr::null();
        let mut count = 0;
        unsafe {
            (api.GetKeyValuePairs)(pairs, &mut keys, &mut values, &mut count);
        }
        anyhow::ensure!(
            count == 0 || (!keys.is_null() && !values.is_null()),
            "null CUDA allocator statistics"
        );
        let mut map = BTreeMap::new();
        for i in 0..count {
            unsafe {
                let k = *keys.add(i);
                let v = *values.add(i);
                anyhow::ensure!(!k.is_null() && !v.is_null(), "null CUDA allocator statistic entry");
                map.insert(
                    CStr::from_ptr(k).to_str()?.to_owned(),
                    CStr::from_ptr(v).to_str()?.to_owned(),
                );
            }
        }
        Ok(map)
    })();
    unsafe {
        (api.ReleaseKeyValuePairs)(pairs);
    }
    let stats = stats?;
    let parse_req = |key: &str| -> Result<u64> {
        let raw = stats
            .get(key)
            .with_context(|| format!("ORT CUDA arena stat '{key}' unavailable"))?;
        raw.parse::<u64>()
            .with_context(|| format!("ORT CUDA arena stat '{key}' invalid: {raw}"))
    };
    let in_use_bytes = parse_req("InUse")?;
    let max_in_use_bytes = parse_req("MaxInUse")?;
    let total_allocated_bytes = parse_req("TotalAllocated")?;
    let max_alloc_size_bytes = parse_req("MaxAllocSize")?;
    let num_allocs = parse_req("NumAllocs")?;
    let limit_bytes = stats.get("Limit").and_then(|v| v.parse::<u64>().ok());
    Ok(CudaArenaStats {
        device_id: actual_id,
        in_use_bytes,
        max_in_use_bytes,
        total_allocated_bytes,
        max_alloc_size_bytes,
        num_allocs,
        limit_bytes,
    })
}

/// Detect CUDA/cuDNN/ORT GPU allocation failures (OOM, workspace alloc, BFC arena exhausted).
pub fn is_cuda_oom_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    [
        "cuda vram exhausted",
        "bfc_arena",
        "bfcarena",
        "allocaterawinternal",
        "failed to allocate memory",
        "out of memory",
        "cudaerrormemoryallocation",
        "cuda_error_out_of_memory",
        "cudnn_status_alloc_failed",
        "cudnn_status_not_initialized",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Detect fatal CUDA/GPU device or context loss errors that require isolating the
/// old device generation and permitting at most one clean recovery attempt.
pub fn is_cuda_device_loss_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    [
        "device lost",
        "device reset",
        "cudaerrordeviceunavailable",
        "cudaerrorillegaladdress",
        "cudaerrorlaunchfailure",
        "cudaerroreccuncorrectable",
        "cudaerrorhardwarestackerror",
        "cudaerrorassert",
        "cuda_error_launch_failed",
        "cuda_error_illegal_address",
        "cuda_error_context_is_destroyed",
        "cuda_error_ecc_uncorrectable",
        "vk_error_device_lost",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

/// Detect GPU execution-provider initialization or runtime errors indicating this GPU device
/// cannot execute the model and the caller should degrade to the next GPU or CPU.
pub fn is_gpu_provider_failure_message(message: &str) -> bool {
    if is_cuda_oom_message(message) || is_cuda_device_loss_message(message) {
        return true;
    }
    let lower = message.to_ascii_lowercase();
    [
        "gpu session init failed",
        "cuda session init failed",
        "cudaexecutionprovider",
        "cuda failure",
        "cudaerror",
        "cuda_error_",
        "cudnn_status_",
        "cublas_status_",
        "retouch provider registration",
        "no cuda-capable device",
        "insufficient driver",
        "coreml",
        "directml",
        "dmlexecutionprovider",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}
