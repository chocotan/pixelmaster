//! Shared ONNX Runtime session construction: CUDA execution provider when
//! available, transparent CPU fallback otherwise. Uses load-dynamic ort, so
//! the dylib path is resolved once before the first session is created.
use anyhow::{Context, Result};
use ort::session::Session;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

static CUDA_DEVICE: Mutex<Option<(String, Option<i32>)>> = Mutex::new(None);

/// Match the selected renderer to CUDA's visible physical UUIDs, including CVD reordering.
pub fn configure_render_device(identity: &pm_render_contract::GpuIdentity) -> Result<()> {
    let mut selection = CUDA_DEVICE.lock().map_err(|_| anyhow::anyhow!("CUDA device selection lock poisoned"))?;
    let key = format!("{}:{}:{}", identity.backend, identity.uuid, identity.name);
    if selection.as_ref().is_some_and(|(selected, _)| selected == &key) { return Ok(()); }
    anyhow::ensure!(selection.is_none(), "ORT render adapter is already pinned to another device; use a separate process");
    let device = render_cuda_device(identity)?;
    eprintln!("[pm-ai] render adapter={} UUID={}; CUDA visible ordinal={device:?}", identity.name, identity.uuid);
    *selection = Some((key, device));
    Ok(())
}

/// Identity/readiness probe only; initializes the driver but creates no CUDA context or model.
pub fn render_cuda_device(identity: &pm_render_contract::GpuIdentity) -> Result<Option<i32>> {
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    if visible.as_deref().is_some_and(|value| value.trim().is_empty() || value.trim() == "-1")
        || !(identity.device_vendor.eq_ignore_ascii_case("0x10de") || identity.name.to_ascii_lowercase().contains("nvidia")) {
        return Ok(None);
    }
    #[cfg(all(any(target_os = "linux", windows), feature = "wgpu-backend"))]
    {
        let explicit = std::env::var("PM_CUDA_DEVICE_ID").ok()
            .map(|value| value.trim().parse::<i32>().context("invalid PM_CUDA_DEVICE_ID"))
            .transpose()?;
        use pm_gpu_engine::device_identity::{cuda_ordinal_for_uuid, cuda_visible_uuids};
        match cuda_visible_uuids().and_then(|ids| cuda_ordinal_for_uuid(&identity.uuid, &ids, explicit)) {
            Ok(ordinal) => Ok(Some(ordinal)),
            Err(error) if cfg!(windows) && explicit.is_none() => {
                eprintln!("[pm-ai] skipping CUDA for {}: {error:#}", identity.name);
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }
    #[cfg(all(windows, not(feature = "wgpu-backend")))]
    { Ok(None) }
    #[cfg(not(any(windows, all(target_os = "linux", feature = "wgpu-backend"))))]
    anyhow::bail!("verified renderer/CUDA physical UUID mapping is unavailable on this backend")
}

pub(crate) fn render_device_cache_key()->String {
    format!("{:?}",CUDA_DEVICE.lock().unwrap_or_else(|p|p.into_inner()).as_ref())
}
pub(crate) fn cuda_device_id() -> Option<i32> {
    if let Some((_, id)) = CUDA_DEVICE.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
        return *id;
    }
    // Background analysis can start before the renderer is pinned. Never guess a Windows ordinal.
    if cfg!(target_os = "windows") {
        return None;
    }
    let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    if visible
        .as_deref()
        .is_some_and(|v| v.trim().is_empty() || v.trim() == "-1")
    {
        return None;
    }
    if let Some(id) = std::env::var("PM_CUDA_DEVICE_ID")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
    {
        return Some(id);
    }
    if visible.is_none() {
        if let Some(idx) = std::env::var("PM_GPU_INDEX")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
        {
            return Some(idx);
        }
    }
    Some(0)
}

/// On Windows, CUDA requires a pinned render adapter. Never infer a CUDA ordinal from wgpu.
pub fn active_cuda_device_id() -> Option<i32> {
    cuda_device_id()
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
            let directory = exe.parent()?.join("onnxruntime-gpu/lib");
            [LIBRARY, "libonnxruntime.so.1.29.0"]
                .into_iter()
                .map(|name| directory.join(name))
                .find(|path| path.is_file())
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
    let canonical = std::fs::canonicalize(&path).unwrap_or(path);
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

fn configured_cuda_device_id() -> Option<i32> {
    if pm_ai_cpu_enabled() {
        return None;
    }
    cuda_device_id()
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
    configured_conv_algo_override().unwrap_or(ort::ep::cuda::ConvAlgorithmSearch::Default)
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
    let cfg_res = unsafe {
        ort::Error::result_from_status((api.CreateArenaCfg)(0, 1, -1, -1, &mut arena_cfg))
    };
    if let Err(err) = cfg_res {
        eprintln!("[pm-ai] CreateArenaCfg failed: {err}");
        return false;
    }
    if arena_cfg.is_null() {
        return false;
    }
    let ep_name = c"CUDAExecutionProvider";
    let reg_res = unsafe {
        ort::Error::result_from_status((api.CreateAndRegisterAllocatorV2)(
            env.ptr().cast_mut(),
            ep_name.as_ptr(),
            mem_info.ptr(),
            arena_cfg,
            std::ptr::null(),
            std::ptr::null(),
            0,
        ))
    }
    .or_else(|_| unsafe {
        ort::Error::result_from_status((api.CreateAndRegisterAllocator)(
            env.ptr().cast_mut(),
            mem_info.ptr(),
            arena_cfg,
        ))
    });
    unsafe { (api.ReleaseArenaCfg)(arena_cfg) };
    match reg_res {
        Ok(()) => {
            registered.push(device_id);
            true
        }
        Err(err) => {
            let msg = err.to_string();
            if msg.contains("already") || msg.contains("registered") || msg.contains("exist") {
                registered.push(device_id);
                true
            } else {
                eprintln!("[pm-ai] CreateAndRegisterAllocator failed for gpu:{device_id}: {msg}");
                false
            }
        }
    }
}

static CUDA_SHRINK_SESSIONS: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<usize, i32>>,
> = std::sync::OnceLock::new();

pub(crate) fn record_session_cuda_shrink_device(session: &Session, cuda_device: Option<i32>) {
    use ort::AsPointer;
    let map = CUDA_SHRINK_SESSIONS.get_or_init(|| std::sync::Mutex::new(Default::default()));
    let mut guard = map.lock().unwrap_or_else(|p| p.into_inner());
    let key = session.ptr() as usize;
    match cuda_device {
        Some(dev) => {
            guard.insert(key, dev);
        }
        None => {
            guard.remove(&key);
        }
    }
}

pub(crate) fn session_cuda_shrink_device(session: &Session) -> Option<i32> {
    use ort::AsPointer;
    if std::env::var_os("PM_DISABLE_CUDA_SHRINK").is_some() {
        return None;
    }
    let map = CUDA_SHRINK_SESSIONS.get_or_init(|| std::sync::Mutex::new(Default::default()));
    let guard = map.lock().unwrap_or_else(|p| p.into_inner());
    guard.get(&(session.ptr() as usize)).copied()
}

pub(crate) fn apply_shared_session_options(
    builder: ort::session::builder::SessionBuilder,
    provider: Option<&ort::ep::ExecutionProviderDispatch>,
) -> Result<ort::session::builder::SessionBuilder> {
    #[cfg(windows)]
    if provider.is_some_and(|ep| ep.downcast_ref::<ort::ep::DirectML>().is_some()) {
        return builder.with_memory_pattern(false)
            .and_then(|b| b.with_parallel_execution(false))
            .map_err(|e| anyhow::anyhow!("ORT DirectML options: {e:?}"));
    }
    if provider.is_some_and(|ep| ep.downcast_ref::<ort::ep::CUDA>().is_some()) {
        if let Some(dev) = configured_cuda_device_id() {
            if ensure_shared_cuda_env_allocator(dev) {
                return builder
                    .with_env_allocators()
                    .map_err(|e| anyhow::anyhow!("ORT env allocators: {e:?}"));
            }
        }
    }
    Ok(builder)
}

pub(crate) fn cuda_shrink_run_options_for_device(
    cuda_device: Option<i32>,
) -> Result<Option<ort::session::RunOptions>> {
    if std::env::var_os("PM_DISABLE_CUDA_SHRINK").is_some() {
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

pub(crate) fn cuda_shrink_run_options() -> Result<Option<ort::session::RunOptions>> {
    cuda_shrink_run_options_for_device(None)
}

pub(crate) fn cuda_shrink_run_options_for_session(
    session: &Session,
) -> Result<Option<ort::session::RunOptions>> {
    cuda_shrink_run_options_for_device(session_cuda_shrink_device(session))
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

/// Platform-ordered list of GPU execution providers to attempt before CPU fallback.
/// - macOS: CoreML
/// - Windows: CUDA (NVIDIA) -> DirectML (AMD/Intel/NVIDIA universal)
/// - Linux: CUDA
pub(crate) fn accelerated_providers(
    strict_fp32: bool,
) -> Vec<(
    AcceleratedProvider,
    ort::execution_providers::ExecutionProviderDispatch,
)> {
    accelerated_providers_for(strict_fp32, None)
}

pub(crate) fn accelerated_providers_for(
    strict_fp32: bool,
    model: Option<crate::analysis_models::AnalysisModelKind>,
) -> Vec<(AcceleratedProvider, ort::execution_providers::ExecutionProviderDispatch)> {
    let policy = model.map_or_else(
        || crate::session::CudaExecutionPolicy {
            conv_algo_search: configured_conv_algo_search(),
            conv_max_workspace: false,
            strict_fp32,
        },
        |kind| {
            let mut p = kind.cuda_policy();
            p.strict_fp32 = strict_fp32;
            p
        },
    );
    accelerated_providers_for_policy(policy)
}

pub(crate) fn accelerated_providers_for_policy(
    policy: crate::session::CudaExecutionPolicy,
) -> Vec<(AcceleratedProvider, ort::execution_providers::ExecutionProviderDispatch)> {
    let mut eps = Vec::new();
    #[cfg(target_os = "macos")]
    {
        let _ = policy;
        eps.push((
            AcceleratedProvider::CoreMl,
            ort::ep::CoreML::default().build().error_on_failure(),
        ));
    }
    #[cfg(not(target_os = "macos"))]
    {
        if let Some(device_id) = configured_cuda_device_id() {
            let mut cuda = ort::ep::CUDA::default()
                .with_device_id(device_id)
                .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
                .with_conv_max_workspace(policy.conv_max_workspace)
                .with_conv_algorithm_search(policy.conv_algo_search);
            if policy.strict_fp32 {
                cuda = cuda.with_tf32(false);
            }
            eps.push((AcceleratedProvider::Cuda, cuda.build().error_on_failure()));
        }
    }
    #[cfg(target_os = "windows")]
    {
        eps.push((
            AcceleratedProvider::DirectMl,
            ort::ep::DirectML::default().build().error_on_failure(),
        ));
    }
    eps
}

pub(crate) fn cpu_intra_threads() -> usize {
    // Half of logical CPUs clamped to [4, 8] gives ~33-40% faster ONNX CPU inference on
    // high-core hosts without regression from thread-barrier contention at 16+ threads.
    std::thread::available_parallelism()
        .map(|n| (n.get() / 2).clamp(4, 8))
        .unwrap_or(4)
}

fn build_session_with_provider(
    model_path: &str,
    ep: Option<ort::execution_providers::ExecutionProviderDispatch>,
    verified_bytes: Option<&[u8]>,
) -> Result<Session> {
    let is_gpu = ep.as_ref().is_some_and(|p| p.downcast_ref::<ort::ep::CPU>().is_none());
    let builder = apply_shared_session_options(
        Session::builder().map_err(|e| anyhow::anyhow!("{e:?}"))?,
        ep.as_ref(),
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
    let session = match verified_bytes {
        Some(bytes) => builder
            .with_config_entry("session.record_ep_graph_assignment_info", "1")
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .commit_from_memory(bytes),
        None => builder.commit_from_file(model_path),
    }
    .map_err(|e| anyhow::anyhow!("load model {model_path}: {e:?}"))?;
    record_session_cuda_shrink_device(&session, None);
    Ok(session)
}

pub(crate) struct SessionSelection {
    pub registered_accelerator: Option<AcceleratedProvider>,
    pub accelerator_failures: Vec<String>,
    pub acceleration_requested: bool,
    pub runtime_library: PathBuf,
}

/// Optional immutable bytes must be nonempty; ORT validates model contents at commit.
pub(crate) fn pm_session_with_selection(
    model_path: &str,
    verified_bytes: Option<&[u8]>,
    cpu: bool,
) -> Result<(Session, SessionSelection)> {
    pm_session_with_precision(model_path, verified_bytes, cpu, false)
}

/// Model-scoped policy: CUDA TF32 is disabled and CPU fallback cannot inherit an EP.
pub(crate) fn pm_session_strict_fp32(model_path: &str, cpu: bool) -> Result<Session> {
    pm_session_with_precision(model_path, None, cpu, true).map(|(session, _)| session)
}

fn pm_session_with_precision(
    model_path: &str,
    verified_bytes: Option<&[u8]>,
    cpu: bool,
    strict_fp32: bool,
) -> Result<(Session, SessionSelection)> {
    let filename = Path::new(model_path)
        .file_name()
        .and_then(|s| s.to_str())
        .context("模型路径缺少有效文件名")?;
    if let Some(bytes) = verified_bytes {
        let model = crate::model_manifest::find_by_filename(filename)?;
        anyhow::ensure!(!bytes.is_empty(), "模型 {} 不能为空", model.id);
    } else {
        crate::model_manifest::verify_model_path(filename, model_path)?;
    }
    ensure_ort_dylib()?;
    let mut selection = SessionSelection {
        registered_accelerator: None,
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
        for (kind, ep) in accelerated_providers(strict_fp32) {
            match build_session_with_provider(model_path, Some(ep), verified_bytes) {
                Ok(session) => {
                    record_session_cuda_shrink_device(
                        &session,
                        if kind == AcceleratedProvider::Cuda {
                            configured_cuda_device_id().filter(|&d| ensure_shared_cuda_env_allocator(d))
                        } else {
                            None
                        },
                    );
                    selection.registered_accelerator = Some(kind);
                    return Ok((session, selection));
                }
                Err(error) => {
                    eprintln!(
                        "[pm-ai] {} session failed for {filename}, trying next provider: {error:#}",
                        kind.label()
                    );
                    selection
                        .accelerator_failures
                        .push(format!("{}: {error:#}", kind.label()));
                }
            }
        }
    }
    Ok((
        build_session_with_provider(
            model_path,
            (cpu || strict_fp32).then(|| ort::ep::CPU::default().build().error_on_failure()),
            verified_bytes,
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
