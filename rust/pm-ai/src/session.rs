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
    #[cfg(all(target_os = "linux", feature = "wgpu-backend"))]
    {
        let explicit = std::env::var("PM_CUDA_DEVICE_ID").ok()
            .map(|value| value.trim().parse::<i32>().context("invalid PM_CUDA_DEVICE_ID"))
            .transpose()?;
        let visible = pm_gpu_engine::device_identity::cuda_visible_uuids()?;
        pm_gpu_engine::device_identity::cuda_ordinal_for_uuid(&identity.uuid, &visible, explicit).map(Some)
    }
    #[cfg(not(all(target_os = "linux", feature = "wgpu-backend")))]
    anyhow::bail!("verified renderer/CUDA physical UUID mapping is unavailable on this backend")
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

/// Active CUDA device ordinal resolved from pinned render adapter, `PM_CUDA_DEVICE_ID`,
/// or `PM_GPU_INDEX` (returns `None` when `CUDA_VISIBLE_DEVICES` disables CUDA or a
/// non-NVIDIA render adapter was configured).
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
    let mut eps = Vec::new();
    #[cfg(target_os = "macos")]
    {
        let _ = strict_fp32;
        eps.push((
            AcceleratedProvider::CoreMl,
            ort::ep::CoreML::default().build().error_on_failure(),
        ));
    }
    #[cfg(not(target_os = "macos"))]
    {
        // Use CUDA EP's default convolution algorithm (IMPLICIT_PRECOMP_GEMM) with exact-size
        // arena growth; ORT 1.29 + cuDNN 9 Heuristic search triggers bogus ~34 GB workspace
        // allocation requests on several opset-17 UNet decoder Conv nodes.
        if let Some(device_id)=cuda_device_id() {
        let mut cuda = ort::ep::CUDA::default()
            .with_device_id(device_id)
            .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
            .with_conv_max_workspace(false)
            .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Default);
        if strict_fp32 {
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
    let builder = Session::builder().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let is_gpu = ep.is_some();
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
    match verified_bytes {
        Some(bytes) => builder
            .with_config_entry("session.record_ep_graph_assignment_info", "1")
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .commit_from_memory(bytes),
        None => builder.commit_from_file(model_path),
    }
    .map_err(|e| anyhow::anyhow!("load model {model_path}: {e:?}"))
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
        acceleration_requested: !cpu && std::env::var_os("PM_AI_CPU").is_none(),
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
