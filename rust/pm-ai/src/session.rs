//! Shared ONNX Runtime session construction: CUDA execution provider when
//! available, transparent CPU fallback otherwise. Uses load-dynamic ort, so
//! the dylib path is resolved once before the first session is created.

use anyhow::{Context, Result};
use ort::session::Session;

use std::path::{Path, PathBuf};
use std::sync::Mutex;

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
) -> Vec<(AcceleratedProvider, ort::execution_providers::ExecutionProviderDispatch)> {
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
        // Always prefer Heuristic cuDNN algorithm search + bounded workspace + exact-size
        // arena growth so ORT CUDA does not burn hundreds of MB of workspace VRAM or stall
        // 1-3s benchmarking EXHAUSTIVE algorithms on cold start.
        let mut cuda = ort::ep::CUDA::default()
            .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
            .with_conv_max_workspace(false)
            .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic);
        if strict_fp32 {
            cuda = cuda.with_tf32(false);
        }
        eps.push((AcceleratedProvider::Cuda, cuda.build().error_on_failure()));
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

fn build_session_with_provider(
    model_path: &str,
    ep: Option<ort::execution_providers::ExecutionProviderDispatch>,
) -> Result<Session> {
    let builder = Session::builder().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let builder = if let Some(provider) = ep {
        builder
            .with_no_environment_execution_providers()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_execution_providers([provider])
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
    } else {
        builder
    };
    builder
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .with_intra_threads(4)
        .map_err(|e| anyhow::anyhow!("{e:?}"))?
        .commit_from_file(model_path)
        .map_err(|e| anyhow::anyhow!("load model {model_path}: {e:?}"))
}

/// Load only a project-registered model, preferring platform GPU acceleration unless PM_AI_CPU=1.
pub fn pm_session(model_path: &str) -> Result<Session> {
    let filename = std::path::Path::new(model_path)
        .file_name()
        .and_then(|name| name.to_str())
        .context("模型路径缺少有效文件名")?;
    crate::model_manifest::verify_model_path(filename, model_path)?;
    ensure_ort_dylib()?;
    if std::env::var_os("PM_AI_CPU").is_none() {
        for (kind, ep) in accelerated_providers(false) {
            match build_session_with_provider(model_path, Some(ep)) {
                Ok(session) => return Ok(session),
                Err(error) => {
                    eprintln!(
                        "[pm-ai] {} session failed for {filename}, trying next provider: {error:#}",
                        kind.label()
                    );
                }
            }
        }
    }
    build_session_with_provider(model_path, None)
        .with_context(|| format!("load model {model_path}"))
}
