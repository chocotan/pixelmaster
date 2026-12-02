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

fn build_session(model_path: &str, accelerated: bool) -> Result<Session> {
    let builder = Session::builder().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let builder = if accelerated {
        #[cfg(target_os = "macos")]
        let ep = ort::ep::CoreML::default().build();
        #[cfg(not(target_os = "macos"))]
        let ep = ort::ep::CUDA::default()
            .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
            .with_conv_max_workspace(false)
            .build();
        builder
            .with_execution_providers([ep])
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

/// Load only a project-registered model, preferring CUDA unless PM_AI_CPU=1.
pub fn pm_session(model_path: &str) -> Result<Session> {
    let filename = std::path::Path::new(model_path)
        .file_name()
        .and_then(|name| name.to_str())
        .context("模型路径缺少有效文件名")?;
    crate::model_manifest::verify_model_path(filename, model_path)?;
    ensure_ort_dylib()?;
    if std::env::var_os("PM_AI_CPU").is_none() {
        match build_session(model_path, true) {
            Ok(session) => return Ok(session),
            Err(error) => {
                eprintln!("[pm-ai] CUDA session failed, falling back to CPU: {error:#}");
            }
        }
    }
    build_session(model_path, false).with_context(|| format!("load model {model_path}"))
}
