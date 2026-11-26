//! Shared ONNX Runtime session construction: CUDA execution provider when
//! available, transparent CPU fallback otherwise. Uses load-dynamic ort, so
//! the dylib path is resolved once before the first session is created.

use anyhow::{Context, Result};
use ort::session::Session;

fn load_ort_dylib() -> Result<()> {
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
    // Load the library without committing environment options owned by the application.
    let _ = ort::init_from(&path)
        .with_context(|| format!("load ONNX Runtime dylib {}", path.display()))?;
    Ok(())
}

/// Load ORT explicitly so missing/incompatible dylibs return errors before ort::api panics.
pub(crate) fn ensure_ort_dylib() -> Result<()> {
    static LOADED: std::sync::OnceLock<std::result::Result<(), String>> = std::sync::OnceLock::new();
    // ort rc.13 marks its loader initialized even on Err; never retry that failed loader.
    LOADED.get_or_init(|| load_ort_dylib().map_err(|error| format!("{error:#}")))
        .as_ref()
        .map(|_| ())
        .map_err(|error| anyhow::anyhow!("{error}"))
}

fn build_session(model_path: &str, cuda: bool) -> Result<Session> {
    let builder = Session::builder().map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let builder = if cuda {
        builder
            .with_execution_providers([ort::ep::CUDA::default()
                .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
                .with_conv_max_workspace(false)
                .build()])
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
