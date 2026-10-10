//! Shared ONNX Runtime session construction: CUDA execution provider when
//! available, transparent CPU fallback otherwise. Uses load-dynamic ort, so
//! the dylib path is resolved once before the first session is created.

use anyhow::{Context, Result};
use ort::session::Session;

/// Point ort at the bundled onnxruntime dylib (<exe>/onnxruntime-gpu/lib).
/// No-op when ORT_DYLIB_PATH is already set or the bundled lib is missing.
fn ensure_ort_dylib() {
    if std::env::var_os("ORT_DYLIB_PATH").is_some() {
        return;
    }
    let Some(exe) = std::env::current_exe().ok() else {
        return;
    };
    let Some(dir) = exe.parent() else { return };
    for name in ["libonnxruntime.so", "libonnxruntime.so.1.29.0"] {
        let candidate = dir.join("onnxruntime-gpu/lib").join(name);
        if candidate.is_file() {
            // SAFETY: single-threaded init window before any session exists;
            // worst case a concurrent reader sees the default CPU lookup.
            unsafe { std::env::set_var("ORT_DYLIB_PATH", &candidate) };
            return;
        }
    }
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

/// Create a session for `model_path`, preferring CUDA unless PM_AI_CPU=1.
pub fn pm_session(model_path: &str) -> Result<Session> {
    ensure_ort_dylib();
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
