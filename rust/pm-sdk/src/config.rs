use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
mod renderer;
pub use renderer::RenderBackendKind;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    Auto,
    Cuda,
    Metal,
    Opencl,
    #[default]
    Cpu,
}

/// No working-directory discovery or process environment mutation occurs here.
/// Paths supplied by a host are made absolute once when the session is created.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct SdkConfig {
    /// Retired worker fields retained for JSON ABI compatibility; never used.
    pub runtime_dir: Option<PathBuf>,
    pub worker_path: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    /// Optional fixed local retouch exports, independent of the analysis models.
    pub retouch_models_dir: Option<PathBuf>,
    /// None disables disk caching. An explicit directory is session-local.
    pub cache_dir: Option<PathBuf>,
    pub ort_library: Option<PathBuf>,
    /// CPU by default for analysis/retouch/RawNIND; rendering remains wgpu.
    pub backend: Backend,
    /// None reads PM_RENDER_BACKEND; absence defaults to wgpu.
    pub render_backend: Option<RenderBackendKind>,
}
impl SdkConfig {
    /// Load config with paths relative to the config file, independently of cwd.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = std::fs::canonicalize(path.as_ref())?;
        let mut config: Self = serde_json::from_slice(&std::fs::read(&path)?)?;
        let base = path
            .parent()
            .context("configuration has no parent directory")?;
        for field in [
            &mut config.runtime_dir,
            &mut config.worker_path,
            &mut config.models_dir,
            &mut config.retouch_models_dir,
            &mut config.cache_dir,
            &mut config.ort_library,
        ] {
            if let Some(value) = field {
                if value.is_relative() {
                    *value = base.join(&value);
                }
            }
        }
        config.normalize()
    }
    /// Opt-in compatibility with command-line environments. The core does not
    /// inspect the caller's cwd for a repository, workers, models or projects.
    pub fn from_environment() -> Self {
        let env_path = |name| {
            std::env::var_os(name)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        };
        let cache_dir = env_path("PM_AI_CACHE_DIR").or_else(|| {
            env_path("XDG_CACHE_HOME")
                .or_else(|| env_path("HOME").map(|p| p.join(".cache")))
                .map(|p| p.join("pixelmaster/ai"))
        });
        Self {
            runtime_dir: env_path("PM_RUNTIME_DIR"),
            worker_path: env_path("PM_HALIDE_WORKER"),
            models_dir: env_path("PM_MODELS"),
            retouch_models_dir: env_path("PM_RETOUCH_MODELS"),
            cache_dir,
            ort_library: env_path("ORT_DYLIB_PATH"),
            backend: Backend::default(),
            render_backend: None,
        }
    }
    pub(crate) fn normalize(mut self) -> Result<Self> {
        self.validate_renderer()?;
        for path in [
            &mut self.models_dir,
            &mut self.retouch_models_dir,
            &mut self.cache_dir,
            &mut self.ort_library,
        ] {
            if let Some(p) = path {
                if p.as_os_str().is_empty() {
                    bail!("SDK configuration paths cannot be empty");
                }
                if p.is_relative() {
                    *p = std::env::current_dir()?.join(&p);
                }
            }
        }
        Ok(self)
    }
    pub(crate) fn models(&self) -> Result<&Path> {
        self.models_dir
            .as_deref()
            .context("modelsDir is required for AI analysis")
    }
}
