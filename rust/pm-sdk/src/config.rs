use anyhow::{bail, Context, Result};
use pm_engine::{HalideBackend, ProductHalideEngine};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Backend {
    #[default]
    Auto,
    Cuda,
    Metal,
    Opencl,
    Cpu,
}

/// No working-directory discovery or process environment mutation occurs here.
/// Paths supplied by a host are made absolute once when the session is created.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct SdkConfig {
    pub runtime_dir: Option<PathBuf>,
    pub worker_path: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    /// Optional fixed local retouch exports, independent of the analysis models.
    pub retouch_models_dir: Option<PathBuf>,
    /// None disables disk caching. An explicit directory is session-local.
    pub cache_dir: Option<PathBuf>,
    pub ort_library: Option<PathBuf>,
    pub backend: Backend,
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
            backend: Backend::Auto,
        }
    }
    pub(crate) fn normalize(mut self) -> Result<Self> {
        for path in [
            &mut self.runtime_dir,
            &mut self.worker_path,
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
        if let Some(p) = &self.runtime_dir {
            if !p.is_dir() {
                bail!("runtimeDir is not a directory: {}", p.display());
            }
            let manifest = p.join("runtime.json");
            if manifest.is_file() {
                let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
                if doc["sdkAbiVersion"].as_u64() != Some(1) {
                    bail!("incompatible SDK runtime manifest: {}", manifest.display());
                }
            }
        }
        Ok(self)
    }
    pub(crate) fn spawn(&self) -> Result<(ProductHalideEngine, String)> {
        if let Some(worker) = &self.worker_path {
            let engine = match self.backend {
                Backend::Auto => ProductHalideEngine::spawn(worker),
                Backend::Cuda => {
                    ProductHalideEngine::spawn_with_backend(worker, HalideBackend::Cuda)
                }
                Backend::Metal => {
                    ProductHalideEngine::spawn_with_backend(worker, HalideBackend::Metal)
                }
                Backend::Opencl => {
                    ProductHalideEngine::spawn_with_backend(worker, HalideBackend::Opencl)
                }
                Backend::Cpu => ProductHalideEngine::spawn_with_backend(worker, HalideBackend::Cpu),
            }
            .with_context(|| format!("explicit SDK worker {}", worker.display()))?;
            return Ok((engine, worker.display().to_string()));
        }
        let dir = self
            .runtime_dir
            .as_ref()
            .context("set runtimeDir or workerPath in SdkConfig")?;
        let suffix = std::env::consts::EXE_SUFFIX;
        let candidates: &[(&str, HalideBackend)] = match self.backend {
            Backend::Auto => &[
                ("cuda", HalideBackend::Cuda),
                ("metal", HalideBackend::Metal),
                ("opencl", HalideBackend::Opencl),
                ("cpu", HalideBackend::Cpu),
            ],
            Backend::Cuda => &[("cuda", HalideBackend::Cuda)],
            Backend::Metal => &[("metal", HalideBackend::Metal)],
            Backend::Opencl => &[("opencl", HalideBackend::Opencl)],
            Backend::Cpu => &[("cpu", HalideBackend::Cpu)],
        };
        let mut errors = Vec::new();
        for (name, backend) in candidates {
            let file = format!("pm-halide-worker-{name}{suffix}");
            for path in [dir.join(&file), dir.join("workers").join(&file)] {
                if !path.is_file() {
                    continue;
                }
                match ProductHalideEngine::spawn_with_backend(&path, *backend) {
                    Ok(engine) => return Ok((engine, path.display().to_string())),
                    Err(error) => errors.push(format!("{}: {error:#}", path.display())),
                }
            }
        }
        bail!(
            "no usable {:?} SDK worker under {}: {}",
            self.backend,
            dir.display(),
            errors.join("; ")
        )
    }
    pub(crate) fn models(&self) -> Result<&Path> {
        self.models_dir
            .as_deref()
            .context("modelsDir is required for AI analysis")
    }
}
