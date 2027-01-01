use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
mod renderer;
pub use renderer::RenderBackendKind;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PipelineCacheSlotKind {
    #[default]
    Ui,
    Worker,
}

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
    /// Dedicated wgpu PipelineCache slot (`ui` vs `worker`).
    pub pipeline_cache_slot: Option<PipelineCacheSlotKind>,
}
impl SdkConfig {
    /// Check availability without opening model sessions. The analysis job
    /// performs the normal weight verification before using the models.
    pub fn has_base_analysis_models(&self) -> bool {
        let Some(dir) = self.models_dir.as_deref() else { return false };
        crate::ModelCatalogSnapshot::capture().is_ok_and(|catalog| {
            catalog.required_analysis_models(pm_ai::analyzer::AnalysisScope::Base)
                .all(|kind| catalog.runtime_path(dir, kind.id()).is_ok())
        })
    }

    /// Load config with paths relative to the config file, independently of cwd.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = std::fs::canonicalize(path.as_ref())?;
        let mut config: Self = serde_json::from_slice(&std::fs::read(&path)?)?;
        let base = path
            .parent()
            .context("configuration has no parent directory")?;
        for field in [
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
    /// Parent for application-specific cache namespaces, before PM_AI_CACHE_DIR overrides.
    pub fn system_cache_root() -> Option<PathBuf> {
        let path = |key: &str| std::env::var_os(key).filter(|p| !p.is_empty()).map(PathBuf::from);
        if let Some(root) = path("XDG_CACHE_HOME") {
            return Some(root);
        }
        #[cfg(windows)]
        return path("LOCALAPPDATA")
            .or_else(|| path("USERPROFILE").map(|p| p.join("AppData/Local")))
            .or_else(|| path("HOME").map(|p| p.join(".cache")));
        #[cfg(target_os = "macos")]
        return path("HOME").or_else(std::env::home_dir).map(|p| p.join("Library/Caches"));
        #[cfg(not(any(windows, target_os = "macos")))]
        path("HOME").map(|p| p.join(".cache"))
    }

    /// Explicit environment configuration; retired worker variables are errors.
    /// The core does not discover resources in the caller's working directory.
    pub fn from_environment() -> Result<Self> {
        for name in ["PM_RUNTIME_DIR", "PM_HALIDE_WORKER"] {
            if std::env::var_os(name).is_some() {
                bail!("{name} is retired; remove it (wgpu rendering uses no runtime directory or worker)");
            }
        }
        let env_path = |name| {
            std::env::var_os(name)
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        };
        let cache_dir = env_path("PM_AI_CACHE_DIR")
            .or_else(|| Self::system_cache_root().map(|p| p.join("pixelmaster/ai")));
        Ok(Self {
            models_dir: env_path("PM_MODELS"),
            retouch_models_dir: env_path("PM_RETOUCH_MODELS"),
            cache_dir,
            ort_library: env_path("ORT_DYLIB_PATH"),
            backend: Backend::default(),
            render_backend: None,
            pipeline_cache_slot: None,
        })
    }
    /// Deserialize partial configuration JSON while preserving environment defaults
    /// for omitted fields (`modelsDir`, `retouchModelsDir`, `cacheDir`, `ortLibrary`).
    /// An explicit `cacheDir: null` disables persistent caching.
    pub fn from_json_with_environment(json: &str) -> Result<Self> {
        fn present_cache_dir<'de, D: serde::Deserializer<'de>>(
            deserializer: D,
        ) -> Result<Option<Option<PathBuf>>, D::Error> {
            Option::deserialize(deserializer).map(Some)
        }

        #[derive(Deserialize, Default)]
        #[serde(default, rename_all = "camelCase", deny_unknown_fields)]
        struct SdkConfigPatch {
            models_dir: Option<PathBuf>,
            retouch_models_dir: Option<PathBuf>,
            #[serde(deserialize_with = "present_cache_dir")]
            cache_dir: Option<Option<PathBuf>>,
            ort_library: Option<PathBuf>,
            backend: Option<Backend>,
            render_backend: Option<RenderBackendKind>,
            pipeline_cache_slot: Option<PipelineCacheSlotKind>,
        }
        let patch: SdkConfigPatch = serde_json::from_str(json)?;
        let mut cfg = Self::from_environment()?;
        if patch.models_dir.is_some() {
            cfg.models_dir = patch.models_dir;
        }
        if patch.retouch_models_dir.is_some() {
            cfg.retouch_models_dir = patch.retouch_models_dir;
        }
        if let Some(cache_dir) = patch.cache_dir {
            cfg.cache_dir = cache_dir;
        }
        if patch.ort_library.is_some() {
            cfg.ort_library = patch.ort_library;
        }
        if let Some(backend) = patch.backend {
            cfg.backend = backend;
        }
        if patch.render_backend.is_some() {
            cfg.render_backend = patch.render_backend;
        }
        if patch.pipeline_cache_slot.is_some() {
            cfg.pipeline_cache_slot = patch.pipeline_cache_slot;
        }
        Ok(cfg)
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
