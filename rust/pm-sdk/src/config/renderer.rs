use super::SdkConfig;
use anyhow::{bail, Context, Result};
use pm_engine::RenderBackend;
use serde::{Deserialize, Serialize};
use std::env::VarError;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RenderBackendKind {
    #[default]
    Wgpu,
}

fn selection(
    explicit: Option<RenderBackendKind>,
    environment: Result<String, VarError>,
) -> Result<RenderBackendKind> {
    if let Some(kind) = explicit {
        return Ok(kind);
    }
    match environment {
        Err(VarError::NotPresent) => Ok(RenderBackendKind::default()),
        Err(error) => Err(error).context("PM_RENDER_BACKEND must be valid Unicode: wgpu"),
        Ok(value) if value == "wgpu" => Ok(RenderBackendKind::Wgpu),
        Ok(value) => bail!("unsupported PM_RENDER_BACKEND={value:?}, expected wgpu"),
    }
}

impl SdkConfig {
    pub(crate) fn validate_renderer(&self) -> Result<()> {
        selection(self.render_backend, std::env::var("PM_RENDER_BACKEND")).map(|_| ())
    }
    pub(crate) fn spawn(&self) -> Result<(Box<dyn RenderBackend>, String)> {
        self.spawn_renderer(false)
    }

    pub(crate) fn spawn_renderer(&self, analysis_only: bool) -> Result<(Box<dyn RenderBackend>, String)> {
        self.validate_renderer()?;
        #[cfg(feature = "wgpu-backend")]
        {
            let slot = match self.pipeline_cache_slot.unwrap_or_default() {
                super::PipelineCacheSlotKind::Ui => pm_engine::PipelineCacheSlot::Ui,
                super::PipelineCacheSlotKind::Worker => pm_engine::PipelineCacheSlot::Worker,
            };
            let gpu_cache_dir = self
                .cache_dir
                .as_deref()
                .map(|d| d.join("pm-cache").join("gpu"))
                .or_else(pm_engine::default_gpu_cache_dir);
            let backend = if analysis_only || self.pipeline_cache_slot == Some(super::PipelineCacheSlotKind::Ui)
                || (self.models_dir.is_none() && self.retouch_models_dir.is_none())
            {
                pm_engine::WgpuBackend::new_on_demand(slot, gpu_cache_dir)?
            } else {
                pm_engine::WgpuBackend::new_with_cache_slot(slot, gpu_cache_dir)?
            };
            Ok((Box::new(backend), String::new()))
        }
        #[cfg(not(feature = "wgpu-backend"))]
        {
            let _ = analysis_only;
            // The engine still provides the base raster when SDK bounded export is compiled out.
            #[cfg(debug_assertions)]
            if option_env!("PM_TEXTURED_FULL_DIAGNOSTIC") == Some("1") {
                let dir = self.cache_dir.as_ref().context("isolated cache required for Full diagnostic")?;
                let engine = pm_engine::WgpuBackend::new_on_demand(
                    pm_engine::PipelineCacheSlot::Worker, Some(dir.join("gpu-full")),
                )?;
                eprintln!("[pm-sdk] Textured diagnostic SDK Full, engine WGPU raster");
                return Ok((Box::new(engine), String::new()));
            }
            bail!("wgpu rendering requires the SDK wgpu-backend Cargo feature")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn default_and_explicit_selection_use_wgpu() {
        assert_eq!(RenderBackendKind::default(), RenderBackendKind::Wgpu);
        for environment in [Err(VarError::NotPresent), Ok("wgpu".into())] {
            assert_eq!(selection(None, environment).unwrap(), RenderBackendKind::Wgpu);
        }
        assert_eq!(
            selection(Some(RenderBackendKind::Wgpu), Ok("invalid".into())).unwrap(),
            RenderBackendKind::Wgpu
        );
        for invalid in ["", "auto", "vulkan", "WGPU", " wgpu"] {
            assert!(selection(None, Ok(invalid.into())).is_err());
        }
        assert!(selection(None, Err(VarError::NotUnicode("invalid".into()))).is_err());
    }
    #[test]
    fn renderer_json_is_optional_and_rejects_unknown_engines() {
        let old: SdkConfig = serde_json::from_str(r#"{"backend":"cpu"}"#).unwrap();
        assert_eq!(old.render_backend, None);
        let config: SdkConfig = serde_json::from_str(r#"{"renderBackend":"wgpu"}"#).unwrap();
        assert_eq!(config.render_backend, Some(RenderBackendKind::Wgpu));
        assert!(serde_json::from_str::<SdkConfig>(r#"{"renderBackend":"cuda"}"#).is_err());
    }
    #[test]
    #[cfg(not(feature = "wgpu-backend"))]
    fn missing_wgpu_feature_is_an_error_before_worker_or_gpu_creation() {
        let config = SdkConfig {
            render_backend: Some(RenderBackendKind::Wgpu),
            ..Default::default()
        };
        assert!(config.spawn().err().unwrap().to_string().contains("wgpu-backend Cargo feature"));
    }
}
