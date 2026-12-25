use super::{Backend, SdkConfig};
use anyhow::{bail, Context, Result};
use pm_engine::RenderBackend;
use serde::{Deserialize, Serialize};
use std::env::VarError;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RenderBackendKind {
    Halide,
    #[default]
    Wgpu,
}

fn selection(
    explicit: Option<RenderBackendKind>,
    environment: Result<String, VarError>,
) -> Result<RenderBackendKind> {
    let kind = match explicit {
        Some(kind) => kind,
        None => match environment {
            Err(VarError::NotPresent) => RenderBackendKind::Wgpu,
            Err(error) => return Err(error).context("PM_RENDER_BACKEND must be valid Unicode: wgpu"),
            Ok(value) => match value.as_str() {
                "halide" => RenderBackendKind::Halide,
                "wgpu" => RenderBackendKind::Wgpu,
                _ => bail!("PM_RENDER_BACKEND must be wgpu; halide is retired"),
            },
        },
    };
    if kind == RenderBackendKind::Halide {
        bail!("renderBackend=halide is retired; use renderBackend=wgpu (no automatic fallback)");
    }
    Ok(kind)
}

impl SdkConfig {
    pub(crate) fn validate_renderer(&self) -> Result<()> {
        selection(self.render_backend, std::env::var("PM_RENDER_BACKEND"))?;
        if !matches!(self.backend, Backend::Auto | Backend::Cpu) {
            bail!("wgpu requires backend=auto or cpu; cuda, metal and opencl are retired Halide accelerator selections");
        }
        Ok(())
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
    fn default_and_explicit_selection_use_wgpu_and_reject_retired_halide() {
        assert_eq!(RenderBackendKind::default(), RenderBackendKind::Wgpu);
        for environment in [Err(VarError::NotPresent), Ok("wgpu".into())] {
            assert_eq!(selection(None, environment).unwrap(), RenderBackendKind::Wgpu);
        }
        for (explicit, environment) in [
            (None, Ok("halide".into())),
            (Some(RenderBackendKind::Halide), Ok("wgpu".into())),
            (Some(RenderBackendKind::Halide), Err(VarError::NotPresent)),
        ] {
            assert!(selection(explicit, environment).unwrap_err().to_string().contains("retired"));
        }
        for environment in ["invalid", "halide"] {
            assert_eq!(
                selection(Some(RenderBackendKind::Wgpu), Ok(environment.into())).unwrap(),
                RenderBackendKind::Wgpu
            );
        }
        for invalid in ["", "auto", "vulkan", "WGPU", " wgpu"] {
            assert!(selection(None, Ok(invalid.into())).is_err());
        }
        assert!(selection(None, Err(VarError::NotUnicode("invalid".into()))).is_err());
    }
    #[test]
    fn renderer_json_is_optional_and_rejects_unknown_engines() {
        let old: SdkConfig = serde_json::from_str(r#"{"backend":"cpu"}"#).unwrap();
        assert_eq!(old.render_backend, None);
        for (name, expected) in [
            ("halide", RenderBackendKind::Halide),
            ("wgpu", RenderBackendKind::Wgpu),
        ] {
            let config: SdkConfig =
                serde_json::from_str(&format!(r#"{{"renderBackend":"{name}"}}"#)).unwrap();
            assert_eq!(config.render_backend, Some(expected));
        }
        assert!(serde_json::from_str::<SdkConfig>(r#"{"renderBackend":"cuda"}"#).is_err());
    }
    #[test]
    fn wgpu_never_silently_ignores_a_legacy_accelerator_selection() {
        for backend in [Backend::Cuda, Backend::Metal, Backend::Opencl] {
            let config = SdkConfig {
                backend,
                render_backend: Some(RenderBackendKind::Wgpu),
                ..Default::default()
            };
            assert!(config.validate_renderer().unwrap_err().to_string().contains("backend=auto"));
        }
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
