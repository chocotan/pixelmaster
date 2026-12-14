//! Read-only session capabilities, timing snapshots and source metadata.

use crate::*;

impl Session {
    pub fn render_metrics(&self) -> RenderMetricsSnapshot {
        self.metrics_interceptor.snapshot()
    }

    pub fn detailed_timings(&self) -> &DetailedRenderTimings {
        &self.diagnostics.detailed
    }

    pub fn render_timings_snapshot(&self) -> RenderStageTimings {
        self.diagnostics.timings.clone()
    }

    pub fn last_execution_contract(&self) -> &ExecutionContract {
        &self.diagnostics.contract
    }

    /// Preflight the identity and local prerequisites without loading or running a model.
    pub(crate) fn raw_denoise_readiness(&self) -> Result<()> {
        let engine = self.engine.as_deref().context("RAW renderer unavailable")?;
        Self::check_raw_source(&self.config, engine, self.doc.raw_color_meta.is_some())
    }

    pub(super) fn check_raw_source(config: &SdkConfig, engine: &dyn RenderBackend, is_raw: bool) -> Result<()> {
        anyhow::ensure!(cfg!(all(feature = "wgpu-backend", target_os = "linux")),
            "RAW native runtime accounting requires the Linux wgpu backend");
        anyhow::ensure!(is_raw, "RAW native denoise requires a RAW source");
        anyhow::ensure!(config.cache_dir.is_some(), "RAW native denoise requires cacheDir");
        let model = pm_ai::model_paths::resolve_model_file(config.models()?, "rawnind_bayer.onnx");
        anyhow::ensure!(model.is_file(), "RawNIND model is unavailable");
        anyhow::ensure!(engine.backend_identity().backend.starts_with("wgpu-"), "RAW native denoise requires wgpu");
        if config.backend != Backend::Cpu {
            anyhow::ensure!(std::env::var_os("PM_AI_CPU").is_none(), "RAW GPU denoise cannot fall back to PM_AI_CPU");
            anyhow::ensure!(pm_ai::session::render_cuda_device(engine.backend_identity())?.is_some(),
                "RAW GPU denoise requires a verified visible CUDA physical UUID");
        }
        Ok(())
    }

    pub fn capabilities(&self) -> Capabilities {
        let names = [
            "scrfd_2.5g_bnkps.onnx",
            "landmark_2d106.onnx",
            "yolov8n_pose.onnx",
            pm_ai::body_parser::MODEL_FILENAME,
            "face_parsing_segnext22.onnx",
        ];
        Capabilities {
            sdk_version: SDK_VERSION.into(),
            sdk_abi_version: SDK_ABI_VERSION,
            recipe_version: RECIPE_VERSION,
            render_schema_revision: pm_render_contract::RENDER_SCHEMA_REVISION,
            aot_pipeline_revision: pm_render_contract::AOT_PIPELINE_REVISION,
            analysis_revision: pm_ai::analyzer::MODEL_REVISION.into(),
            pixel_format: "rgba8".into(),
            color_space: "srgb".into(),
            export_formats: ["jpg", "png", "tiff", "exr"].map(String::from).into(),
            hdr_export: HdrExportCapabilities {
                pixel_format: "rgba-f32".into(),
                color_space: "linear-rec709-d65".into(),
                reference_white_nits: 100.0,
                alpha_mode: "straight".into(),
                source_decode_pixel_format: "rgba-f16".into(),
                preview: false,
                supported_scopes: vec!["hdr-exr-export".into()],
                limitations: [
                    "HDR must be enabled; HDR preview remains tone-mapped RGBA8 sRGB",
                    "Active float overlays, AI retouch and manual tool composition are unsupported",
                    "Bounded 100MP file export requires wgpu, Linux private spools and sufficient resource budgets",
                ].map(String::from).into(),
            },
            renderer_identity: self.engine.as_ref().map(|engine| engine.backend_identity().clone()),
            render_backends: [
                ("halide", false, vec!["Retired; renderBackend=halide returns an error".into()]),
                ("wgpu", cfg!(feature = "wgpu-backend"), vec![
                    "Requires a compatible GPU at first use".into(),
                    format!("Full-frame pixel-buffer APIs are limited to {}x{} and {} pixels; bounded 100MP file export requires Linux private spools and sufficient resource budgets",
                        pm_render_contract::MAX_PREVIEW_WIDTH, pm_render_contract::MAX_PREVIEW_HEIGHT,
                        pm_render_contract::MAX_PREVIEW_PIXELS),
                ]),
            ].into_iter().map(|(backend, compiled, limitations)| RenderBackendCapability {
                backend: backend.into(),
                compiled,
                supported_scopes: if compiled {
                    ["sdr-preview", "sdr-region", "sdr-export", "hdr-exr-export"].map(String::from).into()
                } else { Vec::new() },
                limitations,
            }).collect(),
            models_configured: self.config.models_dir.is_some(),
            cache_enabled: self.config.cache_dir.is_some(),
            missing_models: names
                .iter()
                .filter(|n| {
                    self.config
                        .models_dir
                        .as_ref()
                        .map(|p| !pm_ai::model_paths::resolve_model_file(p, n).is_file())
                        .unwrap_or(true)
                })
                .map(|n| n.to_string())
                .collect(),
        }
    }
}

/// Build source metadata from the original decode, before DCP or render preparation.
pub(super) fn loaded_photo_info(
    path: &Path,
    decoded: &pm_engine::DecodedImage,
    raw_meta: Option<&pm_engine::dcp::RawColorMeta>,
) -> LoadedPhotoInfo {
    let camera_make = raw_meta.map(|m| m.make.clone()).unwrap_or_default();
    let camera_model = raw_meta
        .map(|m| m.model.clone())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| decoded.exif.camera.clone());
    LoadedPhotoInfo {
        path: path.display().to_string(),
        width: decoded.width,
        height: decoded.height,
        format: decoded.format.clone(),
        camera: decoded.exif.camera.clone(),
        camera_make,
        camera_model,
        is_raw: raw_meta.is_some(),
        lens: decoded.exif.lens.clone(),
        iso: decoded.exif.iso.clone(),
        aperture: decoded.exif.aperture.clone(),
        shutter: decoded.exif.shutter.clone(),
        focal: decoded.exif.focal.clone(),
        exposure_bias: decoded.exif.exposure_bias as f64,
        as_shot_wb: decoded
            .as_shot_wb
            .map(|wb| vec![wb.kelvin as f64, wb.tint as f64]),
        raw_denoise_ready: false,
        raw_denoise_unavailable_reason: Some("RAW runtime identity has not been verified".into()),
        source_sha256: None,
        ai_analysis: None,
    }
}
