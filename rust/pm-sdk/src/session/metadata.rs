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
        Self::check_raw_source_for(
            &self.config,
            engine,
            self.doc.raw_color_meta.is_some(),
            self.doc.path.as_deref(),
        )
    }

    pub(super) fn check_raw_source_for(
        config: &SdkConfig,
        engine: &dyn RenderBackend,
        is_raw: bool,
        path: Option<&Path>,
    ) -> Result<()> {
        anyhow::ensure!(cfg!(all(feature = "wgpu-backend", target_os = "linux")),
            "RAW native runtime accounting requires the Linux wgpu backend");
        anyhow::ensure!(is_raw, "RAW native denoise requires a RAW source");
        anyhow::ensure!(config.cache_dir.is_some(), "RAW native denoise requires cacheDir");
        let is_xtrans = path.is_some_and(pm_engine::raw::is_xtrans_raw);
        let model_key = if is_xtrans { "xtrans_fast" } else { "rawnind_bayer" };
        ModelCatalogSnapshot::capture_runtime()?
            .runtime_path(config.models()?, model_key)
            .with_context(|| format!("{model_key} model is unavailable"))?;
        anyhow::ensure!(engine.backend_identity().backend.starts_with("wgpu-"), "RAW native denoise requires wgpu");
        if config.backend != Backend::Cpu {
            anyhow::ensure!(std::env::var_os("PM_AI_CPU").is_none(), "RAW GPU denoise cannot fall back to PM_AI_CPU");
            anyhow::ensure!(pm_ai::session::render_cuda_device(engine.backend_identity())?.is_some(),
                "RAW GPU denoise requires a verified visible CUDA physical UUID");
        }
        Ok(())
    }

    pub fn capabilities(&self) -> Capabilities {
        let catalog = ModelCatalogSnapshot::capture();
        let missing_models = match catalog {
            Ok(catalog) => catalog
                .required_analysis_models(pm_ai::analyzer::AnalysisScope::Base)
                .filter(|kind| self.config.models_dir.as_ref().is_none_or(|dir| {
                    catalog.runtime_path(dir, kind.id()).is_err()
                }))
                .map(|kind| kind.filename().to_owned())
                .collect(),
            Err(error) => vec![format!("model catalog: {error:#}")],
        };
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
                    "Bounded 100MP file export requires wgpu, verified private spools and sufficient resource budgets",
                ].map(String::from).into(),
            },
            renderer_identity: self.engine.as_ref().map(|engine| engine.backend_identity().clone()),
            render_backends: [
                ("halide", false, vec!["Retired; renderBackend=halide returns an error".into()]),
                ("wgpu", cfg!(feature = "wgpu-backend"), vec![
                    "Requires a compatible GPU at first use".into(),
                    format!("Full-frame pixel-buffer APIs are limited to {}x{} and {} pixels; bounded 100MP file export requires verified private spools and sufficient resource budgets",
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
            missing_models,
        }
    }
}

/// Build source metadata from the original decode, before DCP or render preparation.
pub(super) fn loaded_photo_info(
    path: &Path,
    decoded: &pm_engine::DecodedImage,
    raw_meta: Option<&pm_engine::dcp::RawColorMeta>,
) -> LoadedPhotoInfo {
    let camera_make = raw_meta
        .map(|m| m.make.clone())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            decoded
                .optical
                .as_ref()
                .map(|m| m.camera_make.clone())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_default();
    let camera_model = raw_meta
        .map(|m| m.model.clone())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            decoded
                .optical
                .as_ref()
                .map(|m| m.camera_model.clone())
                .filter(|s| !s.is_empty())
        })
        .unwrap_or_else(|| decoded.exif.camera.clone());
    let is_raw = raw_meta.is_some();
    let optical = decoded.optical.as_ref().map(|meta| {
        use pm_engine::optical::{
            bake_optical_lut, DngEmbeddedCorrection, OpticalBakeRequest, OpticalProfileSource,
            SonyEmbeddedCorrection,
        };
        let embedded_source = if meta
            .sony_embedded
            .as_ref()
            .is_some_and(SonyEmbeddedCorrection::has_any)
        {
            OpticalProfileSource::EmbeddedSony
        } else if meta
            .dng_embedded
            .as_ref()
            .is_some_and(DngEmbeddedCorrection::has_any)
        {
            OpticalProfileSource::EmbeddedDng
        } else {
            OpticalProfileSource::None
        };
        let has_embedded = embedded_source != OpticalProfileSource::None;
        let decoded_size = [decoded.width, decoded.height];
        let auto_summary = bake_optical_lut(
            Some(meta),
            decoded_size,
            &OpticalBakeRequest {
                mode: 1,
                distortion_amount: 100.0,
                tca_amount: 100.0,
                vignette_amount: 100.0,
                auto_crop: true,
                lens_override: None,
            },
        )
        .summary;
        let lensfun_candidate = bake_optical_lut(
            Some(meta),
            decoded_size,
            &OpticalBakeRequest {
                mode: 3,
                distortion_amount: 100.0,
                tca_amount: 100.0,
                vignette_amount: 100.0,
                auto_crop: true,
                lens_override: None,
            },
        )
        .summary;
        let lensfun_summary = (lensfun_candidate.source == OpticalProfileSource::Lensfun)
            .then_some(lensfun_candidate);
        LoadedOpticalInfo {
            has_embedded,
            embedded_source,
            auto_summary,
            lensfun_summary,
            focal_mm: meta.focal_mm,
            aperture: meta.aperture,
            focus_distance_m: meta.focus_distance_m,
        }
    });
    let wb_presets = if is_raw {
        decoded
            .optical
            .as_ref()
            .filter(|meta| {
                meta.cam_xyz
                    .iter()
                    .flat_map(|row| row.iter())
                    .any(|v| v.is_finite() && v.abs() > 1e-6)
            })
            .map(|meta| {
                pm_engine::wb_presets::presets_for_camera(&camera_make, &camera_model)
                    .into_iter()
                    .filter_map(|entry| {
                        let wb = pm_engine::raw::wb_multipliers_to_kelvin_tint(
                            entry.channels,
                            meta.cam_xyz,
                        )?;
                        Some(LoadedWbPreset {
                            name: entry.name,
                            label: entry.label,
                            kelvin: wb.kelvin,
                            tint: wb.tint,
                        })
                    })
                    .collect()
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    let default_dcp_path = if is_raw {
        pm_engine::dcp::find_default_dcp_for_camera(&camera_make, &camera_model).map(|p| p.path)
    } else {
        None
    };
    let sony_sr2 = {
        let summary = pm_engine::sony_sr2::probe_sony_sr2_summary(path);
        (!summary.native_looks.is_empty()).then_some(summary)
    };
    LoadedPhotoInfo {
        path: path.display().to_string(),
        width: decoded.width,
        height: decoded.height,
        format: decoded.format.clone(),
        camera: decoded.exif.camera.clone(),
        camera_make,
        camera_model,
        is_raw,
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
        optical,
        wb_presets,
        default_dcp_path,
        sony_sr2,
    }
}
