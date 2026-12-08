//! Headless PixelMaster SDK. All frontends share this processing session.
//! One Session owns one current photo and renderer; use separate sessions for
//! independent photos. No GUI toolkit, Electron runtime, or project store needed.
#![allow(clippy::too_many_arguments)]
mod ai_remove;
#[cfg(test)]
mod backend_tests;
mod config;
mod export_file;
mod export_hdr;
#[cfg(feature = "wgpu-backend")]
mod bounded_export;
pub mod liquify;
mod masks;
pub mod overlays;
mod operation;
#[cfg(test)]
mod operation_tests;
mod pipeline;
pub mod repair;
mod retouch;
pub mod runtime;
mod snapshot;
mod session_state;
mod tools;
mod types;
use anyhow::{anyhow, bail, Context, Result};
pub use config::{Backend, RenderBackendKind, SdkConfig};
use pipeline::*;
use runtime::{
    CancelGuardInterceptor, DomainEvent, EventBus, InterceptorChain, RenderContext,
    RenderInterceptor, RenderKind, RenderMetricsSnapshot, RenderOutcome,
    SlowFrameMetricsInterceptor, VramBudgetStrategy,
};
use session_state::{DecodedLruCache, LoadedDocument, ManualToolsState, RendererSyncState};
use pm_ai::{
    analysis_cache::{self, AnalysisCacheKey},
    analyzer::{NativePhotoAnalyzer, PhotoAnalysis},
};
use pm_engine::{
    auto_geometry,
    crop::CropSettings,
    dcp,
    decode::decode_file_with_meta,
    encode_jpeg_turbo,
    point_color::PointColor,
    RenderBackend,
};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::Instant,
};
pub use snapshot::RevisionWitness;
pub use types::*;

pub use operation::{CancellationToken, OperationStamp, SdkCancellation};

#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub operation: String,
    pub stage: String,
    pub fraction: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cancellation_generation: Option<u64>,
}
pub type ProgressHandler = Arc<dyn Fn(Progress) + Send + Sync>;

pub type PhotoAnalysisHandle = Arc<pm_ai::analyzer::PhotoAnalysis>;

/// Pure stateless warp-grid evaluation using an immutable `PhotoAnalysisHandle`.
/// Safe to execute concurrently while `Session` is busy running a settled render.
pub fn compute_warp_grid_for_analysis(
    analysis: &pm_ai::analyzer::PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<(u32, u32, Vec<f32>)> {
    let gw = grid_w.clamp(16, 256);
    let gh = grid_h.clamp(16, 256);
    let data = masks::compute_relative_warp_grid(analysis, base_params, live_params, gw, gh)?;
    Ok((gw, gh, data))
}

pub struct Session {
    config: SdkConfig,
    engine: Option<Box<dyn RenderBackend>>,
    worker_path: String,
    doc: LoadedDocument,
    decoded_cache: DecodedLruCache,
    sync: RendererSyncState,
    tools: ManualToolsState,
    cancel: CancellationToken,
    progress: Option<ProgressHandler>,
    retouch: retouch::RetouchRuntime,
    retouch_revision: AtomicU64,
    interceptors: InterceptorChain,
    metrics_interceptor: Arc<SlowFrameMetricsInterceptor>,
    events: EventBus,
}
impl Session {
    /// Construction is lazy. GPU creation/decoding happens on the first use.
    pub fn new(config: SdkConfig) -> Result<Self> {
        let cancel = CancellationToken::default();
        let metrics_interceptor = Arc::new(SlowFrameMetricsInterceptor::default());
        let mut interceptors = InterceptorChain::new();
        interceptors.push(Arc::new(CancelGuardInterceptor::new(cancel.clone())));
        interceptors.push(metrics_interceptor.clone());
        Ok(Self {
            config: config.normalize()?,
            engine: None,
            worker_path: String::new(),
            doc: LoadedDocument::default(),
            decoded_cache: DecodedLruCache::default(),
            sync: RendererSyncState::default(),
            tools: ManualToolsState::default(),
            cancel,
            progress: None,
            retouch: retouch::RetouchRuntime::default(),
            retouch_revision: AtomicU64::new(0),
            interceptors,
            metrics_interceptor,
            events: EventBus::new(),
        })
    }
    pub fn add_interceptor(&mut self, interceptor: Arc<dyn RenderInterceptor>) {
        self.interceptors.push(interceptor);
    }
    pub fn subscribe_events(&mut self, listener: runtime::events::EventListener) {
        self.events.subscribe(listener);
    }
    pub fn set_vram_strategy(&mut self, strategy: Arc<dyn VramBudgetStrategy>) {
        self.retouch.set_vram_strategy(strategy);
    }
    pub fn render_metrics(&self) -> RenderMetricsSnapshot {
        self.metrics_interceptor.snapshot()
    }
    pub fn config(&self) -> &SdkConfig {
        &self.config
    }
    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancel.clone()
    }
    /// Execute a queued request using the stamp captured before waiting for this Session.
    pub fn with_operation<T>(&mut self, stamp: OperationStamp, op: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let _lease = self.cancel.enter(Some(stamp))?;
        op(self)
    }
    pub fn analysis_snapshot(&self) -> Option<PhotoAnalysisHandle> {
        self.doc.analysis.clone()
    }
    pub fn set_progress_handler(&mut self, handler: Option<ProgressHandler>) {
        self.progress = handler;
    }
    fn notify(&self, operation: &str, stage: &str, fraction: f32) {
        if let Some(handler) = &self.progress {
            handler(Progress {
                operation: operation.into(),
                stage: stage.into(),
                fraction,
                cancellation_generation: Some(self.cancel.operation_stamp().cancellation_generation()),
            })
        }
    }
    fn configure_ai_runtime(&self) -> Result<()> {
        if let Some(path) = &self.config.ort_library {
            pm_ai::session::configure_ort_library(path)?;
        }
        Ok(())
    }
    fn ensure_engine(&mut self) -> Result<&dyn RenderBackend> {
        if self.engine.is_none() {
            let (engine, path) = self.config.spawn()?;
            self.engine = Some(engine);
            self.worker_path = path;
        }
        self.engine.as_deref().context("SDK renderer unavailable")
    }
    pub fn capabilities(&self) -> Capabilities {
        let names = [
            "scrfd_2.5g_bnkps.onnx",
            "landmark_2d106.onnx",
            "yolov8n_pose.onnx",
            "body_parsing_convnext29.onnx",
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
    pub fn probe_backend(&mut self) -> Result<BackendInfo> {
        let _lease = self.cancel.enter(None)?;
        let id = self.ensure_engine()?.backend_identity().clone();
        Ok(BackendInfo {
            backend: id.backend,
            device_name: id.name,
            worker_path: self.worker_path.clone(),
            ptx_target: id.ptx_target,
        })
    }
    pub fn open(&mut self, path: impl AsRef<Path>) -> Result<LoadedPhotoInfo> {
        let _lease = self.cancel.enter(None)?;
        self.notify("open", "decode", 0.0);
        self.cancel.check()?;
        let path = fs::canonicalize(path.as_ref())
            .with_context(|| format!("open {}", path.as_ref().display()))?;
        let before = source_stamp(&path)?;
        let cached = self.decoded_cache.get(&path, before);
        let from_decode_cache = cached.is_some();
        let (decoded, raw_meta) = if let Some(cached) = cached {
            cached
        } else {
            let (fresh_decoded, fresh_meta) = decode_file_with_meta(&path)?;
            if source_stamp(&path)? != before {
                bail!("source changed during decode; reopen the photo");
            }
            let arc = Arc::new(fresh_decoded);
            self.cancel.check()?;
            (arc, fresh_meta)
        };
        self.cancel.check()?;
        let camera_make = raw_meta
            .as_ref()
            .map(|m| m.make.clone())
            .unwrap_or_default();
        let camera_model = raw_meta
            .as_ref()
            .map(|m| m.model.clone())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| decoded.exif.camera.clone());
        let mut info = LoadedPhotoInfo {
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
            ai_analysis: None,
        };
        self.notify("open", "upload", 0.6);
        self.cancel.check()?;
        let cancel = self.cancel.clone();
        let engine = self.ensure_engine()?;
        if engine.renderer_state()? == pm_render_contract::RendererState::Unavailable {
            engine.explicit_retry_renderer()?;
        }
        cancel.check()?;
        engine.load_source(&decoded)?;
        if !from_decode_cache {
            self.decoded_cache.insert(path.clone(), before, decoded.clone(), raw_meta.clone());
        }
        let (src_w, src_h) = (decoded.width, decoded.height);
        let prev_doc = self
            .doc
            .path
            .take()
            .zip(self.doc.source_stamp.take());
        self.retouch.switch_photo(prev_doc, &path, before);
        self.doc.path = Some(path);
        self.doc.decoded = Some(decoded.clone());
        self.doc.source_stamp = Some(before);
        self.doc.raw_color_meta = raw_meta;
        self.doc.analysis = None;
        self.doc.analysis_payload_key = None;
        self.tools.reset_for_source(src_w, src_h);
        self.sync.reset_for_photo();
        #[cfg(feature = "wgpu-backend")]
        self.sync.raw_owned.source_loaded(decoded);
        if let (Some(cache), Some(models), Some(path)) = (
            &self.config.cache_dir,
            &self.config.models_dir,
            &self.doc.path,
        ) {
            if let Some(key) = AnalysisCacheKey::for_photo(path, models) {
                if let Some(analysis) = analysis_cache::read_in(&key, cache) {
                    let summary = analysis_summary(&analysis, true);
                    match install_analysis(self, Arc::new(analysis)) {
                        Ok(()) => info.ai_analysis = Some(summary),
                        Err(error) => {
                            self.doc.analysis = None;
                            self.doc.analysis_payload_key = None;
                            return Err(error.context("restore cached analysis sidecars"));
                        }
                    }
                }
            }
        }
        self.notify("open", "ready", 1.0);
        if let Some(p) = self.doc.path.clone() {
            self.events.emit(DomainEvent::PhotoOpened {
                path: p,
                width: info.width,
                height: info.height,
                is_raw: info.is_raw,
            });
        }
        Ok(info)
    }
    pub fn analyze(&mut self, force: bool) -> Result<AnalysisSummary> {
        let _lease = self.cancel.enter(None)?;
        let path = self.doc.path.clone().context("no photo loaded")?;
        let stamp = source_stamp(&path)?;
        if Some(stamp) != self.doc.source_stamp {
            bail!("source changed since open; reopen before analysis");
        }
        let models = self.config.models()?.to_path_buf();
        let key = AnalysisCacheKey::for_photo(&path, &models);
        self.notify("analyze", "cache", 0.0);
        let cached = if force {
            None
        } else {
            key.as_ref().and_then(|k| {
                self.config
                    .cache_dir
                    .as_ref()
                    .and_then(|root| analysis_cache::read_in(k, root))
            })
        };
        let from_cache = cached.is_some();
        let analysis = if let Some(analysis) = cached {
            analysis
        } else {
            self.configure_ai_runtime()?;
            self.notify("analyze", "inference", 0.15);
            self.cancel.check()?;
            let decoded = self
                .doc.decoded
                .as_ref()
                .context("no decoded photo loaded")?;
            let fresh = (if self.config.backend == Backend::Cpu {
                NativePhotoAnalyzer::new_cpu(&models)
            } else {
                NativePhotoAnalyzer::new(&models)
            })
            .analyze(decoded)?;
            self.cancel.check()?;
            if source_stamp(&path)? != stamp || key != AnalysisCacheKey::for_photo(&path, &models) {
                bail!("source or models changed during analysis; reopen and retry");
            }
            fresh
        };
        self.cancel.check()?;
        self.notify("analyze", "upload", 0.9);
        self.cancel.check()?;
        let summary = analysis_summary(&analysis, from_cache);
        let analysis = Arc::new(analysis);
        install_analysis(self, analysis.clone())?;
        if !from_cache {
            if let (Some(key), Some(root)) = (&key, &self.config.cache_dir) {
                analysis_cache::write_in(key, &analysis, root);
            }
        }
        self.notify("analyze", "ready", 1.0);
        Ok(summary)
    }
    pub fn set_dcp_profile(&mut self, path: Option<&Path>, amount: f32) -> Result<bool> {
        let _lease = self.cancel.enter(None)?;
        apply_dcp_to_session(
            self,
            path.map(|p| p.to_str().context("DCP path must be UTF-8"))
                .transpose()?,
            amount,
        )
    }
    pub fn selected_dcp_profile(&self) -> Option<PathBuf> {
        self.sync.active_dcp_key.as_ref().map(|(p, _)| PathBuf::from(p))
    }
    fn prepare_recipe(&mut self, recipe: &Recipe, neutral: bool) -> Result<AdjustParams> {
        self.cancel.check()?;
        recipe.validate()?;
        if self.doc.path.is_none() {
            bail!("no photo loaded");
        }
        self.set_dcp_profile(
            recipe.dcp_profile_path.as_deref(),
            recipe.params.profile_amount,
        )?;
        let curves = if neutral {
            Recipe::default().curves
        } else {
            recipe.curves.clone()
        };
        let local = if neutral {
            HashMap::new()
        } else {
            recipe.local_curves.clone()
        };
        apply_curves_if_changed(self, &curves, &local)?;
        let params = if neutral {
            AdjustParams {
                crop: recipe.params.crop,
                rotate: recipe.params.rotate,
                zoom: recipe.params.zoom,
                ..AdjustParams::default()
            }
        } else {
            recipe.params
        };
        let retouch_dir = self.config.retouch_models_dir.as_deref();
        if retouch::features_enabled_with_dir(&params, retouch_dir) {
            retouch::validate_feature_geometry(&params)?;
            if self.doc.analysis.is_none() {
                self.analyze(false)?;
            }
        } else if !neutral
            && retouch::enabled_with_dir(&params, retouch_dir)
            && self.doc.analysis.is_none()
            && self.config.models_dir.is_some()
        {
            let _ = self.analyze(false);
        }
        self.cancel.check()?;
        if let Some(analysis) = self.doc.analysis.clone() {
            let face_changed = (params.active_face - self.sync.last_active_face).abs() > 0.1;
            let sig = geometry_sig(&params);
            let engine = self.engine.as_deref().context("renderer unavailable")?;
            if face_changed {
                if let Some((w, h, mask)) =
                    masks::build_portrait_mask_rgba(&analysis, params.active_face)
                {
                    engine.set_selected_face_mask_rgba(w, h, &mask, params.active_face)?;
                }
            }
            if sig != self.sync.last_geometry_sig {
                masks::upload_geometry_anchors(engine, &analysis, &params)?;
                self.sync.last_geometry_sig = sig;
            }
            self.sync.last_active_face = params.active_face;
        }
        ensure_denoise_prepared(self, &params)?;
        Ok(params)
    }
    pub fn render_preview(
        &mut self,
        recipe: &Recipe,
        options: PreviewOptions,
    ) -> Result<RenderedFrame> {
        self.render_preview_with_mode(recipe, options, false)
    }
    pub fn render_preview_with_mode(
        &mut self,
        recipe: &Recipe,
        options: PreviewOptions,
        interactive: bool,
    ) -> Result<RenderedFrame> {
        let _lease = self.cancel.enter(None)?;
        let render_started = Instant::now();
        let retouch_active = !options.neutral_compare
            && retouch::enabled_with_dir(&recipe.params, self.config.retouch_models_dir.as_deref());
        let ctx = RenderContext {
            kind: RenderKind::Preview,
            requested_width: options.max_width,
            requested_height: options.max_height,
            interactive,
            neutral: options.neutral_compare,
            retouch_active,
        };
        self.interceptors.run_before(&ctx)?;
        let res = self.render_preview_with_mode_inner(recipe, options, interactive);
        match &res {
            Ok(frame) => {
                let total_ms = render_started.elapsed().as_secs_f64() * 1000.0;
                let outcome = RenderOutcome {
                    width: frame.width,
                    height: frame.height,
                    gpu_ms: frame.gpu_ms,
                    total_ms,
                };
                self.interceptors.run_after(&ctx, &outcome);
                self.events.emit(DomainEvent::RenderCompleted {
                    kind: RenderKind::Preview,
                    width: frame.width,
                    height: frame.height,
                    gpu_ms: frame.gpu_ms,
                    total_ms,
                });
            }
            Err(err) => self.interceptors.run_error(&ctx, err),
        }
        res
    }
    fn render_preview_with_mode_inner(
        &mut self,
        recipe: &Recipe,
        options: PreviewOptions,
        interactive: bool,
    ) -> Result<RenderedFrame> {
        self.notify("render", "prepare", 0.0);
        let params = self.prepare_recipe(recipe, options.neutral_compare)?;
        let (out_w, out_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&backend_params(self, &retouch::native_params(
                &params, self.config.retouch_models_dir.as_deref(),
            )))?;
        let (max_width, max_height) = (options.max_width, options.max_height);
        let full = retouch::full_preview(out_w, out_h, options);
        let cache_key = if !options.neutral_compare && !interactive {
            let recipe_key = serde_json::to_string(recipe).unwrap_or_default();
            Some(format!(
                "{}:{}:{}:{}:{}:{}:{}:{:?}",
                self.doc.path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                self.retouch_revision.load(Ordering::Acquire),
                self.doc.analysis.is_some() as u8,
                out_w,
                out_h,
                max_width,
                max_height,
                (&self.sync.active_dcp_key, recipe_key),
            ))
        } else {
            None
        };
        let mut pending_cache = None;
        let mut frame = if let (Some(key), Some((ck, cw, ch, cbuf))) =
            (cache_key.as_deref(), self.sync.base_preview_cache.as_ref())
        {
            if ck == key {
                pm_engine::Frame {
                    width: *cw,
                    height: *ch,
                    rgba: cbuf.clone(),
                    gpu_ms: 0.0,
                    mip: 0,
                }
            } else {
                let rendered = self.render_base_preview_frame(
                    recipe, &params, options, out_w, out_h, full, interactive,
                )?;
                pending_cache = Some((
                    key.to_string(),
                    rendered.width,
                    rendered.height,
                    rendered.rgba.clone(),
                ));
                rendered
            }
        } else {
            let rendered = self.render_base_preview_frame(
                recipe, &params, options, out_w, out_h, full, interactive,
            )?;
            if let Some(key) = cache_key {
                pending_cache = Some((
                    key,
                    rendered.width,
                    rendered.height,
                    rendered.rgba.clone(),
                ));
            }
            rendered
        };
        if !options.neutral_compare {
            overlays::apply_frame_overlays(
                &mut frame.rgba,
                frame.width,
                frame.height,
                0,
                0,
                out_w,
                out_h,
                out_w,
                out_h,
                self.doc.analysis.as_deref(),
                &params,
            );
        }
        if !options.neutral_compare && self.tools.is_active() {
            let t_manual = Instant::now();
            self.tools
                .apply_full(&mut frame.rgba, frame.width, frame.height, !interactive);
            frame.gpu_ms += t_manual.elapsed().as_secs_f64() * 1000.0;
        }
        self.cancel.check()?;
        let (histogram_r, histogram_g, histogram_b, histogram_luma) =
            masks::histogram_rgba_bins(&frame.rgba, frame.width, frame.height);
        self.cancel.check()?;
        if let Some(cache) = pending_cache { self.sync.base_preview_cache = Some(cache); }
        self.notify("render", "ready", 1.0);
        Ok(RenderedFrame {
            width: frame.width,
            height: frame.height,
            rgba: frame.rgba,
            gpu_ms: frame.gpu_ms,
            histogram_r,
            histogram_g,
            histogram_b,
            histogram_luma,
        })
    }
    pub fn render_region(
        &mut self,
        recipe: &Recipe,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        neutral: bool,
    ) -> Result<RegionFrame> {
        self.render_region_with_mode(recipe, origin_x, origin_y, width, height, neutral, false)
    }
    pub fn render_region_with_mode(
        &mut self,
        recipe: &Recipe,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        neutral: bool,
        interactive: bool,
    ) -> Result<RegionFrame> {
        let _lease = self.cancel.enter(None)?;
        let render_started = Instant::now();
        let retouch_active = !neutral
            && retouch::enabled_with_dir(&recipe.params, self.config.retouch_models_dir.as_deref());
        let ctx = RenderContext {
            kind: RenderKind::Region,
            requested_width: width,
            requested_height: height,
            interactive,
            neutral,
            retouch_active,
        };
        self.interceptors.run_before(&ctx)?;
        let res = self.render_region_with_mode_inner(
            recipe, origin_x, origin_y, width, height, neutral, interactive, true,
        );
        match &res {
            Ok(frame) => {
                let total_ms = render_started.elapsed().as_secs_f64() * 1000.0;
                let outcome = RenderOutcome {
                    width: frame.width,
                    height: frame.height,
                    gpu_ms: frame.gpu_ms,
                    total_ms,
                };
                self.interceptors.run_after(&ctx, &outcome);
                self.events.emit(DomainEvent::RenderCompleted {
                    kind: RenderKind::Region,
                    width: frame.width,
                    height: frame.height,
                    gpu_ms: frame.gpu_ms,
                    total_ms,
                });
            }
            Err(err) => self.interceptors.run_error(&ctx, err),
        }
        res
    }
    fn render_region_with_mode_inner(
        &mut self,
        recipe: &Recipe,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        neutral: bool,
        interactive: bool,
        manual: bool,
    ) -> Result<RegionFrame> {
        let params = self.prepare_recipe(recipe, neutral)?;
        let (full_width, full_height) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&backend_params(self, &retouch::native_params(
                &params, self.config.retouch_models_dir.as_deref(),
            )))?;
        let ox = origin_x.min(full_width.saturating_sub(1));
        let oy = origin_y.min(full_height.saturating_sub(1));
        let retouch_mode = !neutral
            && retouch::enabled_with_dir(&params, self.config.retouch_models_dir.as_deref());
        let cap_w = if retouch_mode { retouch::REGION_EDGE } else { pm_render_contract::MAX_PREVIEW_WIDTH };
        let cap_h = if retouch_mode { retouch::REGION_EDGE } else { pm_render_contract::MAX_PREVIEW_HEIGHT };
        let max_w = (full_width - ox).min(cap_w);
        let max_h = (full_height - oy).min(cap_h);
        let mut w = width.clamp(1, max_w);
        let mut h = height.clamp(1, max_h);
        if u64::from(w) * u64::from(h) > pm_render_contract::MAX_PREVIEW_PIXELS {
            let scale =
                (pm_render_contract::MAX_PREVIEW_PIXELS as f64 / (w as f64 * h as f64)).sqrt();
            w = ((w as f64 * scale).floor() as u32).clamp(1, max_w);
            h = ((h as f64 * scale).floor() as u32).clamp(1, max_h);
        }
        let (pad_l, pad_t, pad_r, pad_b) = if !neutral && manual {
            self.tools
                .padding_for_region(ox, oy, w, h, full_width, full_height, cap_w, cap_h)
        } else {
            (0, 0, 0, 0)
        };
        let fetch_ox = ox - pad_l;
        let fetch_oy = oy - pad_t;
        let fetch_x1 = (ox + w + pad_r).min(full_width);
        let fetch_y1 = (oy + h + pad_b).min(full_height);
        let fetch_w = (fetch_x1 - fetch_ox).clamp(1, cap_w);
        let fetch_h = (fetch_y1 - fetch_oy).clamp(1, cap_h);
        let padded = fetch_ox != ox || fetch_oy != oy || fetch_w != w || fetch_h != h;

        let mut frame = if retouch_mode && !neutral {
            self.render_retouch_models_with_mode(
                recipe,
                &params,
                retouch::View::Region {
                    x: fetch_ox,
                    y: fetch_oy,
                    width: fetch_w,
                    height: fetch_h,
                },
                interactive,
            )?
        } else {
            let native_p = retouch::native_params(&params, self.config.retouch_models_dir.as_deref());
            let hp = backend_params(self, &masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &native_p,
            ));
            run_with_renderer_retry(self, &hp, |engine| {
                engine.render_region_rgba(fetch_ox, fetch_oy, fetch_w, fetch_h, &hp)
            })?
        };
        if !neutral {
            overlays::apply_frame_overlays(
                &mut frame.rgba,
                frame.width,
                frame.height,
                fetch_ox,
                fetch_oy,
                fetch_w,
                fetch_h,
                full_width,
                full_height,
                self.doc.analysis.as_deref(),
                &params,
            );
            if manual {
                self.tools.apply_region(
                    &mut frame.rgba,
                    frame.width,
                    frame.height,
                    fetch_ox,
                    fetch_oy,
                    full_width,
                    full_height,
                    !interactive,
                );
            }
        }
        if padded && frame.width >= w && frame.height >= h {
            let rel_x = (ox - fetch_ox).min(frame.width - w) as usize;
            let rel_y = (oy - fetch_oy).min(frame.height - h) as usize;
            let src_w = frame.width as usize;
            let dst_w = w as usize;
            let dst_h = h as usize;
            let mut cropped = vec![0u8; dst_w * dst_h * 4];
            for row in 0..dst_h {
                let s0 = ((rel_y + row) * src_w + rel_x) * 4;
                let d0 = row * dst_w * 4;
                cropped[d0..d0 + dst_w * 4].copy_from_slice(&frame.rgba[s0..s0 + dst_w * 4]);
            }
            frame.rgba = cropped;
            frame.width = w;
            frame.height = h;
        }
        self.cancel.check()?;
        Ok(RegionFrame {
            origin_x: ox,
            origin_y: oy,
            width: frame.width,
            height: frame.height,
            full_width,
            full_height,
            rgba: frame.rgba,
            gpu_ms: frame.gpu_ms,
        })
    }
    /// Compute a compact `grid_w x grid_h` relative UV displacement field (`[du, dv]` f32 pairs)
    /// from `base_params` to `live_params` so WebGL2 can smoothly warp an already-retouched
    /// preview texture at 120 FPS while dragging face/body liquify sliders.
    pub fn compute_warp_grid(
        &self,
        base_params: &AdjustParams,
        live_params: &AdjustParams,
        grid_w: u32,
        grid_h: u32,
    ) -> Result<Option<(u32, u32, Vec<f32>)>> {
        let Some(analysis) = self.doc.analysis.as_deref() else {
            return Ok(None);
        };
        let gw = grid_w.clamp(16, 256);
        let gh = grid_h.clamp(16, 256);
        let data = masks::compute_relative_warp_grid(analysis, base_params, live_params, gw, gh)?;
        Ok(Some((gw, gh, data)))
    }
    pub fn export(&mut self, recipe: &Recipe, options: ExportOptions) -> Result<ExportResult> {
        let _lease = self.cancel.enter(None)?;
        recipe.validate()?;
        self.cancel.check()?;
        let format = options.format.to_ascii_lowercase();
        if !["jpg", "jpeg", "png", "tiff", "tif", "exr"].contains(&format.as_str()) {
            bail!("unsupported export format: {format}");
        }
        if options.path.as_os_str().is_empty() {
            bail!("export path is empty");
        }
        if let (Some(source), Ok(destination)) =
            (&self.doc.path, fs::canonicalize(&options.path))
        {
            if *source == destination {
                bail!("export cannot overwrite the source photograph");
            }
        }
        if format == "exr" {
            return self.export_hdr(recipe, options);
        }
        let started = Instant::now();
        self.notify("export", "prepare", 0.05);
        self.set_dcp_profile(
            recipe.dcp_profile_path.as_deref(),
            recipe.params.profile_amount,
        )?;
        let params = self.prepare_recipe(recipe, false)?;
        self.cancel.check()?;
        #[cfg(feature = "wgpu-backend")]
        if self.uses_bounded_export() {
            let hp = masks::strip_halide_vertical_stretch_if_pose(self.doc.analysis.as_deref(), &params);
            return self.export_bounded(recipe, &hp, options, started);
        }
        self.notify("export", "render", 0.3);
        let mut frame = if retouch::enabled_with_dir(&params, self.config.retouch_models_dir.as_deref()) {
            self.render_retouch_models(recipe, &params, retouch::View::Full)?
        } else {
            let native_p = retouch::native_params(&params, self.config.retouch_models_dir.as_deref());
            let hp = backend_params(self, &masks::strip_halide_vertical_stretch_if_pose(
                self.doc.analysis.as_deref(),
                &native_p,
            ));
            run_with_renderer_retry(self, &hp, |engine| engine.export_rgba(&hp))?
        };
        self.cancel.check()?;
        self.notify("export", "finish", 0.8);
        self.cancel.check()?;
        overlays::apply_frame_overlays(
            &mut frame.rgba,
            frame.width,
            frame.height,
            0,
            0,
            frame.width,
            frame.height,
            frame.width,
            frame.height,
            self.doc.analysis.as_deref(),
            &params,
        );
        self.tools
            .apply_full(&mut frame.rgba, frame.width, frame.height, true);
        self.cancel.check()?;
        self.notify("export", "encode", 0.9);
        self.cancel.check()?;
        let bytes = if format == "jpg" || format == "jpeg" {
            encode_jpeg_turbo(&frame, options.quality.clamp(1, 100) as i32)?.0
        } else {
            let image = image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba)
                .context("export frame extent mismatch")?;
            let mut cursor = std::io::Cursor::new(Vec::new());
            image.write_to(
                &mut cursor,
                if format == "png" {
                    image::ImageFormat::Png
                } else {
                    image::ImageFormat::Tiff
                },
            )?;
            cursor.into_inner()
        };
        self.cancel.check()?;
        let operation = self.cancel.operation_stamp();
        export_file::write(&options.path, &bytes, |temporary| {
            self.cancel.with_current_operation_commit(&operation, || export_file::persist(&options.path, temporary))
        })?;
        self.notify("export", "ready", 1.0);
        Ok(ExportResult {
            out_path: options.path.display().to_string(),
            width: frame.width,
            height: frame.height,
            ms: started.elapsed().as_secs_f64() * 1000.0,
            bytes_written: bytes.len() as u64,
            hdr_color_metadata: None,
        })
    }
    /// Release native resources promptly; the session can subsequently open a photo again.
    pub fn close(&mut self) {
        self.engine = None;
        self.doc.clear();
        self.decoded_cache.clear();
        self.sync.reset_all();
        self.tools.reset_all();
        self.retouch = retouch::RetouchRuntime::default();
    }
}
fn source_stamp(path: &Path) -> Result<(u64, std::time::SystemTime)> {
    let m = fs::metadata(path)?;
    Ok((m.len(), m.modified()?))
}
