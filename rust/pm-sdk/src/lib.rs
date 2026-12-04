//! Headless PixelMaster SDK. All frontends share this processing session.
//! One Session owns one current photo and worker; use separate sessions for
//! independent photos. No GUI toolkit, Electron runtime, or project store needed.
#![allow(clippy::too_many_arguments)]
mod ai_remove;
mod config;
pub mod liquify;
mod masks;
mod pipeline;
pub mod repair;
mod retouch;
mod tools;
mod types;
use anyhow::{anyhow, bail, Context, Result};
pub use config::{Backend, SdkConfig};
use pipeline::*;
use pm_ai::{
    analysis_cache::{self, AnalysisCacheKey},
    analyzer::{NativePhotoAnalyzer, PhotoAnalysis},
};
use pm_engine::{
    auto_geometry,
    crop::CropSettings,
    dcp::{self, DcpProfile, RawColorMeta},
    decode::decode_file_with_meta,
    encode_jpeg_turbo,
    point_color::PointColor,
    ProductHalideEngine,
};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
    },
    time::Instant,
};
pub use types::*;

#[derive(Clone, Default)]
pub struct CancellationToken(Arc<AtomicBool>);
impl CancellationToken {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    pub fn reset(&self) {
        self.0.store(false, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
    fn check(&self) -> Result<()> {
        if self.is_cancelled() {
            bail!("SDK operation cancelled")
        }
        Ok(())
    }
}
#[derive(Debug, Clone, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Progress {
    pub operation: String,
    pub stage: String,
    pub fraction: f32,
}
pub type ProgressHandler = Arc<dyn Fn(Progress) + Send + Sync>;

pub struct Session {
    config: SdkConfig,
    engine: Option<ProductHalideEngine>,
    worker_path: String,
    current_path: Option<PathBuf>,
    current_decoded: Option<Arc<pm_engine::DecodedImage>>,
    source_stamp: Option<(u64, std::time::SystemTime)>,
    raw_color_meta: Option<RawColorMeta>,
    active_dcp_key: Option<(String, i32)>,
    dcp_cache: HashMap<String, Arc<DcpProfile>>,
    analysis: Option<Arc<PhotoAnalysis>>,
    last_active_face: f32,
    last_geometry_sig: Vec<f32>,
    last_curves_sig: String,
    denoise_ready: Option<(u64, u64)>,
    last_local_curve_keys: Vec<u8>,
    cancel: CancellationToken,
    progress: Option<ProgressHandler>,
    retouch: retouch::RetouchRuntime,
    retouch_revision: AtomicU64,
    liquify: liquify::LiquifyState,
    repair: repair::RepairState,
    ai_remove: ai_remove::AiRemoveRuntime,
    base_preview_cache: Option<(String, u32, u32, Vec<u8>)>,
}
impl Session {
    /// Construction is lazy. Worker probing/decoding happens on the first use.
    pub fn new(config: SdkConfig) -> Result<Self> {
        Ok(Self {
            config: config.normalize()?,
            engine: None,
            worker_path: String::new(),
            current_path: None,
            current_decoded: None,
            source_stamp: None,
            raw_color_meta: None,
            active_dcp_key: None,
            dcp_cache: HashMap::new(),
            analysis: None,
            last_active_face: -2.0,
            last_geometry_sig: Vec::new(),
            last_curves_sig: String::new(),
            denoise_ready: None,
            last_local_curve_keys: Vec::new(),
            cancel: CancellationToken::default(),
            progress: None,
            retouch: retouch::RetouchRuntime::default(),
            retouch_revision: AtomicU64::new(0),
            liquify: liquify::LiquifyState::default(),
            repair: repair::RepairState::default(),
            ai_remove: ai_remove::AiRemoveRuntime::default(),
            base_preview_cache: None,
        })
    }
    pub fn config(&self) -> &SdkConfig {
        &self.config
    }
    pub fn cancellation_token(&self) -> CancellationToken {
        self.cancel.clone()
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
            })
        }
    }
    fn configure_ai_runtime(&self) -> Result<()> {
        if let Some(path) = &self.config.ort_library {
            pm_ai::session::configure_ort_library(path)?;
        }
        Ok(())
    }
    fn ensure_engine(&mut self) -> Result<&ProductHalideEngine> {
        if self.engine.is_none() {
            let (engine, path) = self.config.spawn()?;
            self.engine = Some(engine);
            self.worker_path = path;
        }
        self.engine.as_ref().context("SDK renderer unavailable")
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
        self.cancel.check()?;
        let id = self.ensure_engine()?.backend_identity().clone();
        Ok(BackendInfo {
            backend: id.backend,
            device_name: id.name,
            worker_path: self.worker_path.clone(),
            ptx_target: id.ptx_target,
        })
    }
    pub fn open(&mut self, path: impl AsRef<Path>) -> Result<LoadedPhotoInfo> {
        self.cancel.check()?;
        self.notify("open", "decode", 0.0);
        let path = fs::canonicalize(path.as_ref())
            .with_context(|| format!("open {}", path.as_ref().display()))?;
        let before = source_stamp(&path)?;
        let (decoded, raw_meta) = decode_file_with_meta(&path)?;
        if source_stamp(&path)? != before {
            bail!("source changed during decode; reopen the photo");
        }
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
        let engine = self.ensure_engine()?;
        if engine.renderer_state()? == pm_render_contract::RendererState::Unavailable {
            engine.explicit_retry_renderer()?;
        }
        engine.load_source(&decoded)?;
        let (src_w, src_h) = (decoded.width, decoded.height);
        self.current_path = Some(path);
        self.current_decoded = Some(Arc::new(decoded));
        self.source_stamp = Some(before);
        self.raw_color_meta = raw_meta;
        self.active_dcp_key = None;
        self.analysis = None;
        self.retouch.clear();
        self.liquify.reset_for_source(src_w, src_h);
        self.repair.reset();
        self.ai_remove.reset_photo();
        self.base_preview_cache = None;
        self.last_active_face = -2.0;
        self.last_geometry_sig.clear();
        self.last_curves_sig.clear();
        self.last_local_curve_keys.clear();
        self.denoise_ready = None;
        if let (Some(cache), Some(models), Some(path)) = (
            &self.config.cache_dir,
            &self.config.models_dir,
            &self.current_path,
        ) {
            if let Some(key) = AnalysisCacheKey::for_photo(path, models) {
                if let Some(analysis) = analysis_cache::read_in(&key, cache) {
                    let summary = analysis_summary(&analysis, true);
                    match install_analysis(self, Arc::new(analysis)) {
                        Ok(()) => info.ai_analysis = Some(summary),
                        Err(error) => {
                            self.analysis = None;
                            return Err(error.context("restore cached analysis sidecars"));
                        }
                    }
                }
            }
        }
        self.notify("open", "ready", 1.0);
        Ok(info)
    }
    pub fn analyze(&mut self, force: bool) -> Result<AnalysisSummary> {
        self.cancel.check()?;
        let path = self.current_path.clone().context("no photo loaded")?;
        let stamp = source_stamp(&path)?;
        if Some(stamp) != self.source_stamp {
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
            let decoded = self
                .current_decoded
                .as_ref()
                .context("no decoded photo loaded")?;
            let fresh = NativePhotoAnalyzer::new(&models).analyze(decoded)?;
            self.cancel.check()?;
            if source_stamp(&path)? != stamp || key != AnalysisCacheKey::for_photo(&path, &models) {
                bail!("source or models changed during analysis; reopen and retry");
            }
            if let (Some(key), Some(root)) = (&key, &self.config.cache_dir) {
                analysis_cache::write_in(key, &fresh, root);
            }
            fresh
        };
        self.cancel.check()?;
        self.notify("analyze", "upload", 0.9);
        let summary = analysis_summary(&analysis, from_cache);
        install_analysis(self, Arc::new(analysis))?;
        self.notify("analyze", "ready", 1.0);
        Ok(summary)
    }
    pub fn set_dcp_profile(&mut self, path: Option<&Path>, amount: f32) -> Result<bool> {
        self.cancel.check()?;
        apply_dcp_to_session(
            self,
            path.map(|p| p.to_str().context("DCP path must be UTF-8"))
                .transpose()?,
            amount,
        )
    }
    pub fn selected_dcp_profile(&self) -> Option<PathBuf> {
        self.active_dcp_key.as_ref().map(|(p, _)| PathBuf::from(p))
    }
    fn prepare_recipe(&mut self, recipe: &Recipe, neutral: bool) -> Result<AdjustParams> {
        self.cancel.check()?;
        recipe.validate()?;
        if self.current_path.is_none() {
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
            if self.analysis.is_none() {
                self.analyze(false)?;
            }
        } else if !neutral
            && retouch::enabled_with_dir(&params, retouch_dir)
            && self.analysis.is_none()
            && self.config.models_dir.is_some()
        {
            let _ = self.analyze(false);
        }
        if let Some(analysis) = self.analysis.clone() {
            let face_changed = (params.active_face - self.last_active_face).abs() > 0.1;
            let sig = geometry_sig(&params);
            let engine = self.engine.as_ref().context("renderer unavailable")?;
            if face_changed {
                if let Some((w, h, mask)) =
                    masks::build_portrait_mask_rgba(&analysis, params.active_face)
                {
                    engine.set_face_mask_rgba(w, h, &mask)?;
                }
            }
            if sig != self.last_geometry_sig {
                masks::upload_geometry_anchors(engine, &analysis, &params)?;
                self.last_geometry_sig = sig;
            }
            self.last_active_face = params.active_face;
        }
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
        self.notify("render", "prepare", 0.0);
        let params = self.prepare_recipe(recipe, options.neutral_compare)?;
        let (out_w, out_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&params)?;
        let (max_width, max_height) = (options.max_width, options.max_height);
        let full = retouch::full_preview(out_w, out_h, options);
        let cache_key = if !options.neutral_compare {
            let recipe_key = serde_json::to_string(recipe).unwrap_or_default();
            Some(format!(
                "{}:{}:{}:{}:{}:{}:{}:{:?}",
                self.current_path
                    .as_ref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_default(),
                self.retouch_revision.load(Ordering::Acquire),
                self.analysis.is_some() as u8,
                out_w,
                out_h,
                max_width,
                max_height,
                (&self.active_dcp_key, recipe_key),
            ))
        } else {
            None
        };
        let mut frame = if let (Some(key), Some((ck, cw, ch, cbuf))) =
            (cache_key.as_deref(), self.base_preview_cache.as_ref())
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
                self.base_preview_cache = Some((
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
                self.base_preview_cache = Some((
                    key,
                    rendered.width,
                    rendered.height,
                    rendered.rgba.clone(),
                ));
            }
            rendered
        };
        if !options.neutral_compare {
            let t_manual = Instant::now();
            if self.repair.is_active() {
                self.repair
                    .apply_full(&mut frame.rgba, frame.width, frame.height);
            }
            if self.liquify.is_active() {
                frame.rgba = self.liquify.warp_rgba_full(
                    &frame.rgba,
                    frame.width,
                    frame.height,
                    !interactive,
                );
            }
            if self.repair.is_active() || self.liquify.is_active() {
                frame.gpu_ms += t_manual.elapsed().as_secs_f64() * 1000.0;
            }
        }
        self.cancel.check()?;
        let (histogram_r, histogram_g, histogram_b, histogram_luma) =
            masks::histogram_rgba_bins(&frame.rgba, frame.width, frame.height);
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
        let params = self.prepare_recipe(recipe, neutral)?;
        let (full_width, full_height) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&params)?;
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
        // Pad the fetched region by BOTH manual repair source reach (asymmetric) AND manual
        // liquify displacement (symmetric) so 100% zoom tiles sample across tile boundaries
        // seamlessly without edge clamping artifacts.
        let (mut pad_l, mut pad_t, mut pad_r, mut pad_b) = (0u32, 0u32, 0u32, 0u32);
        if !neutral && self.repair.is_active() {
            let (rl, rt, rr, rb) =
                self.repair
                    .padding_for_region(ox, oy, w, h, full_width, full_height);
            pad_l = pad_l.max(rl.min(384));
            pad_t = pad_t.max(rt.min(384));
            pad_r = pad_r.max(rr.min(384));
            pad_b = pad_b.max(rb.min(384));
        }
        if !neutral && self.liquify.is_active() {
            let (max_du, max_dv) = self.liquify.max_displacement_uv();
            if max_du > 1e-6 || max_dv > 1e-6 {
                let px = ((max_du * full_width as f32).ceil() as u32 + 4).min(192);
                let py = ((max_dv * full_height as f32).ceil() as u32 + 4).min(192);
                pad_l = pad_l.max(px);
                pad_r = pad_r.max(px);
                pad_t = pad_t.max(py);
                pad_b = pad_b.max(py);
            }
        }
        // Clamp asymmetric padding cleanly within image bounds, cap_w/cap_h, and MAX_PREVIEW_PIXELS.
        pad_l = pad_l.min(ox);
        pad_t = pad_t.min(oy);
        pad_r = pad_r.min(full_width.saturating_sub(ox + w));
        pad_b = pad_b.min(full_height.saturating_sub(oy + h));
        let max_extra_w = cap_w.saturating_sub(w);
        if pad_l + pad_r > max_extra_w {
            let scale = max_extra_w as f64 / (pad_l + pad_r).max(1) as f64;
            pad_l = ((pad_l as f64) * scale).floor() as u32;
            pad_r = max_extra_w.saturating_sub(pad_l).min(pad_r);
        }
        let max_extra_h = cap_h.saturating_sub(h);
        if pad_t + pad_b > max_extra_h {
            let scale = max_extra_h as f64 / (pad_t + pad_b).max(1) as f64;
            pad_t = ((pad_t as f64) * scale).floor() as u32;
            pad_b = max_extra_h.saturating_sub(pad_t).min(pad_b);
        }
        while u64::from(w + pad_l + pad_r) * u64::from(h + pad_t + pad_b)
            > pm_render_contract::MAX_PREVIEW_PIXELS
            && (pad_l > 0 || pad_r > 0 || pad_t > 0 || pad_b > 0)
        {
            pad_l /= 2;
            pad_r /= 2;
            pad_t /= 2;
            pad_b /= 2;
        }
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
            run_with_renderer_retry(self, &params, |engine| {
                engine.render_region_rgba(fetch_ox, fetch_oy, fetch_w, fetch_h, &params)
            })?
        };
        if !neutral {
            if self.repair.is_active() {
                self.repair.apply_region(
                    &mut frame.rgba,
                    frame.width,
                    frame.height,
                    fetch_ox,
                    fetch_oy,
                    full_width,
                    full_height,
                );
            }
            if self.liquify.is_active() {
                frame.rgba = self.liquify.warp_rgba_region(
                    &frame.rgba,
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
        let Some(analysis) = self.analysis.as_deref() else {
            return Ok(None);
        };
        let gw = grid_w.clamp(16, 256);
        let gh = grid_h.clamp(16, 256);
        let data = masks::compute_relative_warp_grid(analysis, base_params, live_params, gw, gh)?;
        Ok(Some((gw, gh, data)))
    }
    pub fn export(&mut self, recipe: &Recipe, options: ExportOptions) -> Result<ExportResult> {
        recipe.validate()?;
        self.cancel.check()?;
        let format = options.format.to_ascii_lowercase();
        if !["jpg", "jpeg", "png", "tiff", "tif"].contains(&format.as_str()) {
            bail!("unsupported export format: {format}");
        }
        if options.path.as_os_str().is_empty() {
            bail!("export path is empty");
        }
        if let (Some(source), Ok(destination)) =
            (&self.current_path, fs::canonicalize(&options.path))
        {
            if *source == destination {
                bail!("export cannot overwrite the source photograph");
            }
        }
        let started = Instant::now();
        self.notify("export", "prepare", 0.0);
        self.set_dcp_profile(
            recipe.dcp_profile_path.as_deref(),
            recipe.params.profile_amount,
        )?;
        let params = self.prepare_recipe(recipe, false)?;
        let mut frame = if retouch::enabled_with_dir(&params, self.config.retouch_models_dir.as_deref()) {
            self.render_retouch_models(recipe, &params, retouch::View::Full)?
        } else {
            run_with_renderer_retry(self, &params, |engine| engine.export_rgba(&params))?
        };
        if self.repair.is_active() {
            self.repair
                .apply_full(&mut frame.rgba, frame.width, frame.height);
        }
        if self.liquify.is_active() {
            frame.rgba = self
                .liquify
                .warp_rgba_full(&frame.rgba, frame.width, frame.height, true);
        }
        self.cancel.check()?;
        self.notify("export", "encode", 0.9);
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
        if let Some(parent) = options.path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::write(&options.path, &bytes)
            .with_context(|| format!("write export {}", options.path.display()))?;
        self.notify("export", "ready", 1.0);
        Ok(ExportResult {
            out_path: options.path.display().to_string(),
            width: frame.width,
            height: frame.height,
            ms: started.elapsed().as_secs_f64() * 1000.0,
            bytes_written: bytes.len() as u64,
        })
    }
    /// Release native resources promptly; the session can subsequently open a photo again.
    pub fn close(&mut self) {
        self.engine = None;
        self.current_decoded = None;
        self.current_path = None;
        self.retouch = retouch::RetouchRuntime::default();
        self.ai_remove.reset_all();
        self.liquify = liquify::LiquifyState::default();
        self.repair = repair::RepairState::default();
        self.base_preview_cache = None;
        self.source_stamp = None;
        self.raw_color_meta = None;
        self.analysis = None;
        self.active_dcp_key = None;
        self.dcp_cache.clear();
        self.denoise_ready = None;
        self.last_active_face = -2.0;
        self.last_geometry_sig.clear();
        self.last_curves_sig.clear();
        self.last_local_curve_keys.clear();
    }
}
fn source_stamp(path: &Path) -> Result<(u64, std::time::SystemTime)> {
    let m = fs::metadata(path)?;
    Ok((m.len(), m.modified()?))
}
