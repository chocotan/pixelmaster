//! Headless PixelMaster SDK. All frontends share this processing session.
//! One Session owns one current photo and worker; use separate sessions for
//! independent photos. No GUI toolkit, Electron runtime, or project store needed.
#![allow(clippy::too_many_arguments)]
mod config;
mod masks;
mod pipeline;
mod student;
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
    students: student::Students,
    student_revision: AtomicU64,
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
            students: student::Students::default(),
            student_revision: AtomicU64::new(0),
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
            "sapiens2_0.4b_pose.onnx",
            "sapiens2_1b_seg.onnx",
            "face_parsing_segnext22.onnx",
            "skin_retouch_detection.onnx",
            "skin_retouch_inpainting.onnx",
            "skin_retouch_abpn.onnx",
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
                        .map(|p| !p.join(n).is_file())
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
        self.current_path = Some(path);
        self.current_decoded = Some(Arc::new(decoded));
        self.source_stamp = Some(before);
        self.raw_color_meta = raw_meta;
        self.active_dcp_key = None;
        self.analysis = None;
        self.students.clear();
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
        if student::features_enabled(&params) {
            student::validate_feature_geometry(&params)?;
            if self.analysis.is_none() {
                self.analyze(false)?;
            }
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
        self.notify("render", "prepare", 0.0);
        let params = self.prepare_recipe(recipe, options.neutral_compare)?;
        let (out_w, out_h) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&params)?;
        let (max_width, max_height) = (options.max_width, options.max_height);
        let full = student::full_preview(out_w, out_h, options);
        let frame = if self.config.student_models_dir.is_some() || student::enabled(&params) {
            let effective_recipe = if options.neutral_compare {
                Recipe { params, dcp_profile_path: recipe.dcp_profile_path.clone(), ..Recipe::default() }
            } else { recipe.clone() };
            let view = if max_width == 0 && max_height == 0 { student::View::Full }
                else if options.neutral_compare { student::View::Comparison } else { student::View::Preview };
            student::fit_frame(self.render_students(&effective_recipe, &params, view)?, options)
        } else { run_with_renderer_retry(self, &params, |engine| {
            if full {
                if out_w > pm_render_contract::MAX_PREVIEW_WIDTH
                    || out_h > pm_render_contract::MAX_PREVIEW_HEIGHT
                    || u64::from(out_w) * u64::from(out_h) > pm_render_contract::MAX_PREVIEW_PIXELS
                {
                    engine.export_rgba(&params)
                } else {
                    engine.render_rgba(out_w, out_h, &params)
                }
            } else {
                let cap_w = if max_width == 0 {
                    pm_render_contract::MAX_PREVIEW_WIDTH
                } else {
                    max_width.min(pm_render_contract::MAX_PREVIEW_WIDTH)
                };
                let cap_h = if max_height == 0 {
                    pm_render_contract::MAX_PREVIEW_HEIGHT
                } else {
                    max_height.min(pm_render_contract::MAX_PREVIEW_HEIGHT)
                };
                let mut scale = (cap_w as f64 / out_w.max(1) as f64)
                    .min(cap_h as f64 / out_h.max(1) as f64)
                    .min(1.0);
                let pixels = (out_w as f64 * scale) * (out_h as f64 * scale);
                if pixels > pm_render_contract::MAX_PREVIEW_PIXELS as f64 {
                    scale *=
                        (pm_render_contract::MAX_PREVIEW_PIXELS as f64 / pixels).sqrt() * 0.999;
                }
                engine.render_rgba(
                    ((out_w as f64 * scale).floor() as u32)
                        .clamp(1, pm_render_contract::MAX_PREVIEW_WIDTH),
                    ((out_h as f64 * scale).floor() as u32)
                        .clamp(1, pm_render_contract::MAX_PREVIEW_HEIGHT),
                    &params,
                )
            }
        })? };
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
        let params = self.prepare_recipe(recipe, neutral)?;
        let (full_width, full_height) = self
            .engine
            .as_ref()
            .context("renderer unavailable")?
            .output_size(&params)?;
        let ox = origin_x.min(full_width.saturating_sub(1));
        let oy = origin_y.min(full_height.saturating_sub(1));
        let student_mode = self.config.student_models_dir.is_some() || student::enabled(&params);
        let cap_w = if student_mode { student::REGION_EDGE } else { pm_render_contract::MAX_PREVIEW_WIDTH };
        let cap_h = if student_mode { student::REGION_EDGE } else { pm_render_contract::MAX_PREVIEW_HEIGHT };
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
        let frame = if student_mode && !neutral {
            self.render_students(recipe, &params, student::View::Region { x: ox, y: oy, width: w, height: h })?
        } else {
            run_with_renderer_retry(self, &params, |engine| {
                engine.render_region_rgba(ox, oy, w, h, &params)
            })?
        };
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
        let frame = if self.config.student_models_dir.is_some() || student::enabled(&params) {
            self.render_students(recipe, &params, student::View::Full)?
        } else {
            run_with_renderer_retry(self, &params, |engine| engine.export_rgba(&params))?
        };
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
    pub fn local_overlay(&self, mask: u32, semantic: u32) -> Result<Option<OverlayFrame>> {
        self.cancel.check()?;
        if mask >= 6 || semantic >= 17 {
            bail!("local mask or semantic index out of range");
        }
        Ok(self
            .analysis
            .as_ref()
            .and_then(|a| masks::build_local_overlay_rgba(a, mask as u8, semantic as u8))
            .map(|(width, height, rgba)| OverlayFrame {
                width,
                height,
                rgba,
            }))
    }
    pub fn apply_custom_masks(&self, document_json: &str, crop_json: Option<&str>) -> Result<bool> {
        self.cancel.check()?;
        let doc: pm_render_contract::CustomMaskDocument = serde_json::from_str(document_json)?;
        doc.validate()?;
        let crop: Option<CropSettings> = crop_json
            .filter(|s| !s.trim().is_empty())
            .map(serde_json::from_str)
            .transpose()?;
        self.engine
            .as_ref()
            .context("no photo loaded")?
            .set_custom_mask_document_for_crop(doc, None, crop)?;
        self.student_revision.fetch_add(1, Ordering::AcqRel);
        Ok(true)
    }
    pub fn apply_remove_operation(&self, json: &str) -> Result<u64> {
        self.cancel.check()?;
        let op: pm_render_contract::RemoveOperation = serde_json::from_str(json)?;
        let revision = self.engine
            .as_ref()
            .context("no photo loaded")?
            .apply_remove_operation(&op)?;
        self.student_revision.fetch_add(1, Ordering::AcqRel);
        Ok(revision)
    }
    pub fn auto_straighten(&mut self, recipe: &Recipe) -> Result<f64> {
        let f = self.render_preview(
            recipe,
            PreviewOptions {
                max_width: 512,
                max_height: 512,
                neutral_compare: false,
            },
        )?;
        auto_geometry::straighten_angle(&f.rgba, f.width, f.height)
    }
    pub fn pick_point_color(&mut self, x: f64, y: f64, recipe: &Recipe) -> Result<Vec<f64>> {
        if !x.is_finite() || !y.is_finite() {
            bail!("point coordinates must be finite");
        }
        let frame = self.render_preview(
            recipe,
            PreviewOptions {
                max_width: 512,
                max_height: 512,
                neutral_compare: false,
            },
        )?;
        let x = (x.clamp(0.0, 1.0) * frame.width.saturating_sub(1) as f64).round() as usize;
        let y = (y.clamp(0.0, 1.0) * frame.height.saturating_sub(1) as f64).round() as usize;
        let off = (y * frame.width as usize + x) * 4;
        let rgb = [
            frame.rgba[off] as f32 / 255.0,
            frame.rgba[off + 1] as f32 / 255.0,
            frame.rgba[off + 2] as f32 / 255.0,
        ];
        let p = PointColor::from_encoded(rgb);
        Ok(vec![
            p.hue as f64,
            p.chroma as f64,
            p.lum as f64,
            rgb[0] as f64,
            rgb[1] as f64,
            rgb[2] as f64,
        ])
    }
    /// Release native resources promptly; the session can subsequently open a photo again.
    pub fn close(&mut self) {
        self.engine = None;
        self.current_decoded = None;
        self.current_path = None;
        self.students = student::Students::default();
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
