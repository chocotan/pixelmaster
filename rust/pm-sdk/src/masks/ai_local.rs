//! Universal AI Local Masks:
//! - Universal Auto-Subject (`compute_subject_mask`): person semantic + Guided Filter when people exist,
//!   or `Depth Anything V2` foreground saliency + `SAM 2` + RGB Guided Filter on non-portrait photos
//!   (pets, products, food, still-life, architecture).
//! - Smart Background (`compute_background_mask`): `1 - Subject` on both portraits and non-portraits.
//! - SAM 2 Smart Object (`segment_local_object`): cached per-photo `SAM 2` embeddings + RGB Guided Filter.
//! - Refined AI Sky (`compute_sky_mask`): upper-frame sky luminance/chromaticity + `Depth Anything V2`
//!   far-plane prior + top-connected component flood + person subtraction + 2-stage RGB Guided Filter.

mod planes;
mod scene;
mod sky;
mod smart_object;
mod subject;
pub(crate) use planes::{LocalAiMaskState, RasterSelection};
use planes::RasterPlane;

use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use image::{GrayImage, RgbImage};
use pm_ai::{
    depth::{DepthEstimator, DepthMap},
    guided_filter::resize_mask_bilinear_f32,
    matting_refine::{
        refine_mask_auto_with_config, resolve_optional_model_path, MattingRefineConfig,
        MattingRefiner,
    },
    model_paths::{resolve_model_file, ModelCatalogSnapshot},
    sam2::{Sam2Embeddings, Sam2Point, Sam2Segmenter},
    scene_seg::{SceneClass, SceneSegmenter, MODEL_FILENAME as SCENE_MODEL_FILENAME},
};
use pm_render_contract::{
    CustomMaskDocument, CustomMaskGeometry, RasterMaskOrigin, CUSTOM_MASK_PROXY_EDGE,
};

use crate::masks::{project_overlay, sample_channel, semantic_bank, union_mask, OutputToSourceMapper};
use crate::{AdjustParams, OverlayFrame, Session};
use pm_render_contract::semantics::LocalToneSemantic;

/// Result of computing or segmenting an AI local mask plane on the currently loaded photo.
#[derive(Clone, Debug)]
pub struct LocalAiMaskResult {
    /// Registered plane ID to place inside `CustomMaskGeometry::Raster { plane_id, .. }`.
    pub plane_id: u16,
    /// Semantic origin (`Subject`, `Background`, `Sky`, `SmartObject`).
    pub origin: RasterMaskOrigin,
    /// Mask width in source-aligned proxy coordinates.
    pub width: u32,
    /// Mask height in source-aligned proxy coordinates.
    pub height: u32,
    /// Refined 8-bit soft alpha matte (`width * height` bytes, `0..=255`).
    pub alpha: Vec<u8>,
    /// Fraction of pixels with alpha > 127 (`0.0..=1.0`).
    pub coverage: f32,
    /// Normalized `[x1, y1, x2, y2]` bounding box of active pixels (`alpha > 127`).
    pub bbox_norm: [f32; 4],
    /// `true` when person semantic segmentation (`BodyParser`/analysis) generated the subject.
    pub used_person_semantics: bool,
    /// `true` when `Depth Anything V2` + `SAM 2` generated a non-portrait universal subject.
    pub used_depth_sam2: bool,
}

/// Lazy-loaded local-mask ONNX sessions kept warm across photo switches inside `ManualToolsState`.
#[derive(Default)]
pub(crate) struct LocalAiModels {
    sam2: Option<Sam2Segmenter>,
    depth: Option<DepthEstimator>,
    scene_seg: Option<SceneSegmenter>,
    matting_refine: Option<MattingRefiner>,
    matting_refine_key: Option<(std::path::PathBuf, Option<std::time::SystemTime>)>,
}

impl LocalAiModels {
    pub fn unload(&mut self) {
        self.sam2 = None;
        self.depth = None;
        self.scene_seg = None;
        self.matting_refine = None;
        self.matting_refine_key = None;
    }

    /// Return the optional tiled neural matting refiner when `models/custom/matting_refine.onnx`
    /// is installed (reloading cleanly if the file on disk is updated); returns `None` seamlessly
    /// so callers fall back to RGB Guided Filter when absent.
    fn matting_refine(&mut self, models_dir: &Path) -> Option<&mut MattingRefiner> {
        let path = resolve_optional_model_path(models_dir)?;
        let mtime = std::fs::metadata(&path).ok().and_then(|m| m.modified().ok());
        let key = (path.clone(), mtime);
        if self.matting_refine_key.as_ref() != Some(&key) {
            self.matting_refine = MattingRefiner::try_load_from_models_dir(models_dir);
            self.matting_refine_key = Some(key);
        }
        self.matting_refine.as_mut()
    }

    fn resolve_model(models_dir: &Path, key: &str) -> Result<std::path::PathBuf> {
        if let Ok(catalog) = ModelCatalogSnapshot::capture_runtime() {
            if let Ok(path) = catalog.runtime_path(models_dir, key) {
                if path.is_file() {
                    return Ok(path);
                }
            }
        }
        let fallback = resolve_model_file(models_dir, key);
        if fallback.is_file() {
            return Ok(fallback);
        }
        bail!("missing AI model '{key}' under {}", models_dir.display())
    }

    fn sam2(&mut self, models_dir: &Path) -> Result<&mut Sam2Segmenter> {
        if self.sam2.is_none() {
            let enc = Self::resolve_model(models_dir, "sam2_encoder")?;
            let dec = Self::resolve_model(models_dir, "sam2_decoder")?;
            let seg = Sam2Segmenter::new(
                enc.to_str().context("non-UTF8 SAM2 encoder path")?,
                dec.to_str().context("non-UTF8 SAM2 decoder path")?,
            )?;
            self.sam2 = Some(seg);
        }
        Ok(self.sam2.as_mut().unwrap())
    }

    fn depth(&mut self, models_dir: &Path) -> Result<&mut DepthEstimator> {
        if self.depth.is_none() {
            let path = Self::resolve_model(models_dir, "depth_anything_v2")?;
            let est = DepthEstimator::new(path.to_str().context("non-UTF8 depth model path")?)?;
            self.depth = Some(est);
        }
        Ok(self.depth.as_mut().unwrap())
    }

    fn scene_seg(&mut self, models_dir: &Path) -> Result<&mut SceneSegmenter> {
        if self.scene_seg.is_none() {
            let custom = models_dir.join("custom").join(SCENE_MODEL_FILENAME);
            let direct = models_dir.join(SCENE_MODEL_FILENAME);
            let path = if custom.is_file() {
                custom
            } else if direct.is_file() {
                direct
            } else {
                Self::resolve_model(models_dir, "scene_pet_seg")?
            };
            let seg = SceneSegmenter::new(path.to_str().context("non-UTF8 scene_pet_seg path")?)?;
            self.scene_seg = Some(seg);
        }
        Ok(self.scene_seg.as_mut().unwrap())
    }
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fast proxy sRGB `RgbImage` (`<= CUSTOM_MASK_PROXY_EDGE`) sampled directly from `DecodedImage::pixels_f16`.
fn build_proxy_guide_rgb(decoded: &pm_engine::DecodedImage) -> Result<RgbImage> {
    let (sw, sh) = (decoded.width, decoded.height);
    ensure!(sw > 0 && sh > 0, "empty decoded image");
    let expected = (sw as usize)
        .checked_mul(sh as usize)
        .and_then(|n| n.checked_mul(8))
        .context("source pixel buffer overflow")?;
    ensure!(
        decoded.pixels_f16.len() == expected,
        "decoded pixel buffer length mismatch"
    );
    let proxy = pm_render_contract::custom_mask_proxy_extent(sw, sh);
    let (pw, ph) = (proxy.width, proxy.height);
    let linear = decoded.is_linear();
    let px = &decoded.pixels_f16;
    let mut rgb = RgbImage::new(pw, ph);
    for y in 0..ph {
        let sy = ((((y as f64 + 0.5) * sh as f64 / ph as f64).floor() as i64).clamp(0, sh as i64 - 1)) as usize;
        let src_row = sy * sw as usize;
        for x in 0..pw {
            let sx = ((((x as f64 + 0.5) * sw as f64 / pw as f64).floor() as i64).clamp(0, sw as i64 - 1)) as usize;
            let off = (src_row + sx) * 8;
            let to_u8 = |c: usize| -> u8 {
                let i = off + c * 2;
                let v = crate::decoded_pixels::read_f16_le([px[i], px[i + 1]]);
                let v = if v.is_finite() { v.max(0.0) } else { 0.0 };
                let s = if linear {
                    v.clamp(0.0, 1.0).powf(1.0 / 2.2)
                } else {
                    v.clamp(0.0, 1.0)
                };
                (s * 255.0).round().clamp(0.0, 255.0) as u8
            };
            rgb.put_pixel(x, y, image::Rgb([to_u8(0), to_u8(1), to_u8(2)]));
        }
    }
    Ok(rgb)
}

fn summarize_alpha(width: u32, height: u32, alpha: &[u8]) -> (f32, [f32; 4]) {
    let (w, h) = (width as usize, height as usize);
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut fg = 0u64;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if alpha[row + x] > 127 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                fg += 1;
            }
        }
    }
    let total = (w * h).max(1) as f32;
    let bbox = if fg > 0 {
        [
            min_x as f32 / w as f32,
            min_y as f32 / h as f32,
            (max_x + 1) as f32 / w as f32,
            (max_y + 1) as f32 / h as f32,
        ]
    } else {
        [0.0; 4]
    };
    (fg as f32 / total, bbox)
}

fn f32_to_u8_alpha(plane: &[f32]) -> Vec<u8> {
    plane
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect()
}

/// Sample bilinearly from `DepthMap` at normalized `(u, v)` in `[0, 1]`.
fn sample_depth(depth: &DepthMap, u: f32, v: f32) -> f32 {
    let w = depth.width as usize;
    let h = depth.height as usize;
    if w == 0 || h == 0 {
        return 0.5;
    }
    let fx = (u * w as f32 - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (v * h as f32 - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let v00 = depth.values[y0 * w + x0];
    let v10 = depth.values[y0 * w + x1];
    let v01 = depth.values[y1 * w + x0];
    let v11 = depth.values[y1 * w + x1];
    let top = v00 + (v10 - v00) * tx;
    let bot = v01 + (v11 - v01) * tx;
    top + (bot - top) * ty
}

impl Session {
    /// Ensure proxy guide RGB for the currently loaded photo is built and cached.
    fn ensure_local_guide_rgb(&self) -> Result<RgbImage> {
        {
            let guard = self
                .doc
                .local_ai
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(guide) = &guard.guide_rgb {
                return Ok(guide.clone());
            }
        }
        let decoded = self
            .doc
            .decoded
            .as_ref()
            .context("no photo loaded for AI local mask")?;
        let guide = build_proxy_guide_rgb(decoded)?;
        let mut guard = self
            .doc
            .local_ai
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.guide_rgb = Some(guide.clone());
        Ok(guide)
    }

    fn ensure_local_depth_map(&mut self, guide: &RgbImage) -> Result<DepthMap> {
        {
            let guard = self
                .doc
                .local_ai
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(depth) = &guard.depth_map {
                return Ok(depth.clone());
            }
        }
        self.configure_ai_runtime()?;
        let models_dir = self.config.models()?.to_path_buf();
        let depth = self.tools.local_ai_models.depth(&models_dir)?.estimate(guide)?;
        let mut guard = self
            .doc
            .local_ai
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.depth_map = Some(depth.clone());
        Ok(depth)
    }

    fn ensure_local_sam2_embeddings(&mut self, guide: &RgbImage) -> Result<Sam2Embeddings> {
        {
            let guard = self
                .doc
                .local_ai
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(emb) = &guard.sam2_emb {
                return Ok(emb.clone());
            }
        }
        self.configure_ai_runtime()?;
        let models_dir = self.config.models()?.to_path_buf();
        let emb = self.tools.local_ai_models.sam2(&models_dir)?.encode(guide)?;
        let mut guard = self
            .doc
            .local_ai
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.sam2_emb = Some(emb.clone());
        Ok(emb)
    }

    /// Ensure portrait/semantic `PhotoAnalysis` (`AnalysisScope::Base`) has succeeded before
    /// classifying a photo as portrait vs non-portrait for Subject / Background / Sky masks.
    ///
    /// Never silently swallows analysis errors: if portrait recognition fails (e.g. missing or
    /// incompatible models), surface the real failure rather than misclassifying a portrait as
    /// non-portrait and falling back to Depth+SAM2.
    fn ensure_base_analysis_for_local_masks(&mut self) -> Result<()> {
        if self.doc.analysis.is_some() {
            return Ok(());
        }
        let job = self
            .prepare_local_masks(false)
            .context("人物与背景识别准备失败，无法自动识别主体与背景")?;
        let outcome = Session::run_prepared_analysis(job)
            .context("人物与背景识别失败，请检查模型状态后重试")?;
        self.commit_prepared_analysis(outcome)
            .context("应用人物与背景识别结果失败")?;
        Ok(())
    }

    /// Build a boundary-refined whole-person alpha plane at `guide` dimensions when the
    /// installed `PhotoAnalysis` contains detected people.
    ///
    /// Uses the tiled neural `MattingRefiner` when `models/custom/matting_refine.onnx` is present,
    /// falling back seamlessly to RGB Guided Filter otherwise.
    ///
    /// Returns:
    /// - `Ok(Some(alpha))`: portrait photo with refined union of all detected `WholePerson` slots.
    /// - `Ok(None)`: `PhotoAnalysis` succeeded with zero detected people (safe for Depth+SAM2).
    /// - `Err(_)`: `PhotoAnalysis` is missing or detected people lack a valid semantic bank.
    fn refined_person_alpha(&mut self, guide: &RgbImage) -> Result<Option<Vec<f32>>> {
        let coarse = {
            let analysis = self
                .doc
                .analysis
                .as_deref()
                .context("人物与背景识别尚未就绪，无法判断人像主体")?;
            let has_people =
                !analysis.context.faces.is_empty() || !analysis.context.poses.is_empty();
            if !has_people {
                return Ok(None);
            }
            let bank = semantic_bank(analysis)
                .context("已检测到人物但人物语义蒙版不可用，请重试人物与背景识别")?;
            let (aw, ah) = (analysis.proxy_width, analysis.proxy_height);
            ensure!(
                aw > 0 && ah > 0,
                "人物语义蒙版尺寸无效 ({aw}x{ah})，请重试人物与背景识别"
            );
            let raw_union =
                union_mask(bank, aw as usize, ah as usize, &[LocalToneSemantic::WholePerson]);
            let fg_count = raw_union.iter().filter(|&&v| v > 64).count();
            ensure!(
                fg_count >= 16,
                "已检测到人物但前景人物掩码为空，请重试人物与背景识别"
            );
            let gray = GrayImage::from_raw(aw, ah, raw_union)
                .context("人物语义蒙版缓冲区长度不匹配")?;
            resize_mask_bilinear_f32(&gray, guide.width(), guide.height())
        };
        let cfg = MattingRefineConfig {
            fallback_radius: 8,
            fallback_eps: 1.5e-3,
            ..MattingRefineConfig::default()
        };
        let refiner = self
            .config
            .models()
            .ok()
            .map(Path::to_path_buf)
            .and_then(|dir| self.tools.local_ai_models.matting_refine(&dir));
        let (refined, _stats) = refine_mask_auto_with_config(refiner, guide, &coarse, &cfg);
        Ok(Some(refined))
    }

    /// Register a custom 8-bit soft alpha plane `(width, height, alpha)` in the current photo's
    /// raster plane pool and return its `plane_id` for `CustomMaskGeometry::Raster`.
    pub fn register_custom_raster_mask(
        &mut self,
        width: u32,
        height: u32,
        alpha: Vec<u8>,
        origin: Option<RasterMaskOrigin>,
    ) -> Result<u16> {
        let plane = RasterPlane::new(self.doc.source_version(), [width, height], alpha, origin, None)?;
        self.register_mask_plane(plane, None)
    }

    // A draft must not replace the GPU input of the last accepted document.
    fn register_mask_plane(&mut self, plane: RasterPlane, requested: Option<u16>) -> Result<u16> {
        self.cancel.check()?;
        self.doc.local_ai.get_mut().map_err(|_| anyhow::anyhow!("raster state poisoned"))?
            .register_plane(plane, requested)
    }

    /// Revision of the current photo's registered raster resources, including replacements.
    pub fn custom_raster_revision(&self) -> u64 {
        self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner()).revision
    }

    /// Build a live canvas-aligned translucent crimson overlay for a registered raster mask plane
    /// (e.g. during interactive SAM 2 click/box preview before committing to a slot).
    pub fn local_ai_mask_overlay(
        &self,
        plane_id: u16,
        params: &AdjustParams,
    ) -> Result<Option<OverlayFrame>> {
        let _lease = self.cancel.enter(None)?;
        let Some(decoded) = self.doc.decoded.as_ref() else {
            return Ok(None);
        };
        let plane = {
            let guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            guard.get_plane(plane_id).cloned()
        };
        let Some(plane) = plane else {
            return Ok(None);
        };
        let optical = self.resolve_optical_lut_for_params(params);
        let mapper = OutputToSourceMapper::for_source(
            self.doc.analysis.as_deref(),
            params,
            decoded.width,
            decoded.height,
        )?
        .with_optical(optical);
        let (pw, ph) = (plane.width as usize, plane.height as usize);
        let (width, height, rgba) = if mapper.is_identity() && !self.tools.liquify.is_active() {
            let mut out = Vec::with_capacity(pw * ph * 4);
            for &a in plane.alpha.iter() {
                let alpha = ((u16::from(a) * 140 + 127) / 255) as u8;
                out.extend_from_slice(&[238, 43, 75, alpha]);
            }
            (plane.width, plane.height, out)
        } else {
            let edge = CUSTOM_MASK_PROXY_EDGE.min(decoded.width.max(decoded.height).max(1));
            project_overlay(
                &mapper,
                Some(&self.tools.liquify),
                edge,
                [238, 43, 75],
                |u, v| sample_channel(&plane.alpha, pw, ph, u, v, 1, 0),
            )
        };
        Ok(Some(OverlayFrame {
            width,
            height,
            rgba,
        }))
    }

    pub fn has_custom_raster_plane(&self, plane_id: u16) -> bool {
        self.doc
            .local_ai
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get_plane(plane_id)
            .is_some_and(|p| p.source == self.doc.source_version())
    }

    /// Returns `true` when `plane_id` is already resident on the active session with the expected semantic origin.
    pub fn has_custom_raster_plane_for(
        &self,
        plane_id: u16,
        expected_origin: Option<RasterMaskOrigin>,
    ) -> bool {
        self.doc
            .local_ai
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get_plane(plane_id)
            .is_some_and(|p| p.source == self.doc.source_version() && p.origin == expected_origin)
    }

    /// Recompute any recomputable AI semantic raster components (`Subject`, `Background`, `Sky`, `SceneClasses`)
    /// inside `doc` for the currently opened target photo (updating `plane_id` in place) so
    /// batch-synced local masks adapt dynamically to every target photo!
    pub fn recompute_synced_custom_masks(
        &mut self,
        doc: &mut CustomMaskDocument,
    ) -> Result<Vec<RasterMaskOrigin>> {
        let mut recomputed = Vec::new();
        for slot in &mut doc.slots {
            for comp in &mut slot.components {
                if let CustomMaskGeometry::Raster {
                    plane_id,
                    semantic_origin: Some(origin),
                    ..
                } = &mut comp.geometry
                {
                    if !origin.is_recomputable_on_sync()
                        || self.has_custom_raster_plane_for(*plane_id, Some(*origin))
                    {
                        continue;
                    }
                    let res = match *origin {
                        RasterMaskOrigin::Subject => self.compute_subject_mask()?,
                        RasterMaskOrigin::Background => self.compute_background_mask()?,
                        RasterMaskOrigin::Sky => self.compute_sky_mask()?,
                        RasterMaskOrigin::SceneClasses(bits) => {
                            let classes: Vec<SceneClass> = SceneClass::SELECTABLE
                                .iter()
                                .copied()
                                .filter(|c| (bits & (1u16 << (c.as_usize() as u32))) != 0)
                                .collect();
                            let supported = classes.iter()
                                .fold(0u16, |v, c| v | (1 << c.as_usize()));
                            ensure!(!classes.is_empty() && supported == bits,
                                "invalid scene mask classes {bits:#x}");
                            self.compute_scene_pet_mask(&classes)?
                        }
                        RasterMaskOrigin::SmartObject => continue,
                    };
                    *plane_id = res.plane_id;
                    *origin = res.origin;
                    if !recomputed.contains(origin) {
                        recomputed.push(*origin);
                    }
                }
            }
        }
        Ok(recomputed)
    }
}
