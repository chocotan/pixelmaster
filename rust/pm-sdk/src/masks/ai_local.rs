//! Universal AI Local Masks:
//! - Universal Auto-Subject (`compute_subject_mask`): person semantic + Guided Filter when people exist,
//!   or `Depth Anything V2` foreground saliency + `SAM 2` + RGB Guided Filter on non-portrait photos
//!   (pets, products, food, still-life, architecture).
//! - Smart Background (`compute_background_mask`): `1 - Subject` on both portraits and non-portraits.
//! - SAM 2 Smart Object (`segment_local_object`): cached per-photo `SAM 2` embeddings + RGB Guided Filter.
//! - Refined AI Sky (`compute_sky_mask`): upper-frame sky luminance/chromaticity + `Depth Anything V2`
//!   far-plane prior + top-connected component flood + person subtraction + 2-stage RGB Guided Filter.

use std::collections::VecDeque;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use image::{GrayImage, RgbImage};
use pm_ai::{
    depth::{DepthEstimator, DepthMap},
    guided_filter::{fast_guided_filter_mask, resize_mask_bilinear_f32},
    matting_refine::{
        refine_mask_auto_with_config, resolve_optional_model_path, MattingRefineConfig,
        MattingRefiner,
    },
    model_paths::{resolve_model_file, ModelCatalogSnapshot},
    sam2::{Sam2Embeddings, Sam2Point, Sam2Segmenter},
    scene_seg::{
        SceneClass, SceneSegOutput, SceneSegmenter, DEFAULT_GUIDED_EPS as SCENE_GUIDED_EPS,
        DEFAULT_GUIDED_RADIUS as SCENE_GUIDED_RADIUS, MODEL_FILENAME as SCENE_MODEL_FILENAME,
    },
};
use pm_render_contract::{
    pack_custom_raster_planes, CustomMaskDocument, CustomMaskGeometry, RasterMaskOrigin,
    CUSTOM_MASK_PROXY_EDGE, MAX_CUSTOM_RASTER_PLANES,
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

#[derive(Clone)]
pub(crate) struct RegisteredRasterPlane {
    pub plane_id: u16,
    pub width: u32,
    pub height: u32,
    pub alpha: Vec<u8>,
    pub origin: Option<RasterMaskOrigin>,
}

/// Per-photo cached raster planes, proxy RGB guide, depth map, and SAM 2 image embeddings.
/// Cleared automatically on photo switch / `Session::close()`.
#[derive(Default)]
pub(crate) struct LocalAiMaskState {
    pub planes: Vec<RegisteredRasterPlane>,
    pub next_plane_id: u16,
    pub guide_rgb: Option<RgbImage>,
    pub depth_map: Option<DepthMap>,
    pub sam2_emb: Option<Sam2Embeddings>,
    pub scene_seg_out: Option<SceneSegOutput>,
    pub cached_subject: Option<(u16, bool, bool)>,
    pub cached_background: Option<u16>,
    pub cached_sky: Option<u16>,
    pub dirty_gpu_rasters: bool,
}

impl LocalAiMaskState {
    pub fn clear(&mut self) {
        self.planes.clear();
        self.next_plane_id = 0;
        self.guide_rgb = None;
        self.depth_map = None;
        self.sam2_emb = None;
        self.scene_seg_out = None;
        self.cached_subject = None;
        self.cached_background = None;
        self.cached_sky = None;
        self.dirty_gpu_rasters = false;
    }

    /// Clear cached analysis-derived planes (`Subject`/`Background`/`Sky`) when `PhotoAnalysis`
    /// is newly installed or refreshed, while keeping proxy RGB / depth / SAM 2 / registered planes.
    pub fn invalidate_analysis_derived(&mut self) {
        self.cached_subject = None;
        self.cached_background = None;
        self.cached_sky = None;
    }

    pub fn register_plane(
        &mut self,
        width: u32,
        height: u32,
        alpha: Vec<u8>,
        origin: Option<RasterMaskOrigin>,
    ) -> Result<u16> {
        ensure!(
            width > 0 && height > 0 && alpha.len() == (width as usize) * (height as usize),
            "invalid raster mask plane dimensions {width}x{height} (len {})",
            alpha.len()
        );
        // Reuse existing slot for singleton scene origins (Subject/Background/Sky) so repeated clicks
        // never exhaust the 64-plane pool.
        if let Some(orig) = origin.filter(|o| o.is_recomputable_on_sync()) {
            if let Some(existing) = self.planes.iter_mut().find(|p| p.origin == Some(orig)) {
                existing.width = width;
                existing.height = height;
                existing.alpha = alpha;
                self.dirty_gpu_rasters = true;
                return Ok(existing.plane_id);
            }
        }
        let plane_id = if (self.next_plane_id as usize) < MAX_CUSTOM_RASTER_PLANES {
            let id = self.next_plane_id;
            self.next_plane_id += 1;
            id
        } else if let Some(evict) = self
            .planes
            .iter()
            .position(|p| !p.origin.is_some_and(RasterMaskOrigin::is_recomputable_on_sync))
        {
            let id = self.planes[evict].plane_id;
            self.planes.remove(evict);
            id
        } else {
            bail!("custom raster mask plane capacity ({MAX_CUSTOM_RASTER_PLANES}) exceeded");
        };
        self.planes.push(RegisteredRasterPlane {
            plane_id,
            width,
            height,
            alpha,
            origin,
        });
        self.dirty_gpu_rasters = true;
        Ok(plane_id)
    }

    pub fn get_plane(&self, plane_id: u16) -> Option<&RegisteredRasterPlane> {
        self.planes.iter().find(|p| p.plane_id == plane_id)
    }

    pub fn pack_for_gpu(&self) -> Result<Vec<u8>> {
        let refs: Vec<(u16, u32, u32, &[u8])> = self
            .planes
            .iter()
            .map(|p| (p.plane_id, p.width, p.height, p.alpha.as_slice()))
            .collect();
        pack_custom_raster_planes(&refs).map_err(|e| anyhow::anyhow!("{e}"))
    }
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
fn f16_to_f32(lo: u8, hi: u8) -> f32 {
    let bits = u16::from_le_bytes([lo, hi]);
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1f;
    let frac = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let mant = (frac << shift) & 0x03ff;
            let e = 127 - 14 - shift;
            sign | (e << 23) | (mant << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        let e = (exp as u32) + (127 - 15);
        sign | (e << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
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
    let long = u64::from(sw.max(sh).max(1));
    let edge = long.min(u64::from(CUSTOM_MASK_PROXY_EDGE));
    let scale = |n: u32| ((u64::from(n) * edge + long / 2) / long).max(1) as u32;
    let (pw, ph) = (scale(sw), scale(sh));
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
                let v = f16_to_f32(px[off + c * 2], px[off + c * 2 + 1]);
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

/// Derive positive/negative SAM 2 prompts and a foreground bounding box for a non-portrait photo
/// from `Depth Anything V2` relative proximity + border-color contrast + center saliency prior.
fn derive_non_portrait_subject_prompts(
    guide: &RgbImage,
    depth: &DepthMap,
) -> (Vec<Sam2Point>, Option<[f32; 4]>) {
    let gw = 96usize;
    let gh = ((96.0 * guide.height() as f32 / guide.width().max(1) as f32).round() as usize).clamp(32, 128);
    let small = image::imageops::resize(guide, gw as u32, gh as u32, image::imageops::FilterType::Triangle);

    // 1. Estimate border RGB mean (top/left/right edges) for color contrast saliency.
    let mut br = 0.0_f32;
    let mut bg = 0.0_f32;
    let mut bb = 0.0_f32;
    let mut bcnt = 0.0_f32;
    for y in 0..gh {
        for x in 0..gw {
            if x < 4 || x >= gw - 4 || y < 4 {
                let p = small.get_pixel(x as u32, y as u32).0;
                br += f32::from(p[0]) / 255.0;
                bg += f32::from(p[1]) / 255.0;
                bb += f32::from(p[2]) / 255.0;
                bcnt += 1.0;
            }
        }
    }
    let border_rgb = [br / bcnt.max(1.0), bg / bcnt.max(1.0), bb / bcnt.max(1.0)];

    // 2. Compute per-cell depth, color contrast, and center saliency.
    let mut depth_vals = vec![0.0_f32; gw * gh];
    let mut scores = vec![0.0_f32; gw * gh];
    let mut d_min = 1.0_f32;
    let mut d_max = 0.0_f32;
    for y in 0..gh {
        let v = (y as f32 + 0.5) / gh as f32;
        for x in 0..gw {
            let u = (x as f32 + 0.5) / gw as f32;
            let d = sample_depth(depth, u, v);
            depth_vals[y * gw + x] = d;
            d_min = d_min.min(d);
            d_max = d_max.max(d);
        }
    }
    let depth_span = d_max - d_min;
    let (w_depth, w_color, w_center) = if depth_span > 0.12 {
        (0.42_f32, 0.34_f32, 0.24_f32)
    } else {
        // Flat studio/tabletop scene where depth contrast is subtle: lean on color contrast + center.
        (0.20_f32, 0.52_f32, 0.28_f32)
    };

    let mut peak_score = -1.0_f32;
    let mut peak_uv = [0.5_f32, 0.48_f32];
    for y in 0..gh {
        let v = (y as f32 + 0.5) / gh as f32;
        // Gently dampen foreground ground/table edges near the bottom border so landscape
        // dirt/floors do not hijack the primary subject peak from central objects.
        let ground_damp = smoothstep(0.98, 0.66, v);
        for x in 0..gw {
            let u = (x as f32 + 0.5) / gw as f32;
            let d = depth_vals[y * gw + x] * (0.35 + 0.65 * ground_damp);
            let p = small.get_pixel(x as u32, y as u32).0;
            let dr = f32::from(p[0]) / 255.0 - border_rgb[0];
            let dg = f32::from(p[1]) / 255.0 - border_rgb[1];
            let db = f32::from(p[2]) / 255.0 - border_rgb[2];
            let cdist = ((dr * dr + dg * dg + db * db) / 3.0).sqrt().clamp(0.0, 1.0);
            let center = (-(((u - 0.5) * (u - 0.5)) / 0.14 + ((v - 0.45) * (v - 0.45)) / 0.14)).exp();
            let s = w_depth * d + w_color * cdist + w_center * center;
            scores[y * gw + x] = s;
            if (0.14..=0.86).contains(&u) && (0.14..=0.74).contains(&v) && s > peak_score {
                peak_score = s;
                peak_uv = [u, v];
            }
        }
    }

    // 3. Threshold high-confidence foreground blob for bounding box & secondary positive prompt.
    let mut sorted_s = scores.clone();
    sorted_s.sort_by(|a, b| a.total_cmp(b));
    let p80 = sorted_s[(sorted_s.len() * 80) / 100];
    let p20 = sorted_s[(sorted_s.len() * 20) / 100];
    let fg_thresh = (peak_score * 0.72).max(p80);

    let (mut min_u, mut min_v, mut max_u, mut max_v) = (1.0_f32, 1.0_f32, 0.0_f32, 0.0_f32);
    let (mut sum_u, mut sum_v, mut sum_w) = (0.0_f32, 0.0_f32, 0.0_f32);
    for y in 0..gh {
        let v = (y as f32 + 0.5) / gh as f32;
        for x in 0..gw {
            let u = (x as f32 + 0.5) / gw as f32;
            let s = scores[y * gw + x];
            if s >= fg_thresh {
                min_u = min_u.min(u);
                min_v = min_v.min(v);
                max_u = max_u.max(u);
                max_v = max_v.max(v);
                let w = s - fg_thresh + 0.01;
                sum_u += u * w;
                sum_v += v * w;
                sum_w += w;
            }
        }
    }

    let mut points = vec![Sam2Point {
        x: peak_uv[0],
        y: peak_uv[1],
        positive: true,
    }];
    let fg_box = if sum_w > 0.0 && max_u > min_u + 0.04 && max_v > min_v + 0.04 {
        let cu = (sum_u / sum_w).clamp(0.05, 0.95);
        let cv = (sum_v / sum_w).clamp(0.05, 0.95);
        if (cu - peak_uv[0]).hypot(cv - peak_uv[1]) > 0.07 {
            points.push(Sam2Point {
                x: cu,
                y: cv,
                positive: true,
            });
        }
        // Pad bounding box slightly so SAM 2 doesn't clip edges of the subject.
        let pad_x = ((max_u - min_u) * 0.14).clamp(0.03, 0.10);
        let pad_y = ((max_v - min_v) * 0.14).clamp(0.03, 0.10);
        Some([
            (min_u - pad_x).clamp(0.02, 0.94),
            (min_v - pad_y).clamp(0.02, 0.94),
            (max_u + pad_x).clamp(0.06, 0.98),
            (max_v + pad_y).clamp(0.06, 0.98),
        ])
    } else {
        None
    };

    // 4. Add background negative anchors from far-plane border corners outside the foreground box.
    for &[cu, cv] in &[
        [0.04_f32, 0.04_f32],
        [0.96, 0.04],
        [0.04, 0.96],
        [0.96, 0.96],
        [0.50, 0.03],
    ] {
        let cx = ((cu * gw as f32) as usize).min(gw - 1);
        let cy = ((cv * gh as f32) as usize).min(gh - 1);
        let in_box = fg_box.is_some_and(|b| cu >= b[0] && cu <= b[2] && cv >= b[1] && cv <= b[3]);
        if !in_box && scores[cy * gw + cx] <= p20 + 0.10 {
            points.push(Sam2Point {
                x: cu,
                y: cv,
                positive: false,
            });
        }
    }

    (points, fg_box)
}

/// Multi-cue AI Sky segmentation:
/// 1. `Depth Anything V2` far-plane prior (`depth` near 0 = infinity).
/// 2. Upper-frame luminance/chromaticity seed modeling (blue sky, overcast bright sky, sunset).
/// 3. Top-border connected-component flood + high-confidence far sky openings between foliage.
/// 4. Person/foreground subtraction (when `person_alpha` is present).
/// 5. 2-stage RGB Guided Filter (`radius=12, eps=4e-3` -> `radius=4, eps=6e-4`) so sky hugs
///    trees, buildings, and hair without haloing.
fn compute_refined_sky_alpha(
    guide: &RgbImage,
    depth: &DepthMap,
    person_alpha: Option<&[f32]>,
) -> Vec<u8> {
    let (w, h) = (guide.width() as usize, guide.height() as usize);
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }

    // 1. Sample depth & compute far-plane threshold from upper frame.
    let mut depth_grid = vec![0.0_f32; n];
    let top_h = (h / 4).max(1);
    let mut top_depths = Vec::with_capacity((w / 2).max(1) * (top_h / 2).max(1));
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let row = y * w;
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let d = sample_depth(depth, u, v);
            depth_grid[row + x] = d;
            if y < top_h && x % 2 == 0 && y % 2 == 0 {
                let not_person = person_alpha.is_none_or(|p| p[row + x] < 0.3);
                if not_person {
                    top_depths.push(d);
                }
            }
        }
    }
    top_depths.sort_by(|a, b| a.total_cmp(b));
    let top_far_cut = if top_depths.is_empty() {
        0.25
    } else {
        top_depths[(top_depths.len() * 45) / 100].clamp(0.12, 0.42)
    };

    // 2. Estimate upper-frame sky color statistics from far non-person pixels in top 25%.
    let raw = guide.as_raw();
    let (mut sr, mut sg, mut sb, mut scnt) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    for y in 0..top_h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let not_person = person_alpha.is_none_or(|p| p[idx] < 0.25);
            if !not_person || depth_grid[idx] > top_far_cut {
                continue;
            }
            let r = f32::from(raw[idx * 3]) / 255.0;
            let g = f32::from(raw[idx * 3 + 1]) / 255.0;
            let b = f32::from(raw[idx * 3 + 2]) / 255.0;
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = if max_c > 1e-4 { (max_c - min_c) / max_c } else { 0.0 };
            // Sky seed heuristic: bright overcast, cool/blue sky, or bright sunset upper sky.
            let blue_sky = b >= r - 0.03 && b >= g * 0.85 && luma > 0.22;
            let overcast_sky = luma > 0.58 && sat < 0.28;
            let sunset_sky = luma > 0.45 && r > b && g > b * 0.85 && y < top_h / 2;
            if blue_sky || overcast_sky || sunset_sky {
                sr += f64::from(r);
                sg += f64::from(g);
                sb += f64::from(b);
                scnt += 1.0;
            }
        }
    }
    let has_seed = scnt >= (w * top_h) as f64 * 0.015;
    let seed = if has_seed {
        [(sr / scnt) as f32, (sg / scnt) as f32, (sb / scnt) as f32]
    } else {
        [0.65, 0.75, 0.88]
    };

    // 3. Per-pixel raw sky probability combining depth far-plane + color/chromaticity cue + vertical prior.
    let seed_rb = seed[0] - seed[2];
    let cool_or_neutral_sky = seed_rb <= 0.04;
    let mut sky_prob = vec![0.0_f32; n];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let vert_prior = smoothstep(0.88, 0.22, v);
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let d = depth_grid[idx];
            // Far-plane probability: 1.0 when very far (d <= top_far_cut * 0.7), 0.0 when close.
            let far_p = smoothstep((top_far_cut + 0.16).min(0.58), (top_far_cut * 0.50).max(0.05), d);
            if far_p <= 1e-4 {
                continue;
            }
            let r = f32::from(raw[idx * 3]) / 255.0;
            let g = f32::from(raw[idx * 3 + 1]) / 255.0;
            let b = f32::from(raw[idx * 3 + 2]) / 255.0;
            let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            let max_c = r.max(g).max(b);
            let min_c = r.min(g).min(b);
            let sat = if max_c > 1e-4 { (max_c - min_c) / max_c } else { 0.0 };

            // Color match to upper sky seed + general sky chromaticity/luminance prior.
            let dr = r - seed[0];
            let dg = g - seed[1];
            let db = b - seed[2];
            let dist = (dr * dr + dg * dg + db * db).sqrt();
            let seed_match = if has_seed {
                smoothstep(0.28, 0.07, dist)
            } else {
                0.0
            };
            let blue_cue = smoothstep(-0.03, 0.08, b - r) * smoothstep(0.20, 0.45, luma);
            let bright_cue = smoothstep(0.62, 0.88, luma) * smoothstep(0.24, 0.08, sat);
            let color_cue = seed_match.max(blue_cue * 0.92).max(bright_cue * 0.88);

            // Reject warm sandstone/rock/brick/foliage when upper sky is cool/neutral.
            let chroma_gate = if cool_or_neutral_sky {
                smoothstep(0.10, 0.01, r - b) * smoothstep(0.14, 0.03, g - b)
            } else {
                1.0
            };

            // Suppress clearly dark foliage/buildings even if depth is far.
            let luma_gate = smoothstep(0.16, 0.36, luma);
            let person_keep = person_alpha.map_or(1.0, |p| (1.0 - p[idx]).clamp(0.0, 1.0));
            sky_prob[idx] = (far_p * color_cue * chroma_gate * luma_gate * (0.35 + 0.65 * vert_prior) * person_keep)
                .clamp(0.0, 1.0);
        }
    }

    // 4. Connected-component flood from top 15% of frame to drop disconnected ground/table blobs,
    //    while still preserving far sky openings peaking through upper tree canopies.
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    let seed_rows = ((h as f32 * 0.15).ceil() as usize).clamp(1, h);
    for y in 0..seed_rows {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if sky_prob[idx] >= 0.38 && !visited[idx] {
                visited[idx] = true;
                queue.push_back((x, y));
            }
        }
    }
    while let Some((cx, cy)) = queue.pop_front() {
        let neighbors = [
            (cx.wrapping_sub(1), cy),
            (cx + 1, cy),
            (cx, cy.wrapping_sub(1)),
            (cx, cy + 1),
        ];
        for (nx, ny) in neighbors {
            if nx < w && ny < h {
                let nidx = ny * w + nx;
                if !visited[nidx] && sky_prob[nidx] >= 0.28 {
                    visited[nidx] = true;
                    queue.push_back((nx, ny));
                }
            }
        }
    }

    let mut coarse = vec![0.0_f32; n];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if visited[idx] {
                coarse[idx] = smoothstep(0.28, 0.62, sky_prob[idx]);
            } else if v < 0.55 && sky_prob[idx] >= 0.70 {
                // Allow high-confidence far sky patches seen through tree branch gaps.
                coarse[idx] = smoothstep(0.62, 0.84, sky_prob[idx]);
            }
        }
    }

    // 5. 2-stage RGB Guided Filter: coarse structure snapping -> fine foliage/hair matting.
    let stage1 = fast_guided_filter_mask(guide, &coarse, 12, 2.0e-3);
    let mut stage2 = fast_guided_filter_mask(guide, &stage1, 4, 4.0e-4);

    // Re-apply person foreground exclusion cleanly after guided filtering.
    if let Some(person) = person_alpha {
        for (s, &p) in stage2.iter_mut().zip(person.iter()) {
            *s = (*s * (1.0 - p).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        }
    }
    f32_to_u8_alpha(&stage2)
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

    /// Sync dirty custom raster planes into the GPU render backend.
    pub(crate) fn sync_custom_raster_planes_to_engine(&self) -> Result<()> {
        let Some(engine) = self.engine.as_ref() else {
            return Ok(());
        };
        let packed = {
            let mut guard = self
                .doc
                .local_ai
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if !guard.dirty_gpu_rasters {
                return Ok(());
            }
            let bytes = guard.pack_for_gpu()?;
            guard.dirty_gpu_rasters = false;
            bytes
        };
        engine.set_custom_mask_raster_planes(&packed)?;
        Ok(())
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
        let plane_id = {
            let mut guard = self
                .doc
                .local_ai
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            guard.register_plane(width, height, alpha, origin)?
        };
        self.sync_custom_raster_planes_to_engine()?;
        Ok(plane_id)
    }

    /// Universal Auto-Subject mask (`Subject`):
    /// - Portrait photos (persons detected): RGB Guided-Filter-refined whole-person mask.
    /// - Non-portrait photos (pets, products, food, still-life, architecture):
    ///   `Depth Anything V2` foreground peak + center/color saliency prompts -> `SAM 2` -> RGB Guided Filter!
    pub fn compute_subject_mask(&mut self) -> Result<LocalAiMaskResult> {
        let _lease = self.cancel.enter(None)?;
        // Return cached subject for the current photo immediately if already computed.
        {
            let guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((plane_id, used_person, used_depth_sam2)) = guard.cached_subject {
                if let Some(plane) = guard.get_plane(plane_id) {
                    let (coverage, bbox_norm) =
                        summarize_alpha(plane.width, plane.height, &plane.alpha);
                    return Ok(LocalAiMaskResult {
                        plane_id,
                        origin: RasterMaskOrigin::Subject,
                        width: plane.width,
                        height: plane.height,
                        alpha: plane.alpha.clone(),
                        coverage,
                        bbox_norm,
                        used_person_semantics: used_person,
                        used_depth_sam2,
                    });
                }
            }
        }

        // Ensure portrait/scene Base analysis succeeds before deciding portrait vs Depth+SAM2.
        // Errors propagate cleanly so failed portrait analysis NEVER silently falls back to Depth+SAM2.
        self.ensure_base_analysis_for_local_masks()?;

        let guide = self.ensure_local_guide_rgb()?;
        let (gw, gh) = guide.dimensions();

        // Branch 1: Portrait / person photo -> Guided-Filter refined whole-person mask.
        if let Some(person_f32) = self.refined_person_alpha(&guide)? {
            let alpha = f32_to_u8_alpha(&person_f32);
            let (coverage, bbox_norm) = summarize_alpha(gw, gh, &alpha);
            let plane_id = self.register_custom_raster_mask(
                gw,
                gh,
                alpha.clone(),
                Some(RasterMaskOrigin::Subject),
            )?;
            {
                let mut guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
                guard.cached_subject = Some((plane_id, true, false));
            }
            return Ok(LocalAiMaskResult {
                plane_id,
                origin: RasterMaskOrigin::Subject,
                width: gw,
                height: gh,
                alpha,
                coverage,
                bbox_norm,
                used_person_semantics: true,
                used_depth_sam2: false,
            });
        }

        // Branch 2: Non-portrait universal subject -> Depth Anything V2 + saliency -> SAM 2 + Guided Filter!
        let depth = self.ensure_local_depth_map(&guide)?;
        let (prompts, fg_box) = derive_non_portrait_subject_prompts(&guide, &depth);
        let emb = self.ensure_local_sam2_embeddings(&guide)?;
        let models_dir = self.config.models()?.to_path_buf();

        let sam = self.tools.local_ai_models.sam2(&models_dir)?;
        let mut decode = |bounds| {
            sam.segment_with_guide_eps(
                &emb,
                &guide,
                &prompts,
                bounds,
                Sam2Segmenter::DEFAULT_LOGIT_THRESH,
                1.5e-3,
            )
        };
        let mut sam_res = decode(fg_box)?;
        let valid_area = 0.015..=0.94;
        let invalid_area = !valid_area.contains(&sam_res.coverage);
        // A saliency box can span several depth planes and include distant scenery
        // even at normal coverage. Retry only the decoder, keeping all point prompts.
        if fg_box.is_some() && (invalid_area || sam_res.iou < 0.5) {
            if let Ok(retry) = decode(None) {
                // Keep the original area fallback. For a plausible-sized mask require
                // a confident, tighter alternative that respects every inclusion/exclusion.
                let tighter = retry.iou >= 0.8
                    && retry.coverage < sam_res.coverage
                    && prompts.iter().all(|p| {
                        let x = ((p.x * gw as f32) as u32).min(gw - 1);
                        let y = ((p.y * gh as f32) as u32).min(gh - 1);
                        (retry.mask[(x, y)][0] > 127) == p.positive
                    });
                if valid_area.contains(&retry.coverage) && (invalid_area || tighter) {
                    sam_res = retry;
                }
            }
        }
        // Fine neural boundary matting (with RGB Guided Filter fallback) to tighten fur/micro-edges.
        let coarse: Vec<f32> = sam_res.mask.as_raw().iter().map(|&v| f32::from(v) / 255.0).collect();
        let cfg = MattingRefineConfig {
            fallback_radius: 4,
            fallback_eps: 8.0e-4,
            ..MattingRefineConfig::default()
        };
        let refiner = self.tools.local_ai_models.matting_refine(&models_dir);
        let (refined, _stats) = refine_mask_auto_with_config(refiner, &guide, &coarse, &cfg);
        let alpha = f32_to_u8_alpha(&refined);
        let (coverage, bbox_norm) = summarize_alpha(gw, gh, &alpha);
        let plane_id = self.register_custom_raster_mask(
            gw,
            gh,
            alpha.clone(),
            Some(RasterMaskOrigin::Subject),
        )?;
        {
            let mut guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            guard.cached_subject = Some((plane_id, false, true));
        }
        Ok(LocalAiMaskResult {
            plane_id,
            origin: RasterMaskOrigin::Subject,
            width: gw,
            height: gh,
            alpha,
            coverage,
            bbox_norm,
            used_person_semantics: false,
            used_depth_sam2: true,
        })
    }

    /// Smart Background mask (`Background = 1 - Subject`), working on BOTH portraits AND
    /// non-portrait photos (pets, products, food, still-life, architecture).
    pub fn compute_background_mask(&mut self) -> Result<LocalAiMaskResult> {
        let _lease = self.cancel.enter(None)?;
        {
            let guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(plane_id) = guard.cached_background {
                if let Some(plane) = guard.get_plane(plane_id) {
                    let (used_person, used_depth_sam2) =
                        guard.cached_subject.map_or((false, false), |(_, p, d)| (p, d));
                    let (coverage, bbox_norm) =
                        summarize_alpha(plane.width, plane.height, &plane.alpha);
                    return Ok(LocalAiMaskResult {
                        plane_id,
                        origin: RasterMaskOrigin::Background,
                        width: plane.width,
                        height: plane.height,
                        alpha: plane.alpha.clone(),
                        coverage,
                        bbox_norm,
                        used_person_semantics: used_person,
                        used_depth_sam2,
                    });
                }
            }
        }

        let subject = self.compute_subject_mask()?;
        let bg_alpha: Vec<u8> = subject.alpha.iter().map(|&v| 255u8.saturating_sub(v)).collect();
        let (coverage, bbox_norm) = summarize_alpha(subject.width, subject.height, &bg_alpha);
        let plane_id = self.register_custom_raster_mask(
            subject.width,
            subject.height,
            bg_alpha.clone(),
            Some(RasterMaskOrigin::Background),
        )?;
        {
            let mut guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            guard.cached_background = Some(plane_id);
        }
        Ok(LocalAiMaskResult {
            plane_id,
            origin: RasterMaskOrigin::Background,
            width: subject.width,
            height: subject.height,
            alpha: bg_alpha,
            coverage,
            bbox_norm,
            used_person_semantics: subject.used_person_semantics,
            used_depth_sam2: subject.used_depth_sam2,
        })
    }

    /// Refined AI Sky mask (`Sky`):
    /// Upper-frame sky luminance/chromaticity + `Depth Anything V2` far-plane prior +
    /// top-connected component flood + person subtraction + 2-stage RGB Guided Filter so sky masks
    /// hug trees, buildings, and hair cleanly.
    pub fn compute_sky_mask(&mut self) -> Result<LocalAiMaskResult> {
        let _lease = self.cancel.enter(None)?;
        {
            let guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(plane_id) = guard.cached_sky {
                if let Some(plane) = guard.get_plane(plane_id) {
                    let (coverage, bbox_norm) =
                        summarize_alpha(plane.width, plane.height, &plane.alpha);
                    return Ok(LocalAiMaskResult {
                        plane_id,
                        origin: RasterMaskOrigin::Sky,
                        width: plane.width,
                        height: plane.height,
                        alpha: plane.alpha.clone(),
                        coverage,
                        bbox_norm,
                        used_person_semantics: self.doc.analysis.is_some(),
                        used_depth_sam2: false,
                    });
                }
            }
        }

        self.ensure_base_analysis_for_local_masks()?;

        let guide = self.ensure_local_guide_rgb()?;
        let (gw, gh) = guide.dimensions();
        let depth = self.ensure_local_depth_map(&guide)?;
        let person_alpha = self.refined_person_alpha(&guide)?;
        let used_person = person_alpha.is_some();
        let sky_alpha = compute_refined_sky_alpha(&guide, &depth, person_alpha.as_deref());
        let (coverage, bbox_norm) = summarize_alpha(gw, gh, &sky_alpha);
        let plane_id = self.register_custom_raster_mask(
            gw,
            gh,
            sky_alpha.clone(),
            Some(RasterMaskOrigin::Sky),
        )?;
        {
            let mut guard = self.doc.local_ai.lock().unwrap_or_else(|p| p.into_inner());
            guard.cached_sky = Some(plane_id);
        }
        Ok(LocalAiMaskResult {
            plane_id,
            origin: RasterMaskOrigin::Sky,
            width: gw,
            height: gh,
            alpha: sky_alpha,
            coverage,
            bbox_norm,
            used_person_semantics: used_person,
            used_depth_sam2: false,
        })
    }

    fn ensure_local_scene_seg(&mut self, guide: &RgbImage) -> Result<SceneSegOutput> {
        {
            let guard = self
                .doc
                .local_ai
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(out) = &guard.scene_seg_out {
                return Ok(out.clone());
            }
        }
        self.configure_ai_runtime()?;
        let models_dir = self.config.models()?.to_path_buf();
        let result = self.tools.local_ai_models.scene_seg(&models_dir)?.segment(guide);
        self.tools.local_ai_models.scene_seg = None;
        let out = result?;
        let mut guard = self
            .doc
            .local_ai
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.scene_seg_out = Some(out.clone());
        Ok(out)
    }

    /// Detect which of the 12 scene & pet classes are present in the currently loaded photo
    /// (`min_coverage`, e.g. `0.015` = 1.5% of image area), sorted descending by coverage.
    pub fn detect_scene_pet_classes(&mut self, min_coverage: f32) -> Result<Vec<(SceneClass, f32)>> {
        let _lease = self.cancel.enter(None)?;
        let guide = self.ensure_local_guide_rgb()?;
        let out = self.ensure_local_scene_seg(&guide)?;
        Ok(out.detected_classes(min_coverage))
    }

    /// Compute a Guided-Filter refined local raster mask for one or more 12-class Scene/Pet
    /// targets (e.g. `&[SceneClass::Vegetation]`, `&[SceneClass::Architecture]`, `&[SceneClass::Cat, SceneClass::Dog]`).
    pub fn compute_scene_pet_mask(&mut self, classes: &[SceneClass]) -> Result<LocalAiMaskResult> {
        let _lease = self.cancel.enter(None)?;
        ensure!(
            !classes.is_empty(),
            "compute_scene_pet_mask requires at least one SceneClass"
        );
        let guide = self.ensure_local_guide_rgb()?;
        let (gw, gh) = guide.dimensions();
        let out = self.ensure_local_scene_seg(&guide)?;
        let is_pet_only = !classes.is_empty()
            && classes
                .iter()
                .all(|c| matches!(c, SceneClass::Cat | SceneClass::Dog));
        let alpha = if is_pet_only {
            let coarse = out.project_classes_f32(classes, gw, gh);
            let cfg = MattingRefineConfig {
                fallback_radius: SCENE_GUIDED_RADIUS,
                fallback_eps: SCENE_GUIDED_EPS,
                ..MattingRefineConfig::default()
            };
            let refiner = self
                .config
                .models()
                .ok()
                .map(Path::to_path_buf)
                .and_then(|dir| self.tools.local_ai_models.matting_refine(&dir));
            let (refined, _stats) = refine_mask_auto_with_config(refiner, &guide, &coarse, &cfg);
            f32_to_u8_alpha(&refined)
        } else {
            out.classes_mask_refined(&guide, classes, SCENE_GUIDED_RADIUS, SCENE_GUIDED_EPS)
                .into_raw()
        };
        let (coverage, bbox_norm) = summarize_alpha(gw, gh, &alpha);
        let origin = if classes == [SceneClass::Sky] {
            RasterMaskOrigin::Sky
        } else {
            let bits = classes
                .iter()
                .fold(0u16, |acc, c| acc | (1u16 << (c.as_usize() as u32)));
            RasterMaskOrigin::SceneClasses(bits)
        };
        let plane_id = self.register_custom_raster_mask(gw, gh, alpha.clone(), Some(origin))?;
        Ok(LocalAiMaskResult {
            plane_id,
            origin,
            width: gw,
            height: gh,
            alpha,
            coverage,
            bbox_norm,
            used_person_semantics: false,
            used_depth_sam2: false,
        })
    }

    /// Interactive SAM 2 Smart Object local mask (`SmartObject`):
    /// Accepts source-normalized `[0, 1]` positive/negative `Sam2Point` clicks and/or a `[x1, y1, x2, y2]` box,
    /// reuses cached per-photo `SAM 2` embeddings, refines edges with Fast 3-channel RGB Guided Filter,
    /// and registers the resulting soft alpha plane so it can be inserted into any `CustomMaskSlot`
    /// (supporting feather, invert, amount/opacity, AND further Add/Subtract brush strokes!).
    pub fn segment_local_object(
        &mut self,
        points: &[Sam2Point],
        box_norm: Option<[f32; 4]>,
    ) -> Result<LocalAiMaskResult> {
        let _lease = self.cancel.enter(None)?;
        ensure!(
            !points.is_empty() || box_norm.is_some(),
            "segment_local_object requires at least one point or box prompt"
        );
        let guide = self.ensure_local_guide_rgb()?;
        let (gw, gh) = guide.dimensions();
        let emb = self.ensure_local_sam2_embeddings(&guide)?;
        let models_dir = self.config.models()?.to_path_buf();
        let sam_res = self.tools.local_ai_models.sam2(&models_dir)?.segment_with_guide(
            &emb,
            &guide,
            points,
            box_norm,
            Sam2Segmenter::DEFAULT_LOGIT_THRESH,
        )?;
        let alpha = sam_res.mask.into_raw();
        let (coverage, bbox_norm) = summarize_alpha(gw, gh, &alpha);
        let plane_id = self.register_custom_raster_mask(
            gw,
            gh,
            alpha.clone(),
            Some(RasterMaskOrigin::SmartObject),
        )?;
        Ok(LocalAiMaskResult {
            plane_id,
            origin: RasterMaskOrigin::SmartObject,
            width: gw,
            height: gh,
            alpha,
            coverage,
            bbox_norm,
            used_person_semantics: false,
            used_depth_sam2: true,
        })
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
            for &a in &plane.alpha {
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
            .is_some()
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
            .is_some_and(|p| p.origin == expected_origin)
    }

    pub fn restore_smart_object_plane(
        &mut self,
        plane_id: u16,
        pos_points: &[[f32; 2]],
        neg_points: &[[f32; 2]],
        box_xyxy: Option<[f32; 4]>,
    ) -> Result<()> {
        let mut points: Vec<Sam2Point> = Vec::with_capacity(pos_points.len() + neg_points.len());
        for &[x, y] in pos_points {
            points.push(Sam2Point { x, y, positive: true });
        }
        for &[x, y] in neg_points {
            points.push(Sam2Point { x, y, positive: false });
        }
        if points.is_empty() && box_xyxy.is_none() {
            return Ok(());
        }
        let _lease = self.cancel.enter(None)?;
        let guide = self.ensure_local_guide_rgb()?;
        let (gw, gh) = guide.dimensions();
        let emb = self.ensure_local_sam2_embeddings(&guide)?;
        let models_dir = self.config.models()?.to_path_buf();
        let sam_res = self.tools.local_ai_models.sam2(&models_dir)?.segment_with_guide(
            &emb,
            &guide,
            &points,
            box_xyxy,
            Sam2Segmenter::DEFAULT_LOGIT_THRESH,
        )?;
        let alpha = sam_res.mask.into_raw();
        {
            let mut guard = self
                .doc
                .local_ai
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(existing) = guard.planes.iter_mut().find(|p| p.plane_id == plane_id) {
                existing.width = gw;
                existing.height = gh;
                existing.alpha = alpha;
                existing.origin = Some(RasterMaskOrigin::SmartObject);
            } else {
                guard.planes.push(RegisteredRasterPlane {
                    plane_id,
                    width: gw,
                    height: gh,
                    alpha,
                    origin: Some(RasterMaskOrigin::SmartObject),
                });
                guard.next_plane_id = guard.next_plane_id.max(plane_id.saturating_add(1));
            }
            guard.dirty_gpu_rasters = true;
        }
        self.sync_custom_raster_planes_to_engine()?;
        Ok(())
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
                            if classes.is_empty() {
                                continue;
                            }
                            self.compute_scene_pet_mask(&classes)?
                        }
                        RasterMaskOrigin::SmartObject => continue,
                    };
                    *plane_id = res.plane_id;
                    if !recomputed.contains(origin) {
                        recomputed.push(*origin);
                    }
                }
            }
        }
        self.sync_custom_raster_planes_to_engine()?;
        Ok(recomputed)
    }
}
