//! Tiled neural boundary matting refiner (`MattingRefiner`) with automatic RGB Guided Filter
//! fallback when `models/custom/matting_refine.onnx` is not yet deployed.
//!
//! Shared cleanly by AI Remove (foreground/passerby edge matting) and Local Masks
//! (portrait, hair, garment, pet, sky, and smart-object soft boundaries):
//! - Skips pure interior (`min_u8 > 245`) and pure exterior (`max_u8 < 10`) tiles in 0 ms.
//! - Runs ONLY boundary tiles (`max_u8 >= 10 && min_u8 <= 245`) in batched `256x256` ONNX calls.
//! - Blends overlapping tiles (`overlap = 32`) with C1-continuous raised-cosine feather weights.
//! - Supports automatic two-stage high-resolution refinement when `max(w, h) > 2048`.

use std::f32::consts::PI;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use image::{GrayImage, RgbImage};
use ndarray::Array4;
use ort::session::Session;
use ort::value::{TensorElementType, ValueType};

use crate::guided_filter::{fast_guided_filter_mask, resize_mask_bilinear_f32};
use crate::session::SessionRunExt;

pub const MODEL_FILENAME: &str = "matting_refine.onnx";
pub const TILE_SIZE: usize = 256;
pub const DEFAULT_TILE_OVERLAP: usize = 32;
pub const ACTIVE_ALPHA_MIN_U8: u8 = 10;
pub const ACTIVE_ALPHA_MAX_U8: u8 = 245;
pub const HIGH_RES_STAGE2_THRESHOLD: u32 = 2048;
pub const STAGE1_MAX_LONG_EDGE: u32 = 1536;

/// Runtime configuration for tiled boundary matting refinement and guided-filter fallback.
#[derive(Debug, Clone, Copy)]
pub struct MattingRefineConfig {
    /// Overlap between neighboring `256x256` tiles in pixels (clamped to `0..=TILE_SIZE / 2`).
    pub overlap: usize,
    /// Maximum number of active boundary tiles submitted per ONNX Runtime batch call.
    pub max_batch_tiles: usize,
    /// When `max(w, h) > HIGH_RES_STAGE2_THRESHOLD`, first refine at `<= STAGE1_MAX_LONG_EDGE`
    /// to snap wide coarse offsets, then refine native boundary tiles at full resolution.
    pub two_stage_high_res: bool,
    /// Guided-filter radius used when falling back without neural weights.
    pub fallback_radius: usize,
    /// Guided-filter regularization epsilon used when falling back without neural weights.
    pub fallback_eps: f32,
}

impl Default for MattingRefineConfig {
    fn default() -> Self {
        Self {
            overlap: DEFAULT_TILE_OVERLAP,
            max_batch_tiles: 32,
            two_stage_high_res: true,
            fallback_radius: 12,
            fallback_eps: 1e-4,
        }
    }
}

/// Diagnostic execution summary returned alongside a refined mask.
#[derive(Debug, Clone, Copy, Default)]
pub struct MattingRefineStats {
    pub used_neural: bool,
    pub stages: u8,
    pub total_tiles: usize,
    pub active_tiles: usize,
}

/// Batched tiled neural boundary matting refiner backed by ONNX Runtime.
pub struct MattingRefiner {
    session: Session,
    model_path: PathBuf,
}

impl MattingRefiner {
    /// Load `matting_refine.onnx`, preferring platform GPU acceleration unless `PM_AI_CPU=1`.
    pub fn new(model_path: impl AsRef<Path>) -> Result<Self> {
        Self::load(model_path.as_ref(), false)
    }

    /// Load `matting_refine.onnx` strictly on CPU execution provider.
    pub fn new_cpu(model_path: impl AsRef<Path>) -> Result<Self> {
        Self::load(model_path.as_ref(), true)
    }

    /// Attempt to load `models/custom/matting_refine.onnx` underneath `models_dir`.
    /// Returns `None` cleanly when the optional neural weights are not yet deployed.
    pub fn try_load_from_models_dir(models_dir: &Path) -> Option<Self> {
        let path = resolve_optional_model_path(models_dir)?;
        match Self::new(&path) {
            Ok(refiner) => Some(refiner),
            Err(err) => {
                eprintln!(
                    "[pm-ai] matting_refine load failed at {}, falling back to guided filter: {err:#}",
                    path.display()
                );
                None
            }
        }
    }

    pub fn model_path(&self) -> &Path {
        &self.model_path
    }

    fn load(path: &Path, cpu: bool) -> Result<Self> {
        let path_str = path
            .to_str()
            .with_context(|| format!("non-UTF-8 matting refiner path: {}", path.display()))?;
        let (session, _) = crate::session::pm_session_with_ep_assignments(path_str, cpu)?;
        validate_session_contract(&session)?;
        Ok(Self {
            session,
            model_path: path.to_path_buf(),
        })
    }

    /// Refine a continuous `[0, 1]` coarse alpha plane (`w * h`) aligned with `guide_rgb`.
    pub fn refine_mask(
        &mut self,
        guide_rgb: &RgbImage,
        coarse_mask: &[f32],
        cfg: &MattingRefineConfig,
    ) -> Result<(Vec<f32>, MattingRefineStats)> {
        let (w_u32, h_u32) = guide_rgb.dimensions();
        let (w, h) = (w_u32 as usize, h_u32 as usize);
        let n = w * h;
        ensure!(
            n > 0 && coarse_mask.len() == n,
            "matting_refine mask size mismatch: expected {n} ({w}x{h}), got {}",
            coarse_mask.len()
        );

        let long_edge = w_u32.max(h_u32);
        if cfg.two_stage_high_res && long_edge > HIGH_RES_STAGE2_THRESHOLD {
            let scale = STAGE1_MAX_LONG_EDGE as f64 / long_edge as f64;
            let sw = ((w_u32 as f64 * scale).round() as u32).max(TILE_SIZE as u32);
            let sh = ((h_u32 as f64 * scale).round() as u32).max(TILE_SIZE as u32);
            let s1_rgb =
                image::imageops::resize(guide_rgb, sw, sh, image::imageops::FilterType::Triangle);
            let s1_coarse = resize_plane_bilinear(coarse_mask, w, h, sw as usize, sh as usize);
            let (s1_refined, s1_stats) = self.refine_single_stage(&s1_rgb, &s1_coarse, cfg)?;
            let s2_coarse = resize_plane_bilinear(&s1_refined, sw as usize, sh as usize, w, h);
            let (s2_refined, s2_stats) = self.refine_single_stage(guide_rgb, &s2_coarse, cfg)?;
            return Ok((
                s2_refined,
                MattingRefineStats {
                    used_neural: true,
                    stages: 2,
                    total_tiles: s1_stats.total_tiles + s2_stats.total_tiles,
                    active_tiles: s1_stats.active_tiles + s2_stats.active_tiles,
                },
            ));
        }

        self.refine_single_stage(guide_rgb, coarse_mask, cfg)
    }

    /// Refine an 8-bit `GrayImage` mask aligned with `guide_rgb` (bilinearly resized if needed).
    pub fn refine_gray(
        &mut self,
        guide_rgb: &RgbImage,
        coarse_mask: &GrayImage,
        cfg: &MattingRefineConfig,
    ) -> Result<(GrayImage, MattingRefineStats)> {
        let (w, h) = guide_rgb.dimensions();
        let coarse = resize_mask_bilinear_f32(coarse_mask, w, h);
        let (refined, stats) = self.refine_mask(guide_rgb, &coarse, cfg)?;
        Ok((plane_f32_to_gray(&refined, w, h), stats))
    }

    fn refine_single_stage(
        &mut self,
        guide_rgb: &RgbImage,
        coarse_mask: &[f32],
        cfg: &MattingRefineConfig,
    ) -> Result<(Vec<f32>, MattingRefineStats)> {
        let (w_u32, h_u32) = guide_rgb.dimensions();
        let (w, h) = (w_u32 as usize, h_u32 as usize);
        let overlap = cfg.overlap.min(TILE_SIZE / 2);
        let max_batch = cfg.max_batch_tiles.max(1);

        let ys = tile_origins(h, TILE_SIZE, overlap);
        let xs = tile_origins(w, TILE_SIZE, overlap);
        let total_tiles = ys.len() * xs.len();

        let mut active_tiles: Vec<(usize, usize, usize, usize)> = Vec::new();
        let mut skipped_tiles: Vec<(usize, usize, usize, usize)> = Vec::new();

        for (yi, &y0) in ys.iter().enumerate() {
            for (xi, &x0) in xs.iter().enumerate() {
                if is_tile_active(coarse_mask, w, h, x0, y0) {
                    active_tiles.push((yi, xi, x0, y0));
                } else {
                    skipped_tiles.push((yi, xi, x0, y0));
                }
            }
        }

        if active_tiles.is_empty() {
            let out = coarse_mask.iter().map(|v| v.clamp(0.0, 1.0)).collect();
            return Ok((
                out,
                MattingRefineStats {
                    used_neural: true,
                    stages: 1,
                    total_tiles,
                    active_tiles: 0,
                },
            ));
        }

        let rgb_raw = guide_rgb.as_raw();
        let tile_pixels = TILE_SIZE * TILE_SIZE;
        let mut tile_preds: Vec<Vec<f32>> = Vec::with_capacity(active_tiles.len());

        for chunk in active_tiles.chunks(max_batch) {
            let bs = chunk.len();
            let mut input = Array4::<f32>::zeros((bs, 4, TILE_SIZE, TILE_SIZE));
            for (bi, &(_, _, x0, y0)) in chunk.iter().enumerate() {
                for ty in 0..TILE_SIZE {
                    let sy = reflect_index(y0 + ty, h);
                    let row_off = sy * w;
                    for tx in 0..TILE_SIZE {
                        let sx = reflect_index(x0 + tx, w);
                        let idx = row_off + sx;
                        let rgb_off = idx * 3;
                        input[[bi, 0, ty, tx]] = f32::from(rgb_raw[rgb_off]) * (1.0 / 255.0);
                        input[[bi, 1, ty, tx]] = f32::from(rgb_raw[rgb_off + 1]) * (1.0 / 255.0);
                        input[[bi, 2, ty, tx]] = f32::from(rgb_raw[rgb_off + 2]) * (1.0 / 255.0);
                        input[[bi, 3, ty, tx]] = coarse_mask[idx].clamp(0.0, 1.0);
                    }
                }
            }

            let val = ort::value::Value::from_array(input)
                .map_err(|e| anyhow::anyhow!("matting_refine input tensor: {e:?}"))?;
            let batch_out: Vec<f32> = self.session.run_shrunk(
                ort::inputs!["x" => val],
                |e| anyhow::anyhow!("matting_refine run: {e:?}"),
                |outputs| {
                    let out_val = outputs
                        .get("alpha")
                        .context("matting_refine missing output tensor 'alpha'")?;
                    let (shape, data) = out_val
                        .try_extract_tensor::<f32>()
                        .map_err(|e| anyhow::anyhow!("matting_refine extract alpha: {e:?}"))?;
                    let expected = [bs as i64, 1, TILE_SIZE as i64, TILE_SIZE as i64];
                    ensure!(
                        shape.iter().copied().eq(expected),
                        "matting_refine output shape mismatch: expected {expected:?}, got {shape:?}"
                    );
                    ensure!(
                        data.len() == bs * tile_pixels && data.iter().all(|v| v.is_finite()),
                        "matting_refine output contains non-finite values or unexpected length"
                    );
                    Ok(data.to_vec())
                },
            )?;

            for bi in 0..bs {
                let start = bi * tile_pixels;
                tile_preds.push(batch_out[start..start + tile_pixels].to_vec());
            }
        }

        // Raised-cosine 1D feather tables per grid axis (1.0 on outer image borders).
        let wy_table: Vec<Vec<f32>> = (0..ys.len())
            .map(|yi| feather_1d(TILE_SIZE, yi > 0, yi + 1 < ys.len(), overlap))
            .collect();
        let wx_table: Vec<Vec<f32>> = (0..xs.len())
            .map(|xi| feather_1d(TILE_SIZE, xi > 0, xi + 1 < xs.len(), overlap))
            .collect();

        let mut acc_val = vec![0.0_f32; w * h];
        let mut acc_w = vec![0.0_f32; w * h];

        for (&(yi, xi, x0, y0), pred) in active_tiles.iter().zip(tile_preds.iter()) {
            let wy = &wy_table[yi];
            let wx = &wx_table[xi];
            let max_ty = TILE_SIZE.min(h.saturating_sub(y0));
            let max_tx = TILE_SIZE.min(w.saturating_sub(x0));
            for ty in 0..max_ty {
                let gy = y0 + ty;
                let dst_row = gy * w;
                let src_row = ty * TILE_SIZE;
                let fy = wy[ty];
                for tx in 0..max_tx {
                    let gx = x0 + tx;
                    let weight = fy * wx[tx];
                    let gi = dst_row + gx;
                    acc_val[gi] += pred[src_row + tx].clamp(0.0, 1.0) * weight;
                    acc_w[gi] += weight;
                }
            }
        }

        // Blend skipped uniform tiles in overlap zones with untouched coarse values so transitions
        // between active boundary tiles and skipped uniform tiles remain C1-continuous.
        for &(yi, xi, x0, y0) in &skipped_tiles {
            let wy = &wy_table[yi];
            let wx = &wx_table[xi];
            let max_ty = TILE_SIZE.min(h.saturating_sub(y0));
            let max_tx = TILE_SIZE.min(w.saturating_sub(x0));
            for ty in 0..max_ty {
                let gy = y0 + ty;
                let dst_row = gy * w;
                let fy = wy[ty];
                for tx in 0..max_tx {
                    let gx = x0 + tx;
                    let weight = fy * wx[tx];
                    let gi = dst_row + gx;
                    acc_val[gi] += coarse_mask[gi].clamp(0.0, 1.0) * weight;
                    acc_w[gi] += weight;
                }
            }
        }

        let mut out = vec![0.0_f32; w * h];
        for i in 0..(w * h) {
            out[i] = if acc_w[i] > 1e-6 {
                (acc_val[i] / acc_w[i]).clamp(0.0, 1.0)
            } else {
                coarse_mask[i].clamp(0.0, 1.0)
            };
        }

        Ok((
            out,
            MattingRefineStats {
                used_neural: true,
                stages: 1,
                total_tiles,
                active_tiles: active_tiles.len(),
            },
        ))
    }
}

/// Shared automatic mask refinement entry point for both AI Remove and Local Masks.
///
/// Uses the tiled neural `MattingRefiner` when loaded, and falls back seamlessly to
/// `pm_ai::guided_filter::fast_guided_filter_mask` when `refiner` is `None` or fails.
pub fn refine_mask_auto(
    refiner: Option<&mut MattingRefiner>,
    guide_rgb: &RgbImage,
    coarse_mask: &[f32],
) -> Vec<f32> {
    refine_mask_auto_with_config(refiner, guide_rgb, coarse_mask, &MattingRefineConfig::default()).0
}

/// Shared automatic mask refinement entry point returning both the refined mask and telemetry.
pub fn refine_mask_auto_with_config(
    refiner: Option<&mut MattingRefiner>,
    guide_rgb: &RgbImage,
    coarse_mask: &[f32],
    cfg: &MattingRefineConfig,
) -> (Vec<f32>, MattingRefineStats) {
    if let Some(neural) = refiner {
        match neural.refine_mask(guide_rgb, coarse_mask, cfg) {
            Ok(result) => return result,
            Err(err) => {
                eprintln!(
                    "[pm-ai] matting_refine inference failed, falling back to guided filter: {err:#}"
                );
            }
        }
    }
    let refined =
        fast_guided_filter_mask(guide_rgb, coarse_mask, cfg.fallback_radius, cfg.fallback_eps);
    (
        refined,
        MattingRefineStats {
            used_neural: false,
            stages: 1,
            total_tiles: 0,
            active_tiles: 0,
        },
    )
}

/// Convenience `GrayImage` wrapper around `refine_mask_auto` (bilinearly resizes if needed).
pub fn refine_gray_auto(
    refiner: Option<&mut MattingRefiner>,
    guide_rgb: &RgbImage,
    coarse_mask: &GrayImage,
) -> GrayImage {
    refine_gray_auto_with_config(refiner, guide_rgb, coarse_mask, &MattingRefineConfig::default()).0
}

/// Convenience `GrayImage` wrapper around `refine_mask_auto_with_config`.
pub fn refine_gray_auto_with_config(
    refiner: Option<&mut MattingRefiner>,
    guide_rgb: &RgbImage,
    coarse_mask: &GrayImage,
    cfg: &MattingRefineConfig,
) -> (GrayImage, MattingRefineStats) {
    let (w, h) = guide_rgb.dimensions();
    let coarse = resize_mask_bilinear_f32(coarse_mask, w, h);
    let (refined, stats) = refine_mask_auto_with_config(refiner, guide_rgb, &coarse, cfg);
    (plane_f32_to_gray(&refined, w, h), stats)
}

/// Locate an optional `matting_refine.onnx` under `models_dir` without erroring when absent.
pub fn resolve_optional_model_path(models_dir: &Path) -> Option<PathBuf> {
    let candidates = [
        crate::model_paths::resolve_model_file(models_dir, MODEL_FILENAME),
        models_dir.join("custom").join(MODEL_FILENAME),
        models_dir.join(MODEL_FILENAME),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

fn validate_session_contract(session: &Session) -> Result<()> {
    ensure!(
        !session.inputs().is_empty() && !session.outputs().is_empty(),
        "matting_refine ONNX requires at least one input and one output"
    );
    let inp = &session.inputs()[0];
    ensure!(
        inp.name() == "x",
        "matting_refine input name mismatch: expected 'x', got '{}'",
        inp.name()
    );
    ensure!(
        matches!(
            inp.dtype(),
            ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32
                    && shape.len() == 4
                    && shape[1] == 4
                    && shape[2] == TILE_SIZE as i64
                    && shape[3] == TILE_SIZE as i64
        ),
        "matting_refine input 'x' must be F32 [B, 4, {TILE_SIZE}, {TILE_SIZE}]"
    );
    let out = &session.outputs()[0];
    ensure!(
        matches!(
            out.dtype(),
            ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32
                    && shape.len() == 4
                    && shape[1] == 1
                    && shape[2] == TILE_SIZE as i64
                    && shape[3] == TILE_SIZE as i64
        ),
        "matting_refine output 'alpha' must be F32 [B, 1, {TILE_SIZE}, {TILE_SIZE}]"
    );
    Ok(())
}

fn tile_origins(length: usize, tile: usize, overlap: usize) -> Vec<usize> {
    if length <= tile {
        return vec![0];
    }
    let step = tile.saturating_sub(overlap).max(1);
    let mut origins = Vec::new();
    let mut pos = 0usize;
    let last = length - tile;
    while pos < last {
        origins.push(pos);
        pos += step;
    }
    if origins.last().copied() != Some(last) {
        origins.push(last);
    }
    origins
}

fn is_tile_active(coarse: &[f32], w: usize, h: usize, x0: usize, y0: usize) -> bool {
    let mut t_min = 255u8;
    let mut t_max = 0u8;
    let y1 = (y0 + TILE_SIZE).min(h);
    let x1 = (x0 + TILE_SIZE).min(w);
    for y in y0..y1 {
        let row = y * w;
        for x in x0..x1 {
            let v = (coarse[row + x].clamp(0.0, 1.0) * 255.0).round() as u8;
            if v < t_min {
                t_min = v;
            }
            if v > t_max {
                t_max = v;
            }
            if t_max >= ACTIVE_ALPHA_MIN_U8 && t_min <= ACTIVE_ALPHA_MAX_U8 {
                return true;
            }
        }
    }
    false
}

fn reflect_index(idx: usize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if idx < len {
        return idx;
    }
    let period = 2 * (len - 1);
    let m = idx % period;
    if m < len {
        m
    } else {
        period - m
    }
}

fn feather_1d(len: usize, has_prev: bool, has_next: bool, overlap: usize) -> Vec<f32> {
    let mut w = vec![1.0_f32; len];
    let ov = overlap.min(len / 2);
    if ov == 0 {
        return w;
    }
    let denom = (ov.saturating_sub(1)).max(1) as f32;
    for i in 0..ov {
        let t = i as f32 / denom;
        let ramp = (0.5 - 0.5 * (PI * t).cos()).max(1e-4);
        if has_prev {
            w[i] = ramp;
        }
        if has_next {
            w[len - 1 - i] = ramp;
        }
    }
    w
}

fn resize_plane_bilinear(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    if dw == 0 || dh == 0 {
        return Vec::new();
    }
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    if sw == 0 || sh == 0 {
        return vec![0.0_f32; dw * dh];
    }
    let mut out = vec![0.0_f32; dw * dh];
    let scale_x = sw as f32 / dw as f32;
    let scale_y = sh as f32 / dh as f32;
    let max_sx = (sw - 1) as f32;
    let max_sy = (sh - 1) as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = fy - y0 as f32;
        let r0 = y0 * sw;
        let r1 = y1 * sw;
        let drow = y * dw;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = fx - x0 as f32;
            let top = src[r0 + x0] + (src[r0 + x1] - src[r0 + x0]) * tx;
            let bot = src[r1 + x0] + (src[r1 + x1] - src[r1 + x0]) * tx;
            out[drow + x] = (top + (bot - top) * ty).clamp(0.0, 1.0);
        }
    }
    out
}

fn plane_f32_to_gray(plane: &[f32], w: u32, h: u32) -> GrayImage {
    let raw: Vec<u8> = plane
        .iter()
        .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect();
    GrayImage::from_raw(w, h, raw).unwrap_or_else(|| GrayImage::new(w, h))
}
