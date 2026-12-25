use std::sync::Arc;

use anyhow::Result;
use pm_ai::retouch_endpoint::SourceRgb;
use rayon::prelude::*;

use crate::retouch::dsp::{bilinear, resize_roi_from_rgb};
use crate::retouch::gpu_compose::{add_hd_roi_hf_into_patch, high_res_stage_detail};
use crate::retouch::registry::{has_active_earlier_dep, StageId, COUNT};
use crate::retouch::{stage_input_ordered, Cache, SparseSubParams, DELTA_MEMORY_BYTES};

/// Fast bilinear crop+resize of an ROI from the live cascaded `running_rgb` buffer,
/// shared zero-dependency ROI cache, or streaming ordered fallback for giant >20MP exports.
pub(in crate::retouch) fn resized_source_for_stage(
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    running_rgb: Option<&[f32]>,
    rect: [u32; 4],
    edge: usize,
) -> Result<Arc<SourceRgb>> {
    // Hyq and Qyd share the 512px head rect with Qyg. A crop left by a
    // previous render must not change which source these models sample.
    let hd = StageId::from_index(stage)
        .filter(|id| id.supports_native_hd_roi())
        .and_then(|_| cache.native_hd_roi_inputs.get(&(rect, edge)));
    if let Some(full_rgb) = running_rgb {
        let full_w = cache.base.width as usize;
        if let (Some(hd_base), Some(base_rgb)) = (hd, cache.base_rgb_f32.as_deref()) {
            return Ok(Arc::new(compose_hd_running_roi_with_sub(
                cache, stage, strengths, sub, full_rgb, base_rgb, full_w, hd_base, rect, edge,
            )?));
        }
        return Ok(Arc::new(resize_roi_from_rgb(full_rgb, full_w, rect, edge)?));
    }
    let has_dep = has_active_earlier_dep(stage, strengths);
    if !has_dep {
        if let Some(hd) = hd {
            return Ok(hd.clone());
        }
        if let Some(cached) = cache.roi_inputs.get(&(rect, edge)) {
            return Ok(cached.clone());
        }
        let input = if let Some(base_rgb) = &cache.base_rgb_f32 {
            resize_roi_from_rgb(base_rgb, cache.base.width as usize, rect, edge)?
        } else {
            let len = (cache.base.width as usize)
                .saturating_mul(cache.base.height as usize)
                .saturating_mul(3);
            resize_base_roi(cache, rect, edge, len.saturating_mul(4) <= DELTA_MEMORY_BYTES)?
        };
        let arc = Arc::new(input);
        cache.roi_inputs.insert((rect, edge), arc.clone());
        return Ok(arc);
    }

    // Streaming ordered cascade fallback for giant >20MP exports where full-frame f32 RGB
    // exceeds DELTA_MEMORY_BYTES. Applies every earlier stage in `EXEC_ORDER` (both Tiled
    // and Sparse ROI stages) row-by-row.
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let mut pixels = vec![0.0f32; edge * edge * 3];
    let mut out_idx = 0usize;
    for y in 0..edge {
        let fy = ((y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5).clamp(0.0, (rh - 1) as f64);
        let iy = fy.floor() as u32;
        let row_y0 = t + iy;
        let row_y1 = (row_y0 + 2).min(b);
        let rows_rgb = stage_input_ordered(
            &cache.base,
            &mut cache.stages,
            &mut cache.skin_masks,
            strengths,
            sub,
            stage,
            [l, row_y0, r, row_y1],
        )?
        .pixels()
        .to_vec();
        let row_height = (row_y1 - row_y0) as usize;
        for x in 0..edge {
            let fx = (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
            for c in 0..3 {
                pixels[out_idx] = bilinear(fx, fy - iy as f64, rw, row_height, |px, py| {
                    rows_rgb[(py * rw + px) * 3 + c]
                });
                out_idx += 1;
            }
        }
    }
    let arc = Arc::new(SourceRgb::new(edge, edge, pixels)?);
    if !has_dep {
        cache.roi_inputs.insert((rect, edge), arc.clone());
    }
    Ok(arc)
}

/// Transfer upstream canonical deltas (plus super-resolved `Blemish` high-frequency residual when
/// active) onto a native full-resolution L1 crop so downstream HD ROI stages (e.g. `Qyg` 512px)
/// keep crisp pinpoint highlights while respecting earlier face-skin edits.
#[allow(clippy::too_many_arguments)]
pub(in crate::retouch) fn compose_hd_running_roi(
    cache: &Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    running_rgb: &[f32],
    base_rgb: &[f32],
    full_w: usize,
    hd_base: &SourceRgb,
    rect: [u32; 4],
    edge: usize,
) -> Result<SourceRgb> {
    compose_hd_running_roi_with_sub(
        cache,
        stage,
        strengths,
        SparseSubParams::default(),
        running_rgb,
        base_rgb,
        full_w,
        hd_base,
        rect,
        edge,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::retouch) fn compose_hd_running_roi_with_sub(
    cache: &Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    running_rgb: &[f32],
    base_rgb: &[f32],
    full_w: usize,
    hd_base: &SourceRgb,
    rect: [u32; 4],
    edge: usize,
) -> Result<SourceRgb> {
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    anyhow::ensure!(
        rw > 0 && rh > 0 && hd_base.width() == edge && hd_base.height() == edge,
        "invalid HD running ROI geometry"
    );
    let mut pixels = hd_base.pixels().to_vec();
    let xs: Vec<(usize, usize, f32)> = (0..edge)
        .map(|x| {
            let fx = ((x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5)
                .clamp(0.0, (rw - 1) as f64);
            let ix = fx.floor() as usize;
            (
                l as usize + ix,
                l as usize + (ix + 1).min(rw - 1),
                (fx - ix as f64) as f32,
            )
        })
        .collect();
    pixels
        .par_chunks_exact_mut(edge * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5)
                .clamp(0.0, (rh - 1) as f64);
            let iy = fy.floor() as usize;
            let ty = (fy - iy as f64) as f32;
            let y0 = (t as usize + iy) * full_w;
            let y1 = (t as usize + (iy + 1).min(rh - 1)) * full_w;
            for (x, &(x0, x1, tx)) in xs.iter().enumerate() {
                for c in 0..3 {
                    let d_at = |p: usize| running_rgb[p * 3 + c] - base_rgb[p * 3 + c];
                    let top = d_at(y0 + x0) * (1.0 - tx) + d_at(y0 + x1) * tx;
                    let bot = d_at(y1 + x0) * (1.0 - tx) + d_at(y1 + x1) * tx;
                    row[x * 3 + c] += top * (1.0 - ty) + bot * ty;
                }
            }
        });
    for earlier_hd in [StageId::FaceBlemishLegacy, StageId::FaceBlemish, StageId::FaceMole] {
        if stage == earlier_hd.index() {
            break;
        }
        if let Some(hd_detail) = high_res_stage_detail(cache, earlier_hd, strengths, sub) {
            add_hd_roi_hf_into_patch(&mut pixels, edge, rect, cache.origin, hd_detail);
        }
    }
    for v in &mut pixels {
        *v = v.clamp(0.0, 1.0);
    }
    SourceRgb::new(edge, edge, pixels)
}

// Preserve each former path's rounding: resident base uses multiplication; streaming uses division.
pub(in crate::retouch) fn resize_base_roi(
    cache: &Cache,
    rect: [u32; 4],
    edge: usize,
    resident: bool,
) -> Result<SourceRgb> {
    let [l, t, r, b] = rect;
    anyhow::ensure!(
        edge > 0 && r > l && b > t && r <= cache.base.width && b <= cache.base.height,
        "invalid base ROI"
    );
    let (rw, rh) = ((r - l) as usize, (b - t) as usize);
    let width = cache.base.width as usize;
    let inv = 1.0f32 / 255.0;
    let xs: Vec<_> = (0..edge)
        .map(|x| {
            let fx = ((x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5)
                .clamp(0.0, (rw - 1) as f64);
            let ix = fx.floor() as usize;
            (
                l as usize + ix,
                l as usize + (ix + 1).min(rw - 1),
                (fx - ix as f64) as f32,
            )
        })
        .collect();
    let mut pixels = vec![0.0; edge * edge * 3];
    pixels
        .par_chunks_exact_mut(edge * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5)
                .clamp(0.0, (rh - 1) as f64);
            let iy = fy.floor() as usize;
            let ty = (fy - iy as f64) as f32;
            let y0 = (t as usize + iy) * width;
            let y1 = (t as usize + (iy + 1).min(rh - 1)) * width;
            for (x, &(x0, x1, tx)) in xs.iter().enumerate() {
                for c in 0..3 {
                    let sample = |p: usize| {
                        let value = cache.base.rgba[p * 4 + c] as f32;
                        if resident {
                            value * inv
                        } else {
                            value / 255.0
                        }
                    };
                    let top = sample(y0 + x0) * (1.0 - tx) + sample(y0 + x1) * tx;
                    let bottom = sample(y1 + x0) * (1.0 - tx) + sample(y1 + x1) * tx;
                    row[x * 3 + c] = top * (1.0 - ty) + bottom * ty;
                }
            }
        });
    SourceRgb::new(edge, edge, pixels)
}
