use super::*;
use crate::retouch::dsp::{bilinear, dilate_blur_2d, resize_roi_from_rgb};
use crate::retouch::guards::{face_landmarks_in_roi, rasterize_strict_mole_landmark_protection};
use crate::retouch::registry::has_active_earlier_dep;

/// Fast bilinear crop+resize of an ROI from the live cascaded `running_rgb` buffer,
/// shared zero-dependency ROI cache, or streaming ordered fallback for giant >20MP exports.
pub(super) fn resized_source_for_stage(
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    running_rgb: Option<&[f32]>,
    rect: [u32; 4],
    edge: usize,
) -> Result<Arc<SourceRgb>> {
    if let Some(full_rgb) = running_rgb {
        let full_w = cache.base.width as usize;
        return Ok(Arc::new(resize_roi_from_rgb(full_rgb, full_w, rect, edge)?));
    }
    let has_dep = has_active_earlier_dep(stage, strengths);
    if !has_dep {
        if let Some(cached) = cache.roi_inputs.get(&(rect, edge)) {
            return Ok(cached.clone());
        }
        if let Some(base_rgb) = &cache.base_rgb_f32 {
            let full_w = cache.base.width as usize;
            let arc = Arc::new(resize_roi_from_rgb(base_rgb, full_w, rect, edge)?);
            cache.roi_inputs.insert((rect, edge), arc.clone());
            return Ok(arc);
        }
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

/// Build and cache an `edge x edge` ROI semantic mask + exact pixel allow-gate for `roi`.
pub(super) fn roi_mask_cached(
    cache: &mut Cache,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Result<Arc<CachedRoiMask>> {
    let key = RoiMaskKey {
        rect,
        edge,
        slot: roi.slot,
        semantic: roi.semantic,
        iris: roi.iris,
        mode: roi.mode,
    };
    if let Some(cached) = cache.roi_masks.get(&key) {
        return Ok(cached.clone());
    }
    let context = cache
        .features
        .as_ref()
        .context("missing feature mask context")?;
    let origin = context.origin;
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;

    let need_prot_dilation = matches!(roi.mode, MaskMode::StrictMole)
        || (roi.mode == MaskMode::Standard && (roi.semantic == 3 || roi.semantic == 2));
    let mut mask = Vec::with_capacity(edge * edge);
    let mut raw_skin = if need_prot_dilation {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut raw_prot = if need_prot_dilation {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut preserved = if roi.iris {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut face_skin_roi = if roi.mode == MaskMode::HairHalo {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    for y in 0..edge {
        let py = (t + origin[1]) as f64 + (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
        for x in 0..edge {
            let px = (l + origin[0]) as f64 + (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
            if need_prot_dilation {
                let s = context.mask(px, py, roi.slot, roi.semantic);
                let mp = if context.makeup_protect {
                    context.makeup_protection(px, py)
                } else {
                    0.0
                };
                raw_skin.push((s * (1.0 - mp)).clamp(0.0, 1.0));
                raw_prot.push(context.protection(px, py, roi.slot));
            } else {
                mask.push(context.allowed(px, py, roi));
            }
            if roi.mode == MaskMode::HairHalo {
                face_skin_roi.push(context.mask(px, py, roi.slot, 3));
            }
            if roi.iris {
                preserved.push(context.mask(px, py, roi.slot, 16));
            }
        }
    }
    let mask_grid = match roi.mode {
        MaskMode::StrictMole => {
            let prot_dil = dilate_blur_2d(&raw_prot, edge, 9, 4);
            let lm_prot = face_landmarks_in_roi(context, roi, rect, edge)
                .map(|lm| rasterize_strict_mole_landmark_protection(&lm, edge));
            let mut out = Vec::with_capacity(edge * edge);
            for i in 0..edge * edge {
                let p_seg = (prot_dil[i] * 2.0).clamp(0.0, 1.0);
                let p_lm = lm_prot.as_ref().map_or(0.0, |v| v[i]);
                let p = p_seg.max(p_lm);
                let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
                out.push(if v < (1.0 / 255.0) { 0.0 } else { v });
            }
            out
        }
        MaskMode::Standard if need_prot_dilation => {
            let prot_dil = dilate_blur_2d(&raw_prot, edge, 3, 2);
            let mut out = Vec::with_capacity(edge * edge);
            for i in 0..edge * edge {
                let p = (prot_dil[i] * 1.35).clamp(0.0, 1.0);
                let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
                out.push(if v < (1.0 / 255.0) { 0.0 } else { v });
            }
            out
        }
        MaskMode::TeethDilated => dilate_blur_2d(&mask, edge, 5, 4),
        MaskMode::HairDilated(rad) => dilate_blur_2d(&mask, edge, rad, 4),
        MaskMode::HairHalo => {
            let mut halo = dilate_blur_2d(&mask, edge, 12, 5);
            for (m, &fs) in halo.iter_mut().zip(face_skin_roi.iter()) {
                let v = (*m * (1.0 - (fs * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
                *m = if v < (1.0 / 255.0) { 0.0 } else { v };
            }
            halo
        }
        MaskMode::Standard | MaskMode::IncludeLips | MaskMode::UpperEyelidOnly => mask,
    };
    let any_nonzero = mask_grid.iter().any(|&m| m > 0.0);
    let use_grid_gate = need_prot_dilation
        || matches!(
            roi.mode,
            MaskMode::TeethDilated
                | MaskMode::HairDilated(_)
                | MaskMode::HairHalo
                | MaskMode::UpperEyelidOnly
        );
    let mut gate_roi = vec![0u8; rw * rh];
    if any_nonzero {
        let edge_f = edge as f64;
        let rw_f = rw as f64;
        let rh_f = rh as f64;
        for ly in 0..rh {
            let fy = (ly as f64 + 0.5) * edge_f / rh_f - 0.5;
            let gy = (t + ly as u32 + origin[1]) as f64;
            let row = ly * rw;
            for lx in 0..rw {
                let allowed = if use_grid_gate {
                    let fx = (lx as f64 + 0.5) * edge_f / rw_f - 0.5;
                    bilinear(fx, fy, edge, edge, |px, py| mask_grid[py * edge + px]) > 0.0
                } else {
                    let gx = (l + lx as u32 + origin[0]) as f64;
                    context.allowed(gx, gy, roi) > 0.0
                };
                if allowed {
                    gate_roi[row + lx] = 1;
                }
            }
        }
    }
    let mask_512 = SourceMask::new(edge, edge, mask_grid)?;
    let preserved_512 = if roi.iris {
        Some(SourceMask::new(edge, edge, preserved)?)
    } else {
        None
    };
    let arc = Arc::new(CachedRoiMask {
        mask_512,
        preserved_512,
        any_nonzero,
        gate_roi,
    });
    cache.roi_masks.insert(key, arc.clone());
    Ok(arc)
}
