use super::*;
use super::mask_cache::{resized_source_for_stage, roi_mask_cached};
use crate::retouch::refiners::refine_stage_delta;
use crate::retouch::registry::{ExecKind, StageId};

#[derive(Clone)]
pub(in crate::retouch) struct CachedFeatureDelta512 {
    pub(in crate::retouch) roi_idx: usize,
    pub(in crate::retouch) edge: usize,
    pub(in crate::retouch) delta_512: Vec<f32>,
    pub(in crate::retouch) mask_512: Vec<f32>,
    pub(in crate::retouch) wocan_512: Option<Vec<f32>>,
    pub(in crate::retouch) multihead_masks_512: Option<Vec<f32>>,
    pub(in crate::retouch) high_freq_512: Option<Vec<f32>>,
}

/// Separable Gaussian high-pass (`orig - blur(orig, sigma=1.6)`) for pore texture preservation.
fn compute_high_freq_rgb(rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
    // Normalized 1D Gaussian kernel for sigma = 1.6 (radius = 5)
    const R: usize = 5;
    const K: [f32; 2 * R + 1] = [
        0.002975, 0.013306, 0.043937, 0.107206, 0.193361, 0.278430,
        0.193361, 0.107206, 0.043937, 0.013306, 0.002975,
    ];
    let mut tmp = vec![0.0f32; w * h * 3];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in K.iter().enumerate() {
                let sx = (x as isize + ki as isize - R as isize).clamp(0, w as isize - 1) as usize;
                let s = (row + sx) * 3;
                acc[0] += rgb[s] * kw;
                acc[1] += rgb[s + 1] * kw;
                acc[2] += rgb[s + 2] * kw;
            }
            let d = (row + x) * 3;
            tmp[d] = acc[0];
            tmp[d + 1] = acc[1];
            tmp[d + 2] = acc[2];
        }
    }
    let mut hf = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in K.iter().enumerate() {
                let sy = (y as isize + ki as isize - R as isize).clamp(0, h as isize - 1) as usize;
                let s = (sy * w + x) * 3;
                acc[0] += tmp[s] * kw;
                acc[1] += tmp[s + 1] * kw;
                acc[2] += tmp[s + 2] * kw;
            }
            let d = (y * w + x) * 3;
            hf[d] = rgb[d] - acc[0];
            hf[d + 1] = rgb[d + 1] - acc[1];
            hf[d + 2] = rgb[d + 2] - acc[2];
        }
    }
    hf
}

#[derive(Clone, Copy)]
struct PatchOverlapMeta {
    /// Clipped rect in cache-local coords (matches `patch.rect`).
    rect: [u32; 4],
    /// Offset of `rect` inside the full ROI (`0, 0` on Preview/Full; `(cl-rl, ct-rt)` on Region).
    off_x: usize,
    off_y: usize,
    full_rw: usize,
    full_rh: usize,
}

#[inline]
fn patch_feather_weight(full_lx: usize, full_ly: usize, full_rw: usize, full_rh: usize) -> f32 {
    let bw = (full_rw as f32 * 0.12).max(2.0);
    let bh = (full_rh as f32 * 0.12).max(2.0);
    let dx = (full_lx as f32 + 0.5).min((full_rw - full_lx) as f32 - 0.5);
    let dy = (full_ly as f32 + 0.5).min((full_rh - full_ly) as f32 - 0.5);
    let tx = (dx / bw).clamp(0.0, 1.0);
    let ty = (dy / bh).clamp(0.0, 1.0);
    (tx * tx * (3.0 - 2.0 * tx)) * (ty * ty * (3.0 - 2.0 * ty))
}

/// Prevent double-addition in overlap zones when a single stage splits an anatomical region
/// into multiple overlapping ROIs (e.g. long limbs in `body_blemish_rois`, clasped `hands`,
/// or adjacent `upper_bodies` armpits). Divides overlapping pixels by `total_weight.max(1.0)`
/// so summed patches form a smooth partition of unity (`<= 1.0`).
fn normalize_overlapping_patches(
    patches: &mut [SparseDeltaPatch],
    meta: &[PatchOverlapMeta],
    do_feather: bool,
) {
    let n = patches.len();
    if n <= 1 || meta.len() != n {
        return;
    }
    let mut has_overlap = false;
    let mut ux0 = u32::MAX;
    let mut uy0 = u32::MAX;
    let mut ux1 = 0u32;
    let mut uy1 = 0u32;
    for i in 0..n {
        let a = patches[i].rect;
        for j in (i + 1)..n {
            let b = patches[j].rect;
            let ix0 = a[0].max(b[0]);
            let iy0 = a[1].max(b[1]);
            let ix1 = a[2].min(b[2]);
            let iy1 = a[3].min(b[3]);
            if ix1 > ix0 && iy1 > iy0 {
                has_overlap = true;
                ux0 = ux0.min(ix0);
                uy0 = uy0.min(iy0);
                ux1 = ux1.max(ix1);
                uy1 = uy1.max(iy1);
            }
        }
    }
    if !has_overlap {
        return;
    }
    let uw = (ux1 - ux0) as usize;
    let uh = (uy1 - uy0) as usize;
    if uw == 0 || uh == 0 || uw.saturating_mul(uh) > 16_000_000 {
        return;
    }
    let mut w_sum = vec![0.0f32; uw * uh];
    for (patch, m) in patches.iter().zip(meta.iter()) {
        let [l, t, r, b] = m.rect;
        let ix0 = l.max(ux0);
        let iy0 = t.max(uy0);
        let ix1 = r.min(ux1);
        let iy1 = b.min(uy1);
        if ix1 <= ix0 || iy1 <= iy0 {
            continue;
        }
        let pw = (r - l) as usize;
        for gy in iy0..iy1 {
            let ly = (gy - t) as usize;
            let u_row = (gy - uy0) as usize * uw;
            let d_row = ly * pw * 3;
            for gx in ix0..ix1 {
                let lx = (gx - l) as usize;
                let s = d_row + lx * 3;
                if patch.delta[s] == 0.0 && patch.delta[s + 1] == 0.0 && patch.delta[s + 2] == 0.0 {
                    continue;
                }
                let w = if do_feather {
                    patch_feather_weight(m.off_x + lx, m.off_y + ly, m.full_rw, m.full_rh)
                } else {
                    1.0
                };
                w_sum[u_row + (gx - ux0) as usize] += w;
            }
        }
    }
    for (patch, m) in patches.iter_mut().zip(meta.iter()) {
        let [l, t, r, b] = m.rect;
        let ix0 = l.max(ux0);
        let iy0 = t.max(uy0);
        let ix1 = r.min(ux1);
        let iy1 = b.min(uy1);
        if ix1 <= ix0 || iy1 <= iy0 {
            continue;
        }
        let pw = (r - l) as usize;
        for gy in iy0..iy1 {
            let ly = (gy - t) as usize;
            let u_row = (gy - uy0) as usize * uw;
            let d_row = ly * pw * 3;
            for gx in ix0..ix1 {
                let total = w_sum[u_row + (gx - ux0) as usize];
                if total > 1.0001 {
                    let inv = 1.0 / total;
                    let lx = (gx - l) as usize;
                    let s = d_row + lx * 3;
                    patch.delta[s] *= inv;
                    patch.delta[s + 1] *= inv;
                    patch.delta[s + 2] *= inv;
                }
            }
        }
    }
}

pub(in crate::retouch) fn sparse_deltas(
    model: &mut RetouchEndpointModel,
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    running_rgb: Option<&[f32]>,
    cancel: &CancellationToken,
) -> Result<(Vec<SparseDeltaPatch>, Vec<CachedFeatureDelta512>)> {
    let (w, h) = (cache.base.width, cache.base.height);
    let (rois, origin) = {
        let context = cache
            .features
            .as_ref()
            .context("missing feature mask context")?;
        (context.rois(stage).to_vec(), context.origin)
    };
    let stage_id = StageId::from_index(stage).context("invalid retouch stage id")?;
    let (edge, normalize_multi_roi) = match stage_id.spec().exec {
        ExecKind::RoiPatch {
            edge,
            normalize_multi_roi,
        } => (edge, normalize_multi_roi),
        ExecKind::TiledFullFrame { .. } => (512, false),
    };
    let rois_len = rois.len();
    let do_feather = stage_id == StageId::Furu || (normalize_multi_roi && rois_len > 1);
    let mut patches = Vec::with_capacity(rois_len);
    let mut patch_meta = Vec::with_capacity(rois_len);
    let mut cached_512 = Vec::with_capacity(rois_len);
    for (roi_idx, roi) in rois.into_iter().enumerate() {
        cancel.check()?;
        let rect = [
            roi.rect[0].saturating_sub(origin[0]),
            roi.rect[1].saturating_sub(origin[1]),
            roi.rect[2].saturating_sub(origin[0]).min(w),
            roi.rect[3].saturating_sub(origin[1]).min(h),
        ];
        let [l, t, r, b] = rect;
        if r <= l || b <= t {
            continue;
        }
        let cached_mask = roi_mask_cached(cache, roi, rect, edge)?;
        if !cached_mask.any_nonzero {
            continue;
        }
        let input = resized_source_for_stage(
            cache,
            stage,
            strengths,
            sub,
            running_rgb,
            rect,
            edge,
        )?;
        let (mut delta_512, multihead_masks_512, high_freq_512) =
            if stage_id == StageId::BlemishMultiHead {
                let prepared = model.prepare_multihead_6ch(
                    &input,
                    &cached_mask.mask_512,
                    cached_mask.preserved_512.as_ref(),
                )?;
                let delta: Vec<f32> = prepared
                    .repair_rgb
                    .iter()
                    .zip(input.pixels())
                    .map(|(e, s)| e - s)
                    .collect();
                let hf = compute_high_freq_rgb(input.pixels(), edge, edge);
                (delta, Some(prepared.tri_masks), Some(hf))
            } else {
                let prepared = model.prepare_masked(
                    &input,
                    &cached_mask.mask_512,
                    cached_mask.preserved_512.as_ref(),
                )?;
                let delta: Vec<f32> = prepared
                    .endpoint()
                    .pixels()
                    .iter()
                    .zip(input.pixels())
                    .map(|(e, s)| e - s)
                    .collect();
                (delta, None, None)
            };
        let wocan_512 = if stage_id == StageId::BlemishMultiHead {
            None
        } else {
            let context = cache
                .features
                .as_ref()
                .context("missing feature mask context")?;
            refine_stage_delta(
                stage_id,
                context,
                roi,
                rect,
                edge,
                input.pixels(),
                cached_mask.mask_512.pixels(),
                &mut delta_512,
            )
        };

        let rw = (r - l) as usize;
        let rh = (b - t) as usize;
        let mut delta_roi = vec![0.0f32; rw * rh * 3];
        let mut body_mask_roi = if stage_id == StageId::BodyNeutralGray {
            Some(vec![0.0f32; rw * rh])
        } else {
            None
        };
        let mut wocan_mask_roi = if wocan_512.is_some() {
            Some(vec![0.0f32; rw * rh])
        } else {
            None
        };
        let mut multihead_masks_roi = if multihead_masks_512.is_some() {
            Some(vec![0.0f32; rw * rh * 3])
        } else {
            None
        };
        let mut high_freq_roi = if high_freq_512.is_some() {
            Some(vec![0.0f32; rw * rh * 3])
        } else {
            None
        };
        let mask_px = cached_mask.mask_512.pixels();
        let edge_f = edge as f64;
        let rw_f = rw as f64;
        let rh_f = rh as f64;
        let max_e = edge - 1;

        // Precompute x upsampling indices/weights once
        let mut x0s = Vec::with_capacity(rw);
        let mut x1s = Vec::with_capacity(rw);
        let mut xts = Vec::with_capacity(rw);
        for lx in 0..rw {
            let fx = ((lx as f64 + 0.5) * edge_f / rw_f - 0.5).clamp(0.0, max_e as f64);
            let ix0 = fx.floor() as usize;
            x0s.push(ix0);
            x1s.push((ix0 + 1).min(max_e));
            xts.push((fx - ix0 as f64) as f32);
        }
        let bw_f = (rw as f32 * 0.12).max(2.0);
        let bh_f = (rh as f32 * 0.12).max(2.0);

        let gate_roi = &cached_mask.gate_roi;
        let delta_512_ref = &delta_512;
        if let (Some(mm_roi), Some(hf_roi), Some(mm_512), Some(hf_512)) = (
            &mut multihead_masks_roi,
            &mut high_freq_roi,
            multihead_masks_512.as_deref(),
            high_freq_512.as_deref(),
        ) {
            delta_roi
                .par_chunks_exact_mut(rw * 3)
                .zip(mm_roi.par_chunks_exact_mut(rw * 3))
                .zip(hf_roi.par_chunks_exact_mut(rw * 3))
                .enumerate()
                .for_each(|(ly, ((d_row, m_row), h_row))| {
                    let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let gate_row = ly * rw;
                    for lx in 0..rw {
                        if gate_roi[gate_row + lx] == 0 {
                            continue;
                        }
                        let ix0 = x0s[lx];
                        let ix1 = x1s[lx];
                        let tx = xts[lx];
                        let itx = 1.0 - tx;
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = lx * 3;
                        for c in 0..3 {
                            let d_top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                            let d_bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                            d_row[dst + c] = d_top * ity + d_bot * ty;

                            let m_top = mm_512[i00 + c] * itx + mm_512[i10 + c] * tx;
                            let m_bot = mm_512[i01 + c] * itx + mm_512[i11 + c] * tx;
                            m_row[dst + c] = (m_top * ity + m_bot * ty).clamp(0.0, 1.0);

                            let h_top = hf_512[i00 + c] * itx + hf_512[i10 + c] * tx;
                            let h_bot = hf_512[i01 + c] * itx + hf_512[i11 + c] * tx;
                            h_row[dst + c] = h_top * ity + h_bot * ty;
                        }
                    }
                });
        } else if let Some(bm) = &mut body_mask_roi {
            delta_roi
                .par_chunks_exact_mut(rw * 3)
                .zip(bm.par_chunks_exact_mut(rw))
                .enumerate()
                .for_each(|(ly, (d_row, bm_row))| {
                    let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let gate_row = ly * rw;
                    let wy = if do_feather {
                        let dy = (ly as f32 + 0.5).min((rh - ly) as f32 - 0.5);
                        let t_y = (dy / bh_f).clamp(0.0, 1.0);
                        t_y * t_y * (3.0 - 2.0 * t_y)
                    } else {
                        1.0
                    };
                    for lx in 0..rw {
                        if gate_roi[gate_row + lx] == 0 {
                            continue;
                        }
                        let ix0 = x0s[lx];
                        let ix1 = x1s[lx];
                        let tx = xts[lx];
                        let itx = 1.0 - tx;
                        let feather = if do_feather {
                            let dx = (lx as f32 + 0.5).min((rw - lx) as f32 - 0.5);
                            let t_x = (dx / bw_f).clamp(0.0, 1.0);
                            (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                        } else {
                            1.0
                        };
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = lx * 3;
                        for c in 0..3 {
                            let top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                            let bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * feather;
                        }
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        bm_row[lx] =
                            ((m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty) * feather;
                    }
                });
        } else {
            let wocan_512_ref = wocan_512.as_deref();
            if let Some(wm) = &mut wocan_mask_roi {
                let w_src = wocan_512_ref.unwrap();
                delta_roi
                    .par_chunks_exact_mut(rw * 3)
                    .zip(wm.par_chunks_exact_mut(rw))
                    .enumerate()
                    .for_each(|(ly, (d_row, w_row))| {
                        let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, max_e as f64);
                        let iy0 = fy.floor() as usize;
                        let iy1 = (iy0 + 1).min(max_e);
                        let ty = (fy - iy0 as f64) as f32;
                        let ity = 1.0 - ty;
                        let row0 = iy0 * edge;
                        let row1 = iy1 * edge;
                        let gate_row = ly * rw;
                        for lx in 0..rw {
                            if gate_roi[gate_row + lx] == 0 {
                                continue;
                            }
                            let ix0 = x0s[lx];
                            let ix1 = x1s[lx];
                            let tx = xts[lx];
                            let itx = 1.0 - tx;
                            let m00 = mask_px[row0 + ix0];
                            let m10 = mask_px[row0 + ix1];
                            let m01 = mask_px[row1 + ix0];
                            let m11 = mask_px[row1 + ix1];
                            let mask_val =
                                (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                            let alpha = (mask_val / 0.80).clamp(0.0, 1.0);
                            if alpha <= 0.0 {
                                continue;
                            }
                            let i00 = (row0 + ix0) * 3;
                            let i10 = (row0 + ix1) * 3;
                            let i01 = (row1 + ix0) * 3;
                            let i11 = (row1 + ix1) * 3;
                            let dst = lx * 3;
                            for c in 0..3 {
                                let top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                                let bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                                d_row[dst + c] = (top * ity + bot * ty) * alpha;
                            }
                            let w00 = w_src[row0 + ix0];
                            let w10 = w_src[row0 + ix1];
                            let w01 = w_src[row1 + ix0];
                            let w11 = w_src[row1 + ix1];
                            w_row[lx] =
                                ((w00 * itx + w10 * tx) * ity + (w01 * itx + w11 * tx) * ty)
                                    .clamp(0.0, 1.0);
                        }
                    });
            } else {
                delta_roi
                    .par_chunks_exact_mut(rw * 3)
                    .enumerate()
                    .for_each(|(ly, d_row)| {
                        let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, max_e as f64);
                        let iy0 = fy.floor() as usize;
                        let iy1 = (iy0 + 1).min(max_e);
                        let ty = (fy - iy0 as f64) as f32;
                        let ity = 1.0 - ty;
                        let row0 = iy0 * edge;
                        let row1 = iy1 * edge;
                        let gate_row = ly * rw;
                        let wy = if do_feather {
                            let dy = (ly as f32 + 0.5).min((rh - ly) as f32 - 0.5);
                            let t_y = (dy / bh_f).clamp(0.0, 1.0);
                            t_y * t_y * (3.0 - 2.0 * t_y)
                        } else {
                            1.0
                        };
                        for lx in 0..rw {
                            if gate_roi[gate_row + lx] == 0 {
                                continue;
                            }
                            let ix0 = x0s[lx];
                            let ix1 = x1s[lx];
                            let tx = xts[lx];
                            let itx = 1.0 - tx;
                            let m00 = mask_px[row0 + ix0];
                            let m10 = mask_px[row0 + ix1];
                            let m01 = mask_px[row1 + ix0];
                            let m11 = mask_px[row1 + ix1];
                            let mask_val =
                                (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                            let alpha = (mask_val / 0.80).clamp(0.0, 1.0);
                            if alpha <= 0.0 {
                                continue;
                            }
                            let feather = if do_feather {
                                let dx = (lx as f32 + 0.5).min((rw - lx) as f32 - 0.5);
                                let t_x = (dx / bw_f).clamp(0.0, 1.0);
                                (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                            } else {
                                1.0
                            };
                            let weight = alpha * feather;
                            let i00 = (row0 + ix0) * 3;
                            let i10 = (row0 + ix1) * 3;
                            let i01 = (row1 + ix0) * 3;
                            let i11 = (row1 + ix1) * 3;
                            let dst = lx * 3;
                            for c in 0..3 {
                                let top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                                let bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                                d_row[dst + c] = (top * ity + bot * ty) * weight;
                            }
                        }
                    });
            }
        }
        cached_512.push(CachedFeatureDelta512 {
            roi_idx,
            edge,
            delta_512,
            mask_512: mask_px.to_vec(),
            wocan_512,
            multihead_masks_512,
            high_freq_512,
        });
        patch_meta.push(PatchOverlapMeta {
            rect,
            off_x: 0,
            off_y: 0,
            full_rw: rw,
            full_rh: rh,
        });
        patches.push(SparseDeltaPatch {
            rect,
            delta: delta_roi,
            body_mask: body_mask_roi,
            wocan_mask: wocan_mask_roi,
            multihead_masks: multihead_masks_roi,
            high_freq_rgb: high_freq_roi,
        });
    }
    normalize_overlapping_patches(&mut patches, &patch_meta, do_feather);
    Ok((patches, cached_512))
}

/// Project cached 512x512 (or 256x256) feature deltas onto a clipped full-resolution region tile.
/// Samples using full-ROI UV coordinates so adjacent tiles are sub-pixel seamless without
/// expanding the region cache beyond its requested viewport bounds.
pub(in crate::retouch) fn sparse_deltas_from_cached(
    cache: &Cache,
    stage: usize,
    cached_deltas: &[CachedFeatureDelta512],
    cancel: &CancellationToken,
) -> Result<Vec<SparseDeltaPatch>> {
    let context = cache
        .features
        .as_ref()
        .context("missing feature mask context")?;
    let stage_id = StageId::from_index(stage).context("invalid retouch stage id")?;
    let normalize_multi_roi = matches!(
        stage_id.spec().exec,
        ExecKind::RoiPatch {
            normalize_multi_roi: true,
            ..
        }
    );
    let rois = context.rois(stage);
    let do_feather = stage_id == StageId::Furu || (normalize_multi_roi && rois.len() > 1);
    let origin = context.origin;
    let (w, h) = (cache.base.width, cache.base.height);
    let reg_x0 = origin[0];
    let reg_y0 = origin[1];
    let reg_x1 = reg_x0 + w;
    let reg_y1 = reg_y0 + h;
    let mut patches = Vec::new();
    let mut patch_meta = Vec::new();
    for entry in cached_deltas {
        cancel.check()?;
        let Some(&roi) = rois.get(entry.roi_idx) else {
            continue;
        };
        let [rl, rt, rr, rb] = roi.rect;
        if rr <= rl || rb <= rt {
            continue;
        }
        let cl = rl.max(reg_x0);
        let ct = rt.max(reg_y0);
        let cr = rr.min(reg_x1);
        let cb = rb.min(reg_y1);
        if cr <= cl || cb <= ct {
            continue;
        }
        let edge = entry.edge;
        let edge_f = edge as f64;
        let max_e = edge.saturating_sub(1);
        let full_rw = (rr - rl) as usize;
        let full_rh = (rb - rt) as usize;
        let full_rw_f = full_rw as f64;
        let full_rh_f = full_rh as f64;
        let cw = (cr - cl) as usize;
        let ch = (cb - ct) as usize;
        let off_x = (cl - rl) as usize;
        let off_y = (ct - rt) as usize;

        let mut x0s = Vec::with_capacity(cw);
        let mut x1s = Vec::with_capacity(cw);
        let mut xts = Vec::with_capacity(cw);
        for dx in 0..cw {
            let full_lx = off_x + dx;
            let fx = ((full_lx as f64 + 0.5) * edge_f / full_rw_f - 0.5).clamp(0.0, max_e as f64);
            let ix0 = fx.floor() as usize;
            x0s.push(ix0);
            x1s.push((ix0 + 1).min(max_e));
            xts.push((fx - ix0 as f64) as f32);
        }
        let bw_f = (full_rw as f32 * 0.12).max(2.0);
        let bh_f = (full_rh as f32 * 0.12).max(2.0);
        let delta_512 = &entry.delta_512;
        let mask_px = &entry.mask_512;

        let mut delta_clip = vec![0.0f32; cw * ch * 3];
        let mut body_mask_clip = if stage_id == StageId::BodyNeutralGray {
            Some(vec![0.0f32; cw * ch])
        } else {
            None
        };
        let mut wocan_mask_clip = if entry.wocan_512.is_some() {
            Some(vec![0.0f32; cw * ch])
        } else {
            None
        };
        let mut multihead_masks_clip = if entry.multihead_masks_512.is_some() {
            Some(vec![0.0f32; cw * ch * 3])
        } else {
            None
        };
        let mut high_freq_clip = if entry.high_freq_512.is_some() {
            Some(vec![0.0f32; cw * ch * 3])
        } else {
            None
        };
        if let (Some(mm_clip), Some(hf_clip), Some(mm_512), Some(hf_512)) = (
            &mut multihead_masks_clip,
            &mut high_freq_clip,
            entry.multihead_masks_512.as_deref(),
            entry.high_freq_512.as_deref(),
        ) {
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(mm_clip.par_chunks_exact_mut(cw * 3))
                .zip(hf_clip.par_chunks_exact_mut(cw * 3))
                .enumerate()
                .for_each(|(dy, ((d_row, m_row), h_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let d_top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let d_bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = d_top * ity + d_bot * ty;

                            let m_top = mm_512[i00 + c] * itx + mm_512[i10 + c] * tx;
                            let m_bot = mm_512[i01 + c] * itx + mm_512[i11 + c] * tx;
                            m_row[dst + c] = (m_top * ity + m_bot * ty).clamp(0.0, 1.0);

                            let h_top = hf_512[i00 + c] * itx + hf_512[i10 + c] * tx;
                            let h_bot = hf_512[i01 + c] * itx + hf_512[i11 + c] * tx;
                            h_row[dst + c] = h_top * ity + h_bot * ty;
                        }
                    }
                });
        } else if let Some(bm) = &mut body_mask_clip {
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(bm.par_chunks_exact_mut(cw))
                .enumerate()
                .for_each(|(dy, (d_row, bm_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let wy = if do_feather {
                        let dy_e = (full_ly as f32 + 0.5).min((full_rh - full_ly) as f32 - 0.5);
                        let t_y = (dy_e / bh_f).clamp(0.0, 1.0);
                        t_y * t_y * (3.0 - 2.0 * t_y)
                    } else {
                        1.0
                    };
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                        if mask_val <= 0.0 {
                            continue;
                        }
                        let feather = if do_feather {
                            let full_lx = off_x + dx;
                            let dx_e = (full_lx as f32 + 0.5).min((full_rw - full_lx) as f32 - 0.5);
                            let t_x = (dx_e / bw_f).clamp(0.0, 1.0);
                            (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                        } else {
                            1.0
                        };
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * feather;
                        }
                        bm_row[dx] = mask_val * feather;
                    }
                });
        } else if let Some(wm) = &mut wocan_mask_clip {
            let w_src = entry.wocan_512.as_deref().unwrap();
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .zip(wm.par_chunks_exact_mut(cw))
                .enumerate()
                .for_each(|(dy, (d_row, w_row))| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                        let alpha = (mask_val / 0.80).clamp(0.0, 1.0);
                        if alpha <= 0.0 {
                            continue;
                        }
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * alpha;
                        }
                        let w00 = w_src[row0 + ix0];
                        let w10 = w_src[row0 + ix1];
                        let w01 = w_src[row1 + ix0];
                        let w11 = w_src[row1 + ix1];
                        w_row[dx] =
                            ((w00 * itx + w10 * tx) * ity + (w01 * itx + w11 * tx) * ty)
                                .clamp(0.0, 1.0);
                    }
                });
        } else {
            delta_clip
                .par_chunks_exact_mut(cw * 3)
                .enumerate()
                .for_each(|(dy, d_row)| {
                    let full_ly = off_y + dy;
                    let fy = ((full_ly as f64 + 0.5) * edge_f / full_rh_f - 0.5).clamp(0.0, max_e as f64);
                    let iy0 = fy.floor() as usize;
                    let iy1 = (iy0 + 1).min(max_e);
                    let ty = (fy - iy0 as f64) as f32;
                    let ity = 1.0 - ty;
                    let row0 = iy0 * edge;
                    let row1 = iy1 * edge;
                    let wy = if do_feather {
                        let d_edge = (full_ly as f32 + 0.5).min((full_rh - full_ly) as f32 - 0.5);
                        let t_y = (d_edge / bh_f).clamp(0.0, 1.0);
                        t_y * t_y * (3.0 - 2.0 * t_y)
                    } else {
                        1.0
                    };
                    for dx in 0..cw {
                        let ix0 = x0s[dx];
                        let ix1 = x1s[dx];
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        if m00 <= 0.0 && m10 <= 0.0 && m01 <= 0.0 && m11 <= 0.0 {
                            continue;
                        }
                        let tx = xts[dx];
                        let itx = 1.0 - tx;
                        let mask_val = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
                        let alpha = (mask_val / 0.80).clamp(0.0, 1.0);
                        if alpha <= 0.0 {
                            continue;
                        }
                        let feather = if do_feather {
                            let full_lx = off_x + dx;
                            let d_edge = (full_lx as f32 + 0.5).min((full_rw - full_lx) as f32 - 0.5);
                            let t_x = (d_edge / bw_f).clamp(0.0, 1.0);
                            (t_x * t_x * (3.0 - 2.0 * t_x)) * wy
                        } else {
                            1.0
                        };
                        let weight = alpha * feather;
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = (top * ity + bot * ty) * weight;
                        }
                    }
                });
        }
        let clip_rect = [cl - reg_x0, ct - reg_y0, cr - reg_x0, cb - reg_y0];
        patch_meta.push(PatchOverlapMeta {
            rect: clip_rect,
            off_x,
            off_y,
            full_rw,
            full_rh,
        });
        patches.push(SparseDeltaPatch {
            rect: clip_rect,
            delta: delta_clip,
            body_mask: body_mask_clip,
            wocan_mask: wocan_mask_clip,
            multihead_masks: multihead_masks_clip,
            high_freq_rgb: high_freq_clip,
        });
    }
    normalize_overlapping_patches(&mut patches, &patch_meta, do_feather);
    Ok(patches)
}

