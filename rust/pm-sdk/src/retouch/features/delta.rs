use super::*;
use super::refine::*;

#[derive(Clone)]
pub(in crate::retouch) struct CachedFeatureDelta512 {
    pub(in crate::retouch) roi_idx: usize,
    pub(in crate::retouch) edge: usize,
    pub(in crate::retouch) delta_512: Vec<f32>,
    pub(in crate::retouch) mask_512: Vec<f32>,
    pub(in crate::retouch) wocan_512: Option<Vec<f32>>,
}

pub(in crate::retouch) fn sparse_deltas(
    model: &mut RetouchEndpointModel,
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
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
    let rois_len = rois.len();
    let do_feather = stage == 23 || ((stage == 8 || stage == 9) && rois_len > 1);
    let edge = if stage == 7 || stage == 23 { 256 } else { 512 };
    let mut patches = Vec::with_capacity(rois_len);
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
        let input = resized_source_cached(cache, strengths, rect, edge)?;
        let prepared = model.prepare_masked(
            &input,
            &cached_mask.mask_512,
            cached_mask.preserved_512.as_ref(),
        )?;
        let mut delta_512: Vec<f32> = prepared
            .endpoint()
            .pixels()
            .iter()
            .zip(input.pixels())
            .map(|(e, s)| e - s)
            .collect();
        let wocan_512 = {
            let context = cache
                .features
                .as_ref()
                .context("missing feature mask context")?;
            refine_stage_delta_512(
                stage,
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
        let mut body_mask_roi = if stage == 6 {
            Some(vec![0.0f32; rw * rh])
        } else {
            None
        };
        let mut wocan_mask_roi = if wocan_512.is_some() {
            Some(vec![0.0f32; rw * rh])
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
        if let Some(bm) = &mut body_mask_roi {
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
                            let top = delta_512_ref[i00 + c] * itx + delta_512_ref[i10 + c] * tx;
                            let bot = delta_512_ref[i01 + c] * itx + delta_512_ref[i11 + c] * tx;
                            d_row[dst + c] = top * ity + bot * ty;
                        }
                        let m00 = mask_px[row0 + ix0];
                        let m10 = mask_px[row0 + ix1];
                        let m01 = mask_px[row1 + ix0];
                        let m11 = mask_px[row1 + ix1];
                        bm_row[lx] = (m00 * itx + m10 * tx) * ity + (m01 * itx + m11 * tx) * ty;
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
        });
        patches.push(SparseDeltaPatch {
            rect,
            delta: delta_roi,
            body_mask: body_mask_roi,
            wocan_mask: wocan_mask_roi,
        });
    }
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
    let rois = context.rois(stage);
    let do_feather = stage == 23 || ((stage == 8 || stage == 9) && rois.len() > 1);
    let origin = context.origin;
    let (w, h) = (cache.base.width, cache.base.height);
    let reg_x0 = origin[0];
    let reg_y0 = origin[1];
    let reg_x1 = reg_x0 + w;
    let reg_y1 = reg_y0 + h;
    let mut patches = Vec::new();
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
        let mut body_mask_clip = if stage == 6 {
            Some(vec![0.0f32; cw * ch])
        } else {
            None
        };
        let mut wocan_mask_clip = if entry.wocan_512.is_some() {
            Some(vec![0.0f32; cw * ch])
        } else {
            None
        };
        if let Some(bm) = &mut body_mask_clip {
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
                        let i00 = (row0 + ix0) * 3;
                        let i10 = (row0 + ix1) * 3;
                        let i01 = (row1 + ix0) * 3;
                        let i11 = (row1 + ix1) * 3;
                        let dst = dx * 3;
                        for c in 0..3 {
                            let top = delta_512[i00 + c] * itx + delta_512[i10 + c] * tx;
                            let bot = delta_512[i01 + c] * itx + delta_512[i11 + c] * tx;
                            d_row[dst + c] = top * ity + bot * ty;
                        }
                        bm_row[dx] = mask_val;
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
        patches.push(SparseDeltaPatch {
            rect: [cl - reg_x0, ct - reg_y0, cr - reg_x0, cb - reg_y0],
            delta: delta_clip,
            body_mask: body_mask_clip,
            wocan_mask: wocan_mask_clip,
        });
    }
    Ok(patches)
}

