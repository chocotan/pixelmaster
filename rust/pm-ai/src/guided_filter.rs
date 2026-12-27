//! Fast O(N) 3-channel RGB Guided Filter for soft-alpha mask boundary refinement.
//!
//! Uses a separable sliding-window box filter (O(1) per pixel independent of radius) with
//! active-edge bounding-box cropping, uniform-tile skipping, and optional Fast Guided Filter
//! coefficient subsampling on high-resolution photos so 2K–4K images refine in `< 10 ms`.

use image::{GrayImage, RgbImage};

const TILE_SIZE: usize = 64;
const ACTIVE_EPS_LO: f32 = 0.005;
const ACTIVE_EPS_HI: f32 = 0.995;
const STEP_EDGE_EPS: f32 = 0.02;

/// Separable O(N) sliding-window box mean on a single-channel `f32` plane (`w x h`).
pub fn box_mean_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0_f32; w * h];
    for y in 0..h {
        let s = &src[y * w..(y + 1) * w];
        let d = &mut tmp[y * w..(y + 1) * w];
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        let init_hi = radius.min(w - 1);
        for &v in &s[..=init_hi] {
            sum += f64::from(v);
            cnt += 1;
        }
        for x in 0..w {
            d[x] = (sum / cnt as f64) as f32;
            if x >= radius {
                sum -= f64::from(s[x - radius]);
                cnt -= 1;
            }
            let next = x + radius + 1;
            if next < w {
                sum += f64::from(s[next]);
                cnt += 1;
            }
        }
    }
    let mut out = vec![0.0_f32; w * h];
    for x in 0..w {
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        let init_hi = radius.min(h - 1);
        for y in 0..=init_hi {
            sum += f64::from(tmp[y * w + x]);
            cnt += 1;
        }
        for y in 0..h {
            out[y * w + x] = (sum / cnt as f64) as f32;
            if y >= radius {
                sum -= f64::from(tmp[(y - radius) * w + x]);
                cnt -= 1;
            }
            let next = y + radius + 1;
            if next < h {
                sum += f64::from(tmp[next * w + x]);
                cnt += 1;
            }
        }
    }
    out
}

/// Center-aligned bilinear resize of a `GrayImage` into a continuous `[0, 1]` `f32` mask plane.
pub fn resize_mask_bilinear_f32(mask: &GrayImage, dst_w: u32, dst_h: u32) -> Vec<f32> {
    let (sw, sh) = mask.dimensions();
    let (dw, dh) = (dst_w as usize, dst_h as usize);
    if dw == 0 || dh == 0 {
        return Vec::new();
    }
    if sw == 0 || sh == 0 {
        return vec![0.0_f32; dw * dh];
    }
    if sw == dst_w && sh == dst_h {
        return mask.as_raw().iter().map(|&v| f32::from(v) / 255.0).collect();
    }
    let (sw_u, sh_u) = (sw as usize, sh as usize);
    let raw = mask.as_raw();
    let mut out = vec![0.0_f32; dw * dh];
    let scale_x = sw as f32 / dst_w as f32;
    let scale_y = sh as f32 / dst_h as f32;
    let max_sx = (sw_u - 1) as f32;
    let max_sy = (sh_u - 1) as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh_u - 1);
        let ty = fy - y0 as f32;
        let row0 = y0 * sw_u;
        let row1 = y1 * sw_u;
        let dst_row = y * dw;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw_u - 1);
            let tx = fx - x0 as f32;
            let v00 = f32::from(raw[row0 + x0]);
            let v10 = f32::from(raw[row0 + x1]);
            let v01 = f32::from(raw[row1 + x0]);
            let v11 = f32::from(raw[row1 + x1]);
            let top = v00 + (v10 - v00) * tx;
            let bot = v01 + (v11 - v01) * tx;
            out[dst_row + x] = ((top + (bot - top) * ty) / 255.0).clamp(0.0, 1.0);
        }
    }
    out
}

/// Center-aligned bilinear resize of a `GrayImage` preserving smooth `[0, 255]` edge transitions.
pub fn resize_mask_bilinear(mask: &GrayImage, dst_w: u32, dst_h: u32) -> GrayImage {
    if mask.dimensions() == (dst_w, dst_h) {
        return mask.clone();
    }
    let plane = resize_mask_bilinear_f32(mask, dst_w, dst_h);
    let raw: Vec<u8> = plane
        .into_iter()
        .map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect();
    GrayImage::from_raw(dst_w, dst_h, raw).unwrap_or_else(|| GrayImage::new(dst_w, dst_h))
}

/// Fast O(N) 3-channel RGB Guided Filter (`He et al. 2013` + `He & Sun 2015` subsampling).
///
/// Refines `coarse_mask` (length `w * h`, values in `[0, 1]`) so soft alpha edges snap cleanly
/// onto true color boundaries in `guide_rgb`. Automatically restricts computation to the active
/// transition bounding box and skips uniform interior/exterior tiles.
pub fn fast_guided_filter_mask(
    guide_rgb: &RgbImage,
    coarse_mask: &[f32],
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let (w_u32, h_u32) = guide_rgb.dimensions();
    let (w, h) = (w_u32 as usize, h_u32 as usize);
    let n = w * h;
    if n == 0 || coarse_mask.len() != n {
        return coarse_mask.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    }
    if radius == 0 || w < 3 || h < 3 {
        return coarse_mask.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    }
    let eps = eps.max(1e-6);

    // 1. Scan 64x64 tiles to find active transition zones (soft values OR binary step edges).
    let tx_cnt = w.div_ceil(TILE_SIZE);
    let ty_cnt = h.div_ceil(TILE_SIZE);
    let mut tile_active = vec![false; tx_cnt * ty_cnt];
    let mut min_tx = tx_cnt;
    let mut min_ty = ty_cnt;
    let mut max_tx = 0usize;
    let mut max_ty = 0usize;
    let mut any_active = false;

    for ty in 0..ty_cnt {
        let y0 = ty * TILE_SIZE;
        let y1 = (y0 + TILE_SIZE).min(h);
        for tx in 0..tx_cnt {
            let x0 = tx * TILE_SIZE;
            let x1 = (x0 + TILE_SIZE).min(w);
            let mut t_min = f32::INFINITY;
            let mut t_max = f32::NEG_INFINITY;
            let mut active = false;
            'tile_scan: for y in y0..y1 {
                let row = y * w;
                let has_below = y + 1 < h;
                for x in x0..x1 {
                    let v = coarse_mask[row + x].clamp(0.0, 1.0);
                    t_min = t_min.min(v);
                    t_max = t_max.max(v);
                    if (v > ACTIVE_EPS_LO && v < ACTIVE_EPS_HI)
                        || (t_max - t_min) > STEP_EDGE_EPS
                        || (x + 1 < w && (v - coarse_mask[row + x + 1]).abs() > STEP_EDGE_EPS)
                        || (has_below && (v - coarse_mask[row + w + x]).abs() > STEP_EDGE_EPS)
                    {
                        active = true;
                        break 'tile_scan;
                    }
                }
            }
            if active {
                tile_active[ty * tx_cnt + tx] = true;
                min_tx = min_tx.min(tx);
                min_ty = min_ty.min(ty);
                max_tx = max_tx.max(tx);
                max_ty = max_ty.max(ty);
                any_active = true;
            }
        }
    }

    let mut out: Vec<f32> = coarse_mask.iter().map(|v| v.clamp(0.0, 1.0)).collect();
    if !any_active {
        return out;
    }

    // 2. Dilate active tile grid by enough tiles to cover the 2*radius support without seams.
    let pad = radius * 2 + 4;
    let tile_pad = pad.div_ceil(TILE_SIZE);
    let mut eval_tile = vec![false; tx_cnt * ty_cnt];
    for ty in min_ty..=max_ty {
        for tx in min_tx..=max_tx {
            if !tile_active[ty * tx_cnt + tx] {
                continue;
            }
            let ny0 = ty.saturating_sub(tile_pad);
            let ny1 = (ty + tile_pad).min(ty_cnt - 1);
            let nx0 = tx.saturating_sub(tile_pad);
            let nx1 = (tx + tile_pad).min(tx_cnt - 1);
            for ny in ny0..=ny1 {
                for nx in nx0..=nx1 {
                    eval_tile[ny * tx_cnt + nx] = true;
                }
            }
        }
    }

    // Tight active bounding box padded by `2 * radius + 4` so box-filter boundary has zero seams.
    let bx0 = (min_tx * TILE_SIZE).saturating_sub(pad);
    let by0 = (min_ty * TILE_SIZE).saturating_sub(pad);
    let bx1 = ((max_tx + 1) * TILE_SIZE + pad).min(w);
    let by1 = ((max_ty + 1) * TILE_SIZE + pad).min(h);
    let bw = bx1 - bx0;
    let bh = by1 - by0;

    // 3. Choose Fast Guided Filter coefficient subsampling factor (full-res RGB always preserved).
    let max_side = bw.max(bh);
    let sub = if max_side > 2048 && radius >= 8 {
        4usize
    } else if max_side > 768 && radius >= 4 {
        2usize
    } else {
        1usize
    };
    let sw = bw.div_ceil(sub).max(1);
    let sh = bh.div_ceil(sub).max(1);
    let sn = sw * sh;
    let r_sub = (radius / sub).max(1);

    // 4. Downsample guide RGB & coarse mask to working grid (average pooling when `sub > 1`).
    let rgb_raw = guide_rgb.as_raw();
    let mut ir = vec![0.0_f32; sn];
    let mut ig = vec![0.0_f32; sn];
    let mut ib = vec![0.0_f32; sn];
    let mut p = vec![0.0_f32; sn];

    if sub == 1 {
        for ly in 0..bh {
            let gy = by0 + ly;
            let g_row = gy * w;
            let l_row = ly * bw;
            for lx in 0..bw {
                let gi = g_row + bx0 + lx;
                let li = l_row + lx;
                let off = gi * 3;
                ir[li] = f32::from(rgb_raw[off]) * (1.0 / 255.0);
                ig[li] = f32::from(rgb_raw[off + 1]) * (1.0 / 255.0);
                ib[li] = f32::from(rgb_raw[off + 2]) * (1.0 / 255.0);
                p[li] = out[gi];
            }
        }
    } else {
        for sy in 0..sh {
            let ly0 = sy * sub;
            let ly1 = (ly0 + sub).min(bh);
            for sx in 0..sw {
                let lx0 = sx * sub;
                let lx1 = (lx0 + sub).min(bw);
                let mut sr = 0.0_f32;
                let mut sg = 0.0_f32;
                let mut sb = 0.0_f32;
                let mut sp = 0.0_f32;
                let mut cnt = 0.0_f32;
                for ly in ly0..ly1 {
                    let g_row = (by0 + ly) * w;
                    for lx in lx0..lx1 {
                        let gi = g_row + bx0 + lx;
                        let off = gi * 3;
                        sr += f32::from(rgb_raw[off]);
                        sg += f32::from(rgb_raw[off + 1]);
                        sb += f32::from(rgb_raw[off + 2]);
                        sp += out[gi];
                        cnt += 1.0;
                    }
                }
                let inv = 1.0 / cnt;
                let inv_rgb = inv * (1.0 / 255.0);
                let si = sy * sw + sx;
                ir[si] = sr * inv_rgb;
                ig[si] = sg * inv_rgb;
                ib[si] = sb * inv_rgb;
                p[si] = sp * inv;
            }
        }
    }

    // 5. Compute 3-channel RGB local means and covariances.
    let mean_r = box_mean_f32(&ir, sw, sh, r_sub);
    let mean_g = box_mean_f32(&ig, sw, sh, r_sub);
    let mean_b = box_mean_f32(&ib, sw, sh, r_sub);
    let mean_p = box_mean_f32(&p, sw, sh, r_sub);

    let mut tmp = vec![0.0_f32; sn];
    let mut prod_mean = |u: &[f32], v: &[f32]| -> Vec<f32> {
        for i in 0..sn {
            tmp[i] = u[i] * v[i];
        }
        box_mean_f32(&tmp, sw, sh, r_sub)
    };

    let mean_rr = prod_mean(&ir, &ir);
    let mean_rg = prod_mean(&ir, &ig);
    let mean_rb = prod_mean(&ir, &ib);
    let mean_gg = prod_mean(&ig, &ig);
    let mean_gb = prod_mean(&ig, &ib);
    let mean_bb = prod_mean(&ib, &ib);
    let mean_rp = prod_mean(&ir, &p);
    let mean_gp = prod_mean(&ig, &p);
    let mean_bp = prod_mean(&ib, &p);

    // 6. Solve 3x3 symmetric positive-definite system (Sigma + eps*I) * a = cov_Ip at each pixel.
    let mut ar = vec![0.0_f32; sn];
    let mut ag = vec![0.0_f32; sn];
    let mut ab = vec![0.0_f32; sn];
    let mut b_coef = vec![0.0_f32; sn];

    for i in 0..sn {
        let mr = mean_r[i];
        let mg = mean_g[i];
        let mb = mean_b[i];
        let mp = mean_p[i];

        let c_rr = (mean_rr[i] - mr * mr).max(0.0) + eps;
        let c_rg = mean_rg[i] - mr * mg;
        let c_rb = mean_rb[i] - mr * mb;
        let c_gg = (mean_gg[i] - mg * mg).max(0.0) + eps;
        let c_gb = mean_gb[i] - mg * mb;
        let c_bb = (mean_bb[i] - mb * mb).max(0.0) + eps;

        let cov_r = mean_rp[i] - mr * mp;
        let cov_g = mean_gp[i] - mg * mp;
        let cov_b = mean_bp[i] - mb * mp;

        let inv00 = c_gg * c_bb - c_gb * c_gb;
        let inv01 = c_rb * c_gb - c_rg * c_bb;
        let inv02 = c_rg * c_gb - c_rb * c_gg;
        let inv11 = c_rr * c_bb - c_rb * c_rb;
        let inv12 = c_rb * c_rg - c_rr * c_gb;
        let inv22 = c_rr * c_gg - c_rg * c_rg;

        let det = c_rr * inv00 + c_rg * inv01 + c_rb * inv02;
        if det > 1e-18 {
            let inv_det = 1.0 / det;
            let vr = (inv00 * cov_r + inv01 * cov_g + inv02 * cov_b) * inv_det;
            let vg = (inv01 * cov_r + inv11 * cov_g + inv12 * cov_b) * inv_det;
            let vb = (inv02 * cov_r + inv12 * cov_g + inv22 * cov_b) * inv_det;
            ar[i] = vr;
            ag[i] = vg;
            ab[i] = vb;
            b_coef[i] = mp - vr * mr - vg * mg - vb * mb;
        } else {
            b_coef[i] = mp;
        }
    }

    let mean_ar = box_mean_f32(&ar, sw, sh, r_sub);
    let mean_ag = box_mean_f32(&ag, sw, sh, r_sub);
    let mean_ab = box_mean_f32(&ab, sw, sh, r_sub);
    let mean_b_coef = box_mean_f32(&b_coef, sw, sh, r_sub);

    // 7. Apply full-resolution linear model ONLY inside active tiles (skipping uniform tiles).
    if sub == 1 {
        for ly in 0..bh {
            let gy = by0 + ly;
            let ty = gy / TILE_SIZE;
            let g_row = gy * w;
            let l_row = ly * bw;
            for lx in 0..bw {
                let gx = bx0 + lx;
                if !eval_tile[ty * tx_cnt + (gx / TILE_SIZE)] {
                    continue;
                }
                let gi = g_row + gx;
                let li = l_row + lx;
                let off = gi * 3;
                let r = f32::from(rgb_raw[off]) * (1.0 / 255.0);
                let g = f32::from(rgb_raw[off + 1]) * (1.0 / 255.0);
                let b = f32::from(rgb_raw[off + 2]) * (1.0 / 255.0);
                out[gi] =
                    (mean_ar[li] * r + mean_ag[li] * g + mean_ab[li] * b + mean_b_coef[li])
                        .clamp(0.0, 1.0);
            }
        }
    } else {
        let sx_scale = sw as f32 / bw as f32;
        let sy_scale = sh as f32 / bh as f32;
        let max_sx = (sw - 1) as f32;
        let max_sy = (sh - 1) as f32;
        for ly in 0..bh {
            let gy = by0 + ly;
            let ty = gy / TILE_SIZE;
            let g_row = gy * w;
            let fy = ((ly as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, max_sy);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = fy - y0 as f32;
            let srow0 = y0 * sw;
            let srow1 = y1 * sw;
            for lx in 0..bw {
                let gx = bx0 + lx;
                if !eval_tile[ty * tx_cnt + (gx / TILE_SIZE)] {
                    continue;
                }
                let fx = ((lx as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, max_sx);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = fx - x0 as f32;
                let i00 = srow0 + x0;
                let i10 = srow0 + x1;
                let i01 = srow1 + x0;
                let i11 = srow1 + x1;
                let bilerp = |arr: &[f32]| -> f32 {
                    let top = arr[i00] + (arr[i10] - arr[i00]) * wx;
                    let bot = arr[i01] + (arr[i11] - arr[i01]) * wx;
                    top + (bot - top) * wy
                };
                let gi = g_row + gx;
                let off = gi * 3;
                let r = f32::from(rgb_raw[off]) * (1.0 / 255.0);
                let g = f32::from(rgb_raw[off + 1]) * (1.0 / 255.0);
                let b = f32::from(rgb_raw[off + 2]) * (1.0 / 255.0);
                out[gi] = (bilerp(&mean_ar) * r
                    + bilerp(&mean_ag) * g
                    + bilerp(&mean_ab) * b
                    + bilerp(&mean_b_coef))
                .clamp(0.0, 1.0);
            }
        }
    }

    out
}

/// Convenience wrapper applying `fast_guided_filter_mask` to an 8-bit `GrayImage` mask.
/// Bilinearly resizes `coarse_mask` to match `guide_rgb` if dimensions differ.
pub fn fast_guided_filter_gray(
    guide_rgb: &RgbImage,
    coarse_mask: &GrayImage,
    radius: usize,
    eps: f32,
) -> GrayImage {
    let (w, h) = guide_rgb.dimensions();
    let coarse = resize_mask_bilinear_f32(coarse_mask, w, h);
    let refined = fast_guided_filter_mask(guide_rgb, &coarse, radius, eps);
    let raw: Vec<u8> = refined
        .into_iter()
        .map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
        .collect();
    GrayImage::from_raw(w, h, raw).unwrap_or_else(|| GrayImage::new(w, h))
}
