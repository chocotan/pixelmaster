/// Anti-aliased box-area resampling when downsampling (`sw > dw` or `sh > dh`) via a 2D
/// summed-area table, falling back to bilinear interpolation when upsampling.
/// Use complete source cells at the boundary, preserving the existing footprint
/// for thin hats, eyeglasses and hair across field resolutions.
pub(super) fn resample_area_or_bilerp(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    if sw > dw || sh > dh {
        let sat_w = sw + 1;
        let mut sat = vec![0.0f64; sat_w * (sh + 1)];
        for y in 0..sh {
            let mut row_acc = 0.0f64;
            let src_row = &src[y * sw..(y + 1) * sw];
            let prev_off = y * sat_w;
            let cur_off = (y + 1) * sat_w;
            for x in 0..sw {
                row_acc += src_row[x] as f64;
                sat[cur_off + x + 1] = sat[prev_off + x + 1] + row_acc;
            }
        }
        let sx = sw as f64 / dw as f64;
        let sy = sh as f64 / dh as f64;
        for fy in 0..dh {
            let y0 = ((fy as f64 * sy).floor() as usize).min(sh - 1);
            let y1 = (((fy + 1) as f64 * sy).ceil() as usize).clamp(y0 + 1, sh);
            let r0 = y0 * sat_w;
            let r1 = y1 * sat_w;
            let out_row = &mut out[fy * dw..(fy + 1) * dw];
            for fx in 0..dw {
                let x0 = ((fx as f64 * sx).floor() as usize).min(sw - 1);
                let x1 = (((fx + 1) as f64 * sx).ceil() as usize).clamp(x0 + 1, sw);
                let area = ((x1 - x0) * (y1 - y0)) as f64;
                let sum = sat[r1 + x1] - sat[r0 + x1] - sat[r1 + x0] + sat[r0 + x0];
                out_row[fx] = (sum / area) as f32;
            }
        }
        return out;
    }
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for fy in 0..dh {
        let py_f = ((fy as f32 + 0.5) * sy - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = py_f.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let ty = py_f - y0 as f32;
        let row0 = y0 * sw;
        let row1 = y1 * sw;
        let out_row = &mut out[fy * dw..(fy + 1) * dw];
        for fx in 0..dw {
            let px_f = ((fx as f32 + 0.5) * sx - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = px_f.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let tx = px_f - x0 as f32;
            let top = src[row0 + x0] + (src[row0 + x1] - src[row0 + x0]) * tx;
            let bot = src[row1 + x0] + (src[row1 + x1] - src[row1 + x0]) * tx;
            out_row[fx] = top + (bot - top) * ty;
        }
    }
    out
}

/// Separable continuous-sigma Gaussian blur with clamped edge replication.
/// Callers pass sigma in grid pixels for their requested field size.
pub(super) fn gaussian_blur_f32(buf: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma <= 0.1 || w < 2 || h < 2 {
        return;
    }
    let radius = ((2.5 * sigma).ceil() as usize).max(1);
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut half_k = Vec::with_capacity(radius + 1);
    let mut weight_sum = 1.0f32;
    half_k.push(1.0f32);
    for i in 1..=radius {
        let w_i = (-(i as f32 * i as f32) * inv_2s2).exp();
        half_k.push(w_i);
        weight_sum += 2.0 * w_i;
    }
    let inv_sum = 1.0 / weight_sum;
    for k in &mut half_k {
        *k *= inv_sum;
    }

    use rayon::prelude::*;
    let mut tmp = vec![0.0f32; w * h];
    let src_ref: &[f32] = buf;
    let k_ref: &[f32] = &half_k;
    let w_max = w - 1;
    let h_max = h - 1;

    // Horizontal pass
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let row = &src_ref[y * w..(y + 1) * w];
            let k0 = k_ref[0];
            for x in 0..w {
                let mut acc = row[x] * k0;
                for d in 1..=radius {
                    let xl = x.saturating_sub(d);
                    let xr = (x + d).min(w_max);
                    acc += (row[xl] + row[xr]) * k_ref[d];
                }
                out_row[x] = acc;
            }
        });

    // Vertical pass (cache-friendly row-major accumulation)
    let tmp_ref: &[f32] = &tmp;
    buf.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, out_row)| {
            let k0 = k_ref[0];
            let center = &tmp_ref[y * w..(y + 1) * w];
            for x in 0..w {
                out_row[x] = center[x] * k0;
            }
            for d in 1..=radius {
                let kd = k_ref[d];
                let yt = y.saturating_sub(d);
                let yb = (y + d).min(h_max);
                let top = &tmp_ref[yt * w..(yt + 1) * w];
                let bot = &tmp_ref[yb * w..(yb + 1) * w];
                for x in 0..w {
                    out_row[x] += (top[x] + bot[x]) * kd;
                }
            }
        });
}
