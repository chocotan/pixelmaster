//! Similarity alignment, quantized bicubic sampling and model RGB packing.
use super::super::affine::{fit_variance, fixed, SAMPLE_ROUND, SAMPLE_SCALE, SAMPLE_SHIFT};
use anyhow::{ensure, Result};
pub(super) use pm_render_contract::geometry::Affine2x3;

pub(super) fn fit_similarity(src: &[[f32; 2]], dst: &[[f32; 2]]) -> Result<Affine2x3> {
    let n = src.len().min(dst.len());
    ensure!(n >= 142, "eyelid_v2 requires >= 142 landmarks");
    let fit = fit_variance(src, dst, 1., 1e-10)
        .ok_or_else(|| anyhow::anyhow!("eyelid_v2 degenerate 194 landmarks"))?;
    let det = fit.scale_squared();
    ensure!(
        det.is_finite() && det > 1e-12,
        "eyelid_v2 singular similarity"
    );
    Ok(fit.as_affine())
}

/// The eyelid fit rejects equality at this cutoff before bicubic resampling.
pub(super) fn inverse(matrix: Affine2x3) -> Result<Affine2x3> {
    const MIN_ABS_DET: f64 = 1e-12;
    matrix
        .inverse_if(|magnitude| magnitude > MIN_ABS_DET)
        .ok_or_else(|| anyhow::anyhow!("eyelid_v2 singular affine"))
}

#[inline]
pub(super) fn sat8_round_even(v: f32) -> u8 {
    v.round_ties_even().clamp(0.0, 255.0) as u8
}

/// Keys bicubic kernel matching OpenCV `INTER_CUBIC` (`a = -0.75`).
#[inline]
fn cubic_weights(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let w0 = ((A * (t + 1.0) - 5.0 * A) * (t + 1.0) + 8.0 * A) * (t + 1.0) - 4.0 * A;
    let w1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
    let t2 = 1.0 - t;
    let w2 = ((A + 2.0) * t2 - (A + 3.0)) * t2 * t2 + 1.0;
    let w3 = 1.0 - w0 - w1 - w2;
    [w0, w1, w2, w3]
}

#[inline]
pub(super) fn sample_bicubic_border<T: Copy + Into<f32>>(
    src: &[T],
    sw: usize,
    sh: usize,
    u: f32,
    v: f32,
    clamp_border: bool,
) -> [f32; 3] {
    let ix = u.floor() as isize;
    let iy = v.floor() as isize;
    let wx = cubic_weights(u - ix as f32);
    let wy = cubic_weights(v - iy as f32);
    let max_x = sw as isize - 1;
    let max_y = sh as isize - 1;
    let mut acc = [0.0_f32; 3];
    for ky in 0..4 {
        let py_raw = iy + ky as isize - 1;
        let py = if clamp_border {
            py_raw.clamp(0, max_y) as usize
        } else if py_raw < 0 || py_raw > max_y {
            continue;
        } else {
            py_raw as usize
        };
        let wy_k = wy[ky];
        let row = py * sw;
        for kx in 0..4 {
            let px_raw = ix + kx as isize - 1;
            let px = if clamp_border {
                px_raw.clamp(0, max_x) as usize
            } else if px_raw < 0 || px_raw > max_x {
                continue;
            } else {
                px_raw as usize
            };
            let w = wy_k * wx[kx];
            let base = (row + px) * 3;
            acc[0] += src[base].into() * w;
            acc[1] += src[base + 1].into() * w;
            acc[2] += src[base + 2].into() * w;
        }
    }
    acc
}

/// Resize RGB bytes or continuous RGB residuals at the same pixel centers.
/// The caller chooses the output quantization, preserving FP32 model residuals.
pub(super) fn resize_bicubic_rgb<T: Copy + Default + Into<f32>>(
    src: &[T],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    convert: impl Fn(f32) -> T,
) -> Vec<T> {
    let mut dst = vec![T::default(); dw * dh * 3];
    let sx = sw as f32 / dw as f32;
    let sy = sh as f32 / dh as f32;
    for y in 0..dh {
        let v = (y as f32 + 0.5) * sy - 0.5;
        let row = y * dw * 3;
        for x in 0..dw {
            let u = (x as f32 + 0.5) * sx - 0.5;
            let c = sample_bicubic_border(src, sw, sh, u, v, true);
            let k = row + x * 3;
            dst[k..k + 3].copy_from_slice(&c.map(&convert));
        }
    }
    dst
}

pub(super) fn rgb_to_nchw(rgb: &[u8]) -> Vec<f32> {
    let plane = rgb.len() / 3;
    let mut nchw = vec![0.0_f32; rgb.len()];
    for (i, pixel) in rgb.chunks_exact(3).enumerate() {
        nchw[i] = f32::from(pixel[0]) * (1.0 / 255.0);
        nchw[plane + i] = f32::from(pixel[1]) * (1.0 / 255.0);
        nchw[2 * plane + i] = f32::from(pixel[2]) * (1.0 / 255.0);
    }
    nchw
}

pub(super) fn warp_affine_bicubic_u8_rgb(
    src: &[u8],
    sw: usize,
    sh: usize,
    inv: Affine2x3,
    [left, top, dw, dh]: [usize; 4],
) -> Vec<u8> {
    let mut dst = vec![0u8; dw * dh * 3];
    // OpenCV affine tables round each part of the map at 1/1024 px
    // before quantizing to the 1/32 px interpolation grid.
    let m = inv.m;
    for y in 0..dh {
        let yf = (top + y) as f64;
        let ox = fixed(m[0][1] * yf + m[0][2]) + SAMPLE_ROUND;
        let oy = fixed(m[1][1] * yf + m[1][2]) + SAMPLE_ROUND;
        let row = y * dw * 3;
        for x in 0..dw {
            let xf = (left + x) as f64;
            let u = ((ox + fixed(m[0][0] * xf)) >> SAMPLE_SHIFT) as f32 / SAMPLE_SCALE as f32;
            let v = ((oy + fixed(m[1][0] * xf)) >> SAMPLE_SHIFT) as f32 / SAMPLE_SCALE as f32;
            let c = sample_bicubic_border(src, sw, sh, u, v, false);
            let k = row + x * 3;
            dst[k] = sat8_round_even(c[0]);
            dst[k + 1] = sat8_round_even(c[1]);
            dst[k + 2] = sat8_round_even(c[2]);
        }
    }
    dst
}
