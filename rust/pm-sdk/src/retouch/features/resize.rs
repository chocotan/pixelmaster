use pm_render_contract::math::bilinear_mix_f32;
use rayon::prelude::*;

// Half-pixel INTER_LINEAR sampling, including replicated edges.
pub(super) fn axis(i: usize, src: usize, dst: usize) -> (usize, usize, f32) {
    let f = ((i as f64 + 0.5) * (src as f64 / dst as f64) - 0.5) as f32;
    let base = f.floor();
    (base as usize, ((base + 1.) as usize).min(src - 1), f - base)
}

/// Jawline and Qyd mix each horizontal pair before the vertical pass.
pub(super) fn resize_f32<const C: usize>(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    resize_linear::<C>(src, [sw, sh], [dw, dh], axis, bilinear_mix_f32)
}

/// Neck and de-oil residuals instead accumulate the four weighted values
/// in row-major order. Avoid reassociating these f32 operations.
#[inline]
fn weighted_sum(a: f32, b: f32, c: f32, d: f32, u: f32, v: f32) -> f32 {
    a * ((1. - u) * (1. - v)) + b * (u * (1. - v)) + c * ((1. - u) * v) + d * (u * v)
}

pub(super) fn resize_bilinear_f32<const C: usize>(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    resize_linear::<C>(src, [sw, sh], [dw, dh], axis, weighted_sum)
}

pub(super) fn upsample_2x_f32<const C: usize>(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    // Clamp the continuous position before computing the edge fraction.
    let clamped = |i: usize, n: usize, _: usize| {
        let p = ((i as f32 + 0.5) * 0.5 - 0.5).clamp(0., (n - 1) as f32);
        let left = p.floor() as usize;
        (left, (left + 1).min(n - 1), p - left as f32)
    };
    resize_linear::<C>(src, [w, h], [w * 2, h * 2], clamped, weighted_sum)
}

fn resize_linear<const C: usize>(
    src: &[f32],
    [sw, sh]: [usize; 2],
    [dw, dh]: [usize; 2],
    coord: impl Fn(usize, usize, usize) -> (usize, usize, f32) + Sync,
    mix: impl Fn(f32, f32, f32, f32, f32, f32) -> f32 + Sync,
) -> Vec<f32> {
    let xs: Vec<_> = (0..dw).map(|x| coord(x, sw, dw)).collect();
    let mut out = vec![0.; dw * dh * C];
    out.par_chunks_exact_mut(dw * C)
        .enumerate()
        .for_each(|(y, row)| {
            let (y0, y1, ty) = coord(y, sh, dh);
            for (pixel, &(x0, x1, tx)) in row.chunks_exact_mut(C).zip(&xs) {
                for (c, channel) in pixel.iter_mut().enumerate() {
                    *channel = mix(
                        src[(y0 * sw + x0) * C + c],
                        src[(y0 * sw + x1) * C + c],
                        src[(y1 * sw + x0) * C + c],
                        src[(y1 * sw + x1) * C + c],
                        tx,
                        ty,
                    );
                }
            }
        });
    out
}

pub(super) fn resize_u8<const C: usize>(
    src: &[u8],
    w: usize,
    h: usize,
    dw: usize,
    dh: usize,
) -> Vec<u8> {
    let coord = |i, n, m| {
        let (a, b, t) = axis(i, n, m);
        (a, b, (t * 2048.).round_ties_even() as u32)
    };
    let xs: Vec<_> = (0..dw).map(|x| coord(x, w, dw)).collect();
    let mut out = vec![0; dw * dh * C];
    out.par_chunks_exact_mut(dw * C)
        .enumerate()
        .for_each(|(y, row)| {
            let (y0, y1, ty) = coord(y, h, dh);
            for (pixel, &(x0, x1, tx)) in row.chunks_exact_mut(C).zip(&xs) {
                for (c, dst) in pixel.iter_mut().enumerate() {
                    // U8 resize truncates both vertical products before the final rounding.
                    let sample = |j: usize| {
                        let a = src[(j * w + x0) * C + c] as u32;
                        let b = src[(j * w + x1) * C + c] as u32;
                        (a * (2048 - tx) + b * tx) >> 4
                    };
                    *dst = ((((sample(y0) * (2048 - ty)) >> 16) + ((sample(y1) * ty) >> 16) + 2)
                        >> 2) as u8;
                }
            }
        });
    out
}

pub(super) fn crop_rgb<T: Copy>(src: &[T], stride: usize, [x, y, w, h]: [usize; 4]) -> Vec<T> {
    let mut out = Vec::with_capacity(w * h * 3);
    for j in y..y + h {
        out.extend_from_slice(&src[(j * stride + x) * 3..(j * stride + x + w) * 3]);
    }
    out
}

pub(super) fn downsample_2x_u8<const C: usize>(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let (dw, dh) = (w / 2, h / 2);
    let mut out = vec![0u8; dw * dh * C];
    out.par_chunks_exact_mut(dw * C)
        .enumerate()
        .for_each(|(y, row)| {
            let r0 = (2 * y) * w * C;
            let r1 = (2 * y + 1) * w * C;
            for x in 0..dw {
                let x0 = (2 * x) * C;
                let x1 = (2 * x + 1) * C;
                let d = x * C;
                for c in 0..C {
                    let s00 = u32::from(src[r0 + x0 + c]);
                    let s10 = u32::from(src[r0 + x1 + c]);
                    let s01 = u32::from(src[r1 + x0 + c]);
                    let s11 = u32::from(src[r1 + x1 + c]);
                    row[d + c] = ((s00 + s10 + s01 + s11 + 2) >> 2) as u8;
                }
            }
        });
    out
}
