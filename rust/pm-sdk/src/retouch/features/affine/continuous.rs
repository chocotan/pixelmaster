//! Continuous bilinear sampling. JW and QYG residuals retain the f64
//! coordinate up to the fractional f32 weights. No 1/32 pixel snapping.
use super::{Affine2x3, Similarity};
use rayon::prelude::*;

/// JW supplies the inverse map and a constant border. Protection uses
/// white outside the crop, while RGB and neck support use black.
pub(in crate::retouch::features) fn warp_affine_u8<const C: usize>(
    src: &[u8],
    source: [usize; 2],
    target: [usize; 2],
    to_source: Affine2x3,
    border: u8,
) -> Vec<u8> {
    warp::<C, _>(
        src,
        source,
        target,
        |x, y| to_source.apply(x, y),
        Some(border),
        |v| v.round().clamp(0., 255.) as u8,
    )
}

/// QYG supplies the forward transform and accumulates only valid taps.
pub(in crate::retouch::features) fn warp_f32_rgb(
    fit: Similarity,
    src: &[f32],
    source: [usize; 2],
    target: [usize; 2],
) -> Vec<f32> {
    let inv = fit.inverse();
    warp::<3, _>(src, source, target, |x, y| inv.project(x, y), None, |v| v)
}

fn warp<const C: usize, T: Copy + Default + Into<f32> + Send + Sync>(
    src: &[T],
    [sw, sh]: [usize; 2],
    [dw, dh]: [usize; 2],
    lookup: impl Fn(f64, f64) -> [f64; 2] + Sync,
    border: Option<T>,
    encode: impl Fn(f32) -> T + Sync,
) -> Vec<T> {
    let mut out = vec![border.unwrap_or_default(); dw * dh * C];
    out.par_chunks_exact_mut(dw * C)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.chunks_exact_mut(C).enumerate() {
                let [sx, sy] = lookup(x as f64, y as f64);
                if sx < -1. || sy < -1. || sx > sw as f64 || sy > sh as f64 {
                    continue;
                }
                let i = sx.floor() as isize;
                let j = sy.floor() as isize;
                let u = (sx - i as f64) as f32;
                let v = (sy - j as f64) as f32;
                let mut acc = [0.0_f32; C];
                for (px, py, weight) in [
                    (i, j, (1. - u) * (1. - v)),
                    (i + 1, j, u * (1. - v)),
                    (i, j + 1, (1. - u) * v),
                    (i + 1, j + 1, u * v),
                ] {
                    if (px as usize) < sw && (py as usize) < sh {
                        let start = (py as usize * sw + px as usize) * C;
                        for c in 0..C {
                            acc[c] += src[start + c].into() * weight;
                        }
                    } else if let Some(value) = border {
                        for channel in &mut acc {
                            *channel += value.into() * weight;
                        }
                    }
                }
                pixel.copy_from_slice(&acc.map(&encode));
            }
        });
    out
}
