//! Filtering kernels shared by zone selectors, anatomical masks and ROI protection.
pub(super) use pm_render_contract::math::smoothstep_rising as smoothstep_f32;
use crate::retouch::dsp::morphology;
use pm_render_contract::raster::{reflect101, BoxWindow, Morphology};
use rayon::prelude::*;
use std::collections::VecDeque;

/// Separable `cv2.blur(src, (kx, ky), BORDER_REFLECT_101)` in parallel.
pub(super) fn box_blur_reflect101_f32(
    src: &[f32],
    w: usize,
    h: usize,
    kx: usize,
    ky: usize,
) -> Vec<f32> {
    let mut tmp = if kx <= 1 {
        src.to_vec()
    } else {
        let ax = (kx / 2) as isize;
        let inv = 1.0 / kx as f32;
        let mut buf = vec![0.0_f32; w * h];
        buf.par_chunks_exact_mut(w)
            .zip(src.par_chunks_exact(w))
            .for_each(|(d, s)| {
                let mut sum = 0.0_f64;
                for i in 0..kx {
                    sum += f64::from(s[reflect101(i as isize - ax, w as isize)]);
                }
                for x in 0..w {
                    d[x] = (sum as f32) * inv;
                    let add = s[reflect101(x as isize + kx as isize - ax, w as isize)];
                    let sub = s[reflect101(x as isize - ax, w as isize)];
                    sum += f64::from(add) - f64::from(sub);
                }
            });
        buf
    };
    if ky <= 1 {
        return tmp;
    }
    let ay = (ky / 2) as isize;
    let inv = 1.0 / ky as f32;
    let mut out_t = vec![0.0_f32; w * h];
    out_t
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, col)| {
            let mut sum = 0.0_f64;
            for i in 0..ky {
                sum += f64::from(tmp[reflect101(i as isize - ay, h as isize) * w + x]);
            }
            for (y, value) in col.iter_mut().enumerate() {
                *value = (sum as f32) * inv;
                let add = tmp[reflect101(y as isize + ky as isize - ay, h as isize) * w + x];
                let sub = tmp[reflect101(y as isize - ay, h as isize) * w + x];
                sum += f64::from(add) - f64::from(sub);
            }
        });
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w {
                row[x] = out_t[x * h + y];
            }
        });
    tmp
}

/// Separable `cv2.blur(src, (k, k), BORDER_CONSTANT, borderValue=0)`.
pub(super) fn box_blur_zero_f32(src: &[f32], w: usize, h: usize, k: usize) -> Vec<f32> {
    if k <= 1 {
        return src.to_vec();
    }
    let r = (k / 2) as isize;
    let inv = 1.0 / k as f32;
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(d, s)| {
            let mut sum = 0.0_f64;
            for i in 0..k {
                let idx = i as isize - r;
                if idx >= 0 && (idx as usize) < w {
                    sum += f64::from(s[idx as usize]);
                }
            }
            for (x, value) in d.iter_mut().enumerate() {
                *value = (sum as f32) * inv;
                let add_i = x as isize + k as isize - r;
                let sub_i = x as isize - r;
                if add_i >= 0 && (add_i as usize) < w {
                    sum += f64::from(s[add_i as usize]);
                }
                if sub_i >= 0 && (sub_i as usize) < w {
                    sum -= f64::from(s[sub_i as usize]);
                }
            }
        });
    let mut out_t = vec![0.0_f32; w * h];
    out_t
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, col)| {
            let mut sum = 0.0_f64;
            for i in 0..k {
                let idx = i as isize - r;
                if idx >= 0 && (idx as usize) < h {
                    sum += f64::from(tmp[idx as usize * w + x]);
                }
            }
            for (y, value) in col.iter_mut().enumerate() {
                *value = (sum as f32) * inv;
                let add_i = y as isize + k as isize - r;
                let sub_i = y as isize - r;
                if add_i >= 0 && (add_i as usize) < h {
                    sum += f64::from(tmp[add_i as usize * w + x]);
                }
                if sub_i >= 0 && (sub_i as usize) < h {
                    sum -= f64::from(tmp[sub_i as usize * w + x]);
                }
            }
        });
    tmp.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w {
                row[x] = out_t[x * h + y];
            }
        });
    tmp
}

fn extrema_op(is_max: bool) -> Morphology {
    if is_max { Morphology::Dilate } else { Morphology::Erode }
}

pub(super) fn morph_1d_f32(
    src: &[f32],
    dst: &mut [f32],
    k: usize,
    is_max: bool,
    queue: &mut VecDeque<usize>,
) {
    BoxWindow::centered(k / 2).extrema_line(extrema_op(is_max), src, dst, queue);
}

pub(super) fn morph_box_f32(src: &[f32], w: usize, h: usize, k: usize, is_max: bool) -> Vec<f32> {
    if k <= 1 {
        return src.to_vec();
    }
    morphology::extrema(src, [w, h], BoxWindow::centered(k / 2), extrema_op(is_max))
}

pub(super) fn dilate_binary_u8(src: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
    morphology::dilate_binary_box(src, w, h, k / 2)
}

/// Row-first distance in pixels (not squared) to nonzero mask support.
pub(super) fn euclidean_distance_transform_outside(mask_u8: &[u8], w: usize, h: usize) -> Vec<f32> {
    use pm_render_contract::raster::DistanceLine;

    const EMPTY_DISTANCE: f32 = 1_000_000.0;
    if !mask_u8.iter().any(|&v| v != 0) {
        return vec![EMPTY_DISTANCE; w * h];
    }
    let mut rows = vec![0.0; w * h];
    rows.par_chunks_exact_mut(w)
        .zip(mask_u8.par_chunks_exact(w))
        .for_each_init(
            || (DistanceLine::new(w), vec![0.0; w]),
            |(line, costs), (dst, src)| {
                for (v, &mask) in costs.iter_mut().zip(src) {
                    *v = if mask != 0 { 0.0 } else { EMPTY_DISTANCE * EMPTY_DISTANCE };
                }
                line.transform(costs, dst);
            },
        );
    let mut columns = vec![0.0; w * h];
    columns.par_chunks_exact_mut(h)
        .enumerate()
        .for_each_init(
            || (DistanceLine::new(h), vec![0.0; h]),
            |(line, costs), (x, dst)| {
                for y in 0..h {
                    costs[y] = rows[y * w + x];
                }
                line.transform(costs, dst);
            },
        );
    rows.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w {
                row[x] = columns[x * h + y].max(0.0).sqrt();
            }
        });
    rows
}

/// Separable 9x9 Gaussian blur (`sigma = 2.0`, `BORDER_REFLECT_101`), matching `cv2.GaussianBlur(..., (9,9), 2.0)`.
pub(super) fn gaussian_blur_9x9_sigma2_f32(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    // Unnormalized exp(-d^2 / (2 * 2.0^2)) for d in -4..=4, normalized to sum == 1.0.
    const K: [f32; 9] = [
        0.027_630_55,
        0.066_282_25,
        0.123_831_54,
        0.180_173_82,
        0.204_163_69,
        0.180_173_82,
        0.123_831_54,
        0.066_282_25,
        0.027_630_55,
    ];
    use pm_render_contract::raster::{Border, SeparableKernel};
    let kernel = SeparableKernel::new(&K, Border::Reflect101);
    let mut tmp = vec![0.0; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(dst, row)| kernel.horizontal(row, dst, 1));
    let mut out = vec![0.0; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| kernel.vertical(&tmp, y, row));
    out
}
