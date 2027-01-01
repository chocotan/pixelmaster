//! Filtering kernels shared by zone selectors, anatomical masks and ROI protection.
use rayon::prelude::*;
use std::collections::VecDeque;

#[inline]
fn reflect101(mut i: isize, len: isize) -> usize {
    if len <= 1 {
        return 0;
    }
    while i < 0 || i >= len {
        i = if i < 0 { -i } else { 2 * len - i - 2 };
    }
    i as usize
}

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

/// O(N) 1D sliding-window max/min using a monotonic deque (handles arbitrary kernel sizes fast).
pub(super) fn morph_1d_f32(
    src: &[f32],
    dst: &mut [f32],
    k: usize,
    is_max: bool,
    dq: &mut VecDeque<usize>,
) {
    let n = src.len();
    let r = k / 2;
    dq.clear();
    let mut right = 0usize;
    for (i, value) in dst[..n].iter_mut().enumerate() {
        let hi = (i + r).min(n - 1);
        while right <= hi {
            let v = src[right];
            while let Some(&back) = dq.back() {
                if (is_max && src[back] <= v) || (!is_max && src[back] >= v) {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(right);
            right += 1;
        }
        let lo = i.saturating_sub(r);
        while let Some(&front) = dq.front() {
            if front < lo {
                dq.pop_front();
            } else {
                break;
            }
        }
        *value = src[*dq.front().unwrap()];
    }
}

pub(super) fn morph_box_f32(src: &[f32], w: usize, h: usize, k: usize, is_max: bool) -> Vec<f32> {
    if k <= 1 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(d, s)| {
            let mut dq = VecDeque::with_capacity(k + 1);
            morph_1d_f32(s, d, k, is_max, &mut dq);
        });
    let mut out_t = vec![0.0_f32; w * h];
    out_t
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, col)| {
            let mut s = vec![0.0_f32; h];
            for y in 0..h {
                s[y] = tmp[y * w + x];
            }
            let mut dq = VecDeque::with_capacity(k + 1);
            morph_1d_f32(&s, col, k, is_max, &mut dq);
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

/// O(N) binary box dilation (`cv2.dilate(bin, ones((k, k)))`).
pub(super) fn dilate_binary_u8(src: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
    let r = k / 2;
    if r == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0u8; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(d, s)| {
            let mut count = 0usize;
            for &v in &s[..=r.min(w - 1)] {
                count += usize::from(v != 0);
            }
            for x in 0..w {
                d[x] = u8::from(count > 0);
                if x >= r {
                    count -= usize::from(s[x - r] != 0);
                }
                if x + r + 1 < w {
                    count += usize::from(s[x + r + 1] != 0);
                }
            }
        });
    let mut out_t = vec![0u8; w * h];
    out_t
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, col)| {
            let mut count = 0usize;
            for y in 0..=r.min(h - 1) {
                count += usize::from(tmp[y * w + x] != 0);
            }
            for y in 0..h {
                col[y] = u8::from(count > 0);
                if y >= r {
                    count -= usize::from(tmp[(y - r) * w + x] != 0);
                }
                if y + r + 1 < h {
                    count += usize::from(tmp[(y + r + 1) * w + x] != 0);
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

#[inline]
pub(super) fn smoothstep_f32(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact O(N) Felzenszwalb-Huttenlocher 1D squared Euclidean distance transform.
fn dt_1d_sq(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        let qf = q as f32;
        loop {
            let vk = v[k];
            let vkf = vk as f32;
            let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    k = 0;
    for (q, value) in out[..n].iter_mut().enumerate() {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let d = qf - v[k] as f32;
        *value = d * d + f[v[k]];
    }
}

/// Exact 2D Euclidean distance to the nearest non-zero pixel in `mask_u8` (`0.0` inside mask).
pub(super) fn euclidean_distance_transform_outside(mask_u8: &[u8], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    if !mask_u8.iter().any(|&v| v != 0) {
        return vec![1.0e6_f32; n];
    }
    let inf = 1.0e12_f32;
    let mut row_dt = vec![0.0_f32; n];
    row_dt
        .par_chunks_exact_mut(w)
        .zip(mask_u8.par_chunks_exact(w))
        .for_each(|(dst, src)| {
            let mut f = vec![0.0_f32; w];
            for x in 0..w {
                f[x] = if src[x] != 0 { 0.0 } else { inf };
            }
            let mut v = vec![0usize; w];
            let mut z = vec![0.0_f32; w + 1];
            dt_1d_sq(&f, dst, &mut v, &mut z);
        });
    let mut col_t = vec![0.0_f32; n];
    col_t
        .par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, dst)| {
            let mut f = vec![0.0_f32; h];
            for y in 0..h {
                f[y] = row_dt[y * w + x];
            }
            let mut v = vec![0usize; h];
            let mut z = vec![0.0_f32; h + 1];
            dt_1d_sq(&f, dst, &mut v, &mut z);
        });
    let mut out = vec![0.0_f32; n];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w {
                row[x] = col_t[x * h + y].max(0.0).sqrt();
            }
        });
    out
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
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(dst, row)| {
            for (x, value) in dst.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for (ki, &kw) in K.iter().enumerate() {
                    let sx = reflect101(x as isize + ki as isize - 4, w as isize);
                    acc += row[sx] * kw;
                }
                *value = acc;
            }
        });
    let mut out = vec![0.0_f32; w * h];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let ys: [usize; 9] =
                std::array::from_fn(|ki| reflect101(y as isize + ki as isize - 4, h as isize));
            for x in 0..w {
                let mut acc = 0.0_f32;
                for ki in 0..9 {
                    acc += tmp[ys[ki] * w + x] * K[ki];
                }
                row[x] = acc;
            }
        });
    out
}
