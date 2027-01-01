//! Qyd's 1024 LM194 alignment and unmirrored, rectangular eye/strip windows.
use super::super::resize::{axis, resize_u8};
use anyhow::{ensure, Result};
use rayon::prelude::*;

pub(super) const N: usize = 1024;
pub(super) type Points = [[f32; 2]; 194];
pub(super) type Window = [usize; 4];

#[derive(Clone, Copy)]
struct Fit {
    a: f64,
    b: f64,
    y_sign: f64,
    tx: f64,
    ty: f64,
}

impl Fit {
    fn new(src: &Points, dst: &Points, y_sign: f64) -> Result<Self> {
        let mean = |p: &Points, c: usize| p.iter().map(|q| f64::from(q[c])).sum::<f64>() / 194.;
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut var, mut dot, mut cross) = (0., 0., 0.);
        for (s, t) in src.iter().zip(dst) {
            let (x, y, u, v) = (
                f64::from(s[0]) - sx,
                y_sign * (f64::from(s[1]) - sy),
                f64::from(t[0]) - dx,
                f64::from(t[1]) - dy,
            );
            var += x * x + y * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        ensure!(var > 1e-12 && var.is_finite(), "Qyd degenerate LM194");
        let (a, b) = (dot / var, cross / var);
        let fit = Self {
            a,
            b,
            y_sign,
            tx: dx - a * sx + b * y_sign * sy,
            ty: dy - b * sx - a * y_sign * sy,
        };
        ensure!(
            fit.det() > 1e-20 && [a, b, fit.tx, fit.ty].iter().all(|v| v.is_finite()),
            "Qyd invalid similarity fit"
        );
        Ok(fit)
    }
    fn det(self) -> f64 {
        self.a * self.a + self.b * self.b
    }
    fn at(self, x: f64, y: f64) -> [f64; 2] {
        let y = self.y_sign * y;
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }
    fn inverse(self) -> Self {
        let (a, b) = (self.a / self.det(), -self.y_sign * self.b / self.det());
        Self {
            a,
            b,
            y_sign: self.y_sign,
            tx: -a * self.tx + b * self.y_sign * self.ty,
            ty: -b * self.tx - a * self.y_sign * self.ty,
        }
    }
    // Match OpenCV's affine INTER_LINEAR coordinate table (5 fractional bits).
    fn coordinates(self, w: usize, h: usize) -> Result<Vec<(i64, i64)>> {
        let inv = self.inverse();
        let fixed = |v: f64| (v * 1024.).round_ties_even() as i64;
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            let [u, v] = inv.at(0., y as f64);
            let ox = fixed(u) + 16;
            let oy = fixed(v) + 16;
            for x in 0..w {
                let fx = ox.saturating_add(fixed(inv.a * x as f64));
                let fy = oy.saturating_add(fixed(inv.b * x as f64));
                ensure!(
                    fx.unsigned_abs() < 1 << 31 && fy.unsigned_abs() < 1 << 31,
                    "Qyd affine coordinate overflow"
                );
                out.push((fx >> 5, fy >> 5));
            }
        }
        Ok(out)
    }
    fn warp<const C: usize>(
        self,
        src: &[f32],
        sw: usize,
        sh: usize,
        dw: usize,
        dh: usize,
    ) -> Result<Vec<f32>> {
        ensure!(src.len() == sw * sh * C, "Qyd warp shape mismatch");
        let coordinates = self.coordinates(dw, dh)?;
        let mut out = vec![0.; dw * dh * C];
        out.par_chunks_exact_mut(C)
            .zip(coordinates.par_iter())
            .for_each(|(dst, &(fx, fy))| {
                let (x, y, u, v) = (
                    fx >> 5,
                    fy >> 5,
                    (fx & 31) as f32 * (1. / 32.),
                    (fy & 31) as f32 * (1. / 32.),
                );
                for (i, j, k) in [
                    (x, y, (1. - u) * (1. - v)),
                    (x + 1, y, u * (1. - v)),
                    (x, y + 1, (1. - u) * v),
                    (x + 1, y + 1, u * v),
                ] {
                    if (i as usize) < sw && (j as usize) < sh {
                        for c in 0..C {
                            dst[c] += src[(j as usize * sw + i as usize) * C + c] * k;
                        }
                    }
                }
            });
        Ok(out)
    }
}

pub(super) struct Geometry {
    pub(super) rect: [u32; 4],
    pub(super) points: Points,
    pub(super) windows: Vec<(&'static str, Window)>,
    fit: Fit,
}
impl Geometry {
    pub(super) fn new(
        points: &Points,
        target: &Points,
        visibility: &[f32],
        full: (u32, u32),
        y_sign: f64,
    ) -> Result<Option<Self>> {
        ensure!(
            full.0 > 0
                && full.1 > 0
                && visibility.len() == 142
                && visibility
                    .iter()
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
            "Qyd requires valid PM142 visibility"
        );
        let inv = Fit::new(points, target, y_sign)?.inverse();
        let corners = [
            inv.at(0., 0.),
            inv.at(0., N as f64),
            inv.at(N as f64, 0.),
            inv.at(N as f64, N as f64),
        ];
        ensure!(
            corners
                .iter()
                .flatten()
                .all(|v| v.is_finite() && v.abs() < i32::MAX as f64),
            "Qyd invalid face bounds"
        );
        let rect = std::array::from_fn(|i| {
            let c = i % 2;
            let p = if i < 2 {
                corners
                    .iter()
                    .map(|p| p[c])
                    .fold(f64::INFINITY, f64::min)
                    .floor()
            } else {
                corners
                    .iter()
                    .map(|p| p[c])
                    .fold(f64::NEG_INFINITY, f64::max)
                    .floor()
                    + 1.
            };
            p.clamp(0., f64::from([full.0, full.1][c] - 1)) as u32
        });
        let [l, t, r, b] = rect;
        if r - l < 10 || b - t < 10 {
            return Ok(None);
        }
        let local = points.map(|[x, y]| [x - l as f32, y - t as f32]);
        let fit = Fit::new(&local, target, y_sign)?;
        let aligned = local.map(|[x, y]| fit.at(f64::from(x), f64::from(y)).map(|v| v as f32));
        let x = |i: usize| aligned[i][0];
        let y = |i: usize| aligned[i][1];
        let (dl, dr) = (x(54) - x(109), x(141) - x(54));
        let yaw = dl.abs().max(dr.abs()) > 4.1 * dl.abs().min(dr.abs());
        if yaw && (y(108) - y(193)).abs() < 0.95 * (x(141) - x(109)).abs() {
            return Ok(None);
        }
        let hn = y(58) - y(54);
        let (wl, wr) = (
            (x(54) - x(161)).max(hn) as i64,
            (x(9) - x(54) + 4.).max(hn) as i64,
        );
        let base = x(72) as i64;
        let xmax = (136..141).map(x).fold(f32::NEG_INFINITY, f32::max);
        let xr = base
            + if (xmax - (base + 5) as f32) as i64 >= (0.8 * wr as f32) as i64 {
                5
            } else {
                -25
            };
        let mut windows = Vec::new();
        for (side, i, j, d, left, width) in [
            ("L", 18, 109, dl, x(161) as i64, wl),
            ("R", 36, 141, dr, xr, wr),
        ] {
            if (d as i64) < 57 || visibility[i + 4..i + 8].iter().all(|v| *v < 0.1) {
                continue;
            }
            let top = ((i..i + 5).map(y).fold(y(54).min(y(j)), f32::min) + 10.) as i64;
            // Negative eye origins are a documented legal skip; other invalid windows fail closed.
            if top < 0 || width <= 0 {
                continue;
            }
            let h = (3 * width) >> 2;
            ensure!(
                left >= 0 && h > 0 && left + width <= N as i64 && top + h <= N as i64,
                "Qyd {side} out-of-bounds window"
            );
            windows.push((
                side,
                [left as usize, top as usize, width as usize, h as usize],
            ));
        }
        if windows.is_empty() {
            return Ok(None);
        }
        let pick = |a: f32, b: f32, border: i64| -> Result<usize> {
            [a as i64, b as i64]
                .into_iter()
                .filter(|&v| v > border)
                .min()
                .map(|v| (v - border) as usize)
                .ok_or_else(|| anyhow::anyhow!("Qyd invalid strip anchor"))
        };
        let width = (x(142) - x(0)) as i64 + 50;
        ensure!(width >= 2, "Qyd invalid strip width");
        let strip = [
            pick(x(18), x(0), 40)?,
            pick(y(18), y(36), 20)?,
            width as usize,
            (width >> 1) as usize,
        ];
        ensure!(
            strip[0] + strip[2] <= N && strip[1] + strip[3] <= N,
            "Qyd out-of-bounds strip"
        );
        windows.push(("strip", strip));
        Ok(Some(Self {
            rect,
            points: aligned,
            windows,
            fit,
        }))
    }
    pub(super) fn matrix(&self) -> [f32; 6] {
        self.matrix64().map(|v| v as f32)
    }
    pub(super) fn matrix64(&self) -> [f64; 6] {
        [
            self.fit.a,
            -self.fit.b * self.fit.y_sign,
            self.fit.tx,
            self.fit.b,
            self.fit.a * self.fit.y_sign,
            self.fit.ty,
        ]
    }
    pub(super) fn canonical(&self, src: &[u8]) -> Result<Vec<u8>> {
        let [l, t, r, b] = self.rect;
        let rgb: Vec<_> = src.iter().map(|&v| v as f32).collect();
        Ok(self
            .fit
            .warp::<3>(&rgb, (r - l) as usize, (b - t) as usize, N, N)?
            .into_iter()
            .map(|v| (v + 0.5) as u8)
            .collect())
    }
    pub(super) fn canonical_gray(&self, src: &[u8]) -> Result<Vec<u8>> {
        let [l, t, r, b] = self.rect;
        let p: Vec<_> = src.iter().map(|&v| v as f32).collect();
        Ok(self
            .fit
            .warp::<1>(&p, (r - l) as usize, (b - t) as usize, N, N)?
            .into_iter()
            .map(|v| (v + 0.5) as u8)
            .collect())
    }
    /// Map a pixel center on the aligned semantic grid into the full image.
    pub(super) fn semantic_sampler(&self, side: usize) -> impl Fn(usize, usize) -> [f64; 2] {
        let inv = self.fit.inverse();
        let [l, t, _, _] = self.rect;
        let scale = N as f64 / side as f64;
        move |x, y| {
            let pos = |i: usize| (i as f64 + 0.5) * scale - 0.5;
            let [u, v] = inv.at(pos(x), pos(y));
            [u + l as f64, v + t as f64]
        }
    }
    pub(super) fn back<const C: usize>(&self, src: &[f32]) -> Result<Vec<f32>> {
        let [l, t, r, b] = self.rect;
        self.fit
            .inverse()
            .warp::<C>(src, N, N, (r - l) as usize, (b - t) as usize)
    }
}

pub(super) fn crop(src: &[u8], [x, y, w, h]: Window, dw: usize, dh: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(w * h * 3);
    for j in y..y + h {
        out.extend_from_slice(&src[(j * N + x) * 3..(j * N + x + w) * 3]);
    }
    resize_u8::<3>(&out, w, h, dw, dh)
}
pub(super) fn resize<const C: usize>(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    let xs: Vec<_> = (0..dw).map(|x| axis(x, sw, dw)).collect();
    let mut out = vec![0.; dw * dh * C];
    out.par_chunks_exact_mut(dw * C)
        .enumerate()
        .for_each(|(y, row)| {
            let (y0, y1, v) = axis(y, sh, dh);
            for (x, &(x0, x1, u)) in xs.iter().enumerate() {
                for c in 0..C {
                    let a =
                        src[(y0 * sw + x0) * C + c] * (1. - u) + src[(y0 * sw + x1) * C + c] * u;
                    let b =
                        src[(y1 * sw + x0) * C + c] * (1. - u) + src[(y1 * sw + x1) * C + c] * u;
                    row[x * C + c] = a * (1. - v) + b * v;
                }
            }
        });
    out
}
pub(super) fn paste<const C: usize>(dst: &mut [f32], src: &[f32], [x, y, w, h]: Window) {
    for j in 0..h {
        dst[((y + j) * N + x) * C..((y + j) * N + x + w) * C]
            .copy_from_slice(&src[j * w * C..(j + 1) * w * C]);
    }
}
pub(super) fn blur(src: &[f32], size: usize) -> Vec<f32> {
    let reflect = |mut i: isize| {
        while i < 0 || i >= N as isize {
            i = if i < 0 { -i } else { 2 * N as isize - i - 2 };
        }
        i as usize
    };
    let anchor = size as isize / 2;
    let inv = 1.0 / size as f32;
    let mut tmp = vec![0.; N * N];
    tmp.par_chunks_exact_mut(N)
        .zip(src.par_chunks_exact(N))
        .for_each(|(d, s)| {
            let mut sum = (0..size)
                .map(|i| s[reflect(i as isize - anchor)])
                .sum::<f32>();
            for x in 0..N {
                d[x] = sum * inv;
                sum += s[reflect(x as isize + size as isize - anchor)]
                    - s[reflect(x as isize - anchor)];
            }
        });
    let mut out = vec![0.; N * N];
    let mut tmp_t = vec![0.; N * N];
    tmp_t
        .par_chunks_exact_mut(N)
        .enumerate()
        .for_each(|(x, col)| {
            let mut sum = (0..size)
                .map(|i| tmp[reflect(i as isize - anchor) * N + x])
                .sum::<f32>();
            for y in 0..N {
                col[y] = sum * inv;
                sum += tmp[reflect(y as isize + size as isize - anchor) * N + x]
                    - tmp[reflect(y as isize - anchor) * N + x];
            }
        });
    out.par_chunks_exact_mut(N)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..N {
                row[x] = tmp_t[x * N + y];
            }
        });
    out
}
pub(super) fn dilate<const SIDE: usize>(src: &[u8], size: usize) -> Vec<u8> {
    let a = size as isize / 2;
    let mut tmp = vec![0u8; SIDE * SIDE];
    tmp.par_chunks_exact_mut(SIDE)
        .zip(src.par_chunks_exact(SIDE))
        .for_each(|(d, s)| {
            for x in 0..SIDE {
                let lo = (x as isize - a).max(0) as usize;
                let hi = (x as isize - a + size as isize).min(SIDE as isize) as usize;
                let mut m = 0u8;
                for &v in &s[lo..hi] {
                    if v > m {
                        m = v;
                    }
                }
                d[x] = m;
            }
        });
    let mut out = vec![0u8; SIDE * SIDE];
    out.par_chunks_exact_mut(SIDE)
        .enumerate()
        .for_each(|(y, row)| {
            let lo = (y as isize - a).max(0) as usize;
            let hi = (y as isize - a + size as isize).min(SIDE as isize) as usize;
            for py in lo..hi {
                let srow = &tmp[py * SIDE..(py + 1) * SIDE];
                for x in 0..SIDE {
                    if srow[x] > row[x] {
                        row[x] = srow[x];
                    }
                }
            }
        });
    out
}
