//! HYQ uses native landmark coordinates and independent, unmirrored eye windows.
use super::super::resize::{axis, resize_u8};
use anyhow::{ensure, Result};
use rayon::prelude::*;

pub(super) type Points = [[f32; 2]; 194];
type Window = [usize; 4]; // x, y, width, height
const N: usize = 384;

pub(super) struct Geometry {
    pub(super) rect: [u32; 4],
    fit: Fit,
    windows: Vec<(&'static str, Window)>,
}

pub(super) struct Eye {
    pub(super) rgb: Vec<u8>,
    pub(super) side: &'static str,
    size: (usize, usize),
    local: Fit,
    dest: Window,
}

#[derive(Clone, Copy)]
struct Fit {
    a: f32,
    b: f32,
    tx: f32,
    ty: f32,
}

impl Fit {
    // Orientation-preserving 2D Umeyama solution. Keep both fits in f32.
    fn new(src: &Points, dst: &Points) -> Result<Self> {
        let mean = |p: &Points, c: usize| p.iter().map(|q| q[c]).sum::<f32>() * (1. / 194.);
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut xy, mut dot, mut cross) = (0., 0., 0., 0., 0.);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (s[0] - sx, s[1] - sy);
            let (u, v) = (t[0] - dx, t[1] - dy);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        ensure!(xx * yy > xy * xy, "HYQ degenerate native landmarks");
        let (a, b) = (dot / (xx + yy), cross / (xx + yy));
        let tx = dx - (a * sx - b * sy);
        let ty = dy - (b * sx + a * sy);
        let det = a * a + b * b;
        ensure!(
            det > 0.
                && det.recip().is_finite()
                && det.is_finite()
                && tx.is_finite()
                && ty.is_finite(),
            "HYQ invalid similarity fit"
        );
        Ok(Self { a, b, tx, ty })
    }

    fn project(self, [x, y]: [f32; 2]) -> [f32; 2] {
        [
            self.a * x + (-self.b * y + self.tx),
            self.b * x + (self.a * y + self.ty),
        ]
    }

    // Bounding the native face uses a single-precision inverse, unlike the resampler.
    fn inverse(self) -> Self {
        let scale = (self.a * self.a + self.b * self.b).recip();
        let (a, b) = (self.a * scale, -self.b * scale);
        Self {
            a,
            b,
            tx: -a * self.tx + b * self.ty,
            ty: -b * self.tx - a * self.ty,
        }
    }

    fn inverse64(self) -> [f64; 4] {
        let [a, b, tx, ty] = [self.a, self.b, self.tx, self.ty].map(f64::from);
        let scale = (a * a + b * b).recip();
        let (a, b) = (a * scale, -b * scale);
        [a, b, -a * tx + b * ty, -b * tx - a * ty]
    }

    fn bounds(self, [x, y, w, h]: Window) -> Result<[i64; 4]> {
        let mut bounds = [i64::MAX, i64::MAX, i64::MIN, i64::MIN];
        for i in [x, x + w] {
            for j in [y, y + h] {
                let p = self.project([i as f32, j as f32]);
                for c in 0..2 {
                    ensure!(p[c].abs() < i32::MAX as f32, "HYQ invalid projected bounds");
                    let v = p[c].floor() as i64;
                    bounds[c] = bounds[c].min(v);
                    bounds[c + 2] = bounds[c + 2].max(v + 1);
                }
            }
        }
        Ok(bounds)
    }

    // Round the column and row independently on the full 1536 grid, even for a subwindow.
    fn warp(
        self,
        src: &[u8],
        sw: usize,
        [x, y, w, h]: Window,
        (dw, dh): (usize, usize),
        border: u8,
    ) -> Result<Vec<u8>> {
        let [a, b, tx, ty] = self.inverse64();
        let sh = src.len() / (3 * sw);
        let fixed = |v: f64| (v * 1024.).round_ties_even() as i64;
        for (p, q, t) in [(a, -b, tx), (b, a, ty)] {
            let dx = fixed(p * (x + w - 1) as f64).unsigned_abs();
            for j in [y, y + h - 1] {
                let row = fixed(q * j as f64 + t).saturating_add(16);
                ensure!(
                    dx.saturating_add(row.unsigned_abs()) < 1 << 31,
                    "HYQ affine coordinate overflow"
                );
            }
        }
        let cols: Vec<_> = (x..x + w)
            .map(|i| (fixed(a * i as f64), fixed(b * i as f64)))
            .collect();
        let mut out = vec![0; dw * dh * 3];
        out.par_chunks_exact_mut(dw * 3)
            .skip((dh - h) / 2)
            .take(h)
            .enumerate()
            .for_each(|(j, row)| {
                let py = (y + j) as f64;
                let ox = fixed(-b * py + tx) + 16;
                let oy = fixed(a * py + ty) + 16;
                for (pixel, &(dx, dy)) in row[(dw - w) / 2 * 3..].chunks_exact_mut(3).zip(&cols) {
                    let (fx, fy) = ((ox + dx) >> 5, (oy + dy) >> 5);
                    let (i, j) = (fx >> 5, fy >> 5);
                    let (u, v) = ((fx & 31) as u32, (fy & 31) as u32);
                    let mut acc = [512u32; 3];
                    for (px, py, weight) in [
                        (i, j, (32 - u) * (32 - v)),
                        (i + 1, j, u * (32 - v)),
                        (i, j + 1, (32 - u) * v),
                        (i + 1, j + 1, u * v),
                    ] {
                        let rgb = if (px as usize) < sw && (py as usize) < sh {
                            &src[(py as usize * sw + px as usize) * 3..][..3]
                        } else {
                            &[border; 3]
                        };
                        for c in 0..3 {
                            acc[c] += rgb[c] as u32 * weight;
                        }
                    }
                    for c in 0..3 {
                        pixel[c] = (acc[c] >> 10) as u8;
                    }
                }
            });
        Ok(out)
    }
}

impl Geometry {
    pub(super) fn new(points: &Points, target: &Points, full: (u32, u32)) -> Result<Option<Self>> {
        ensure!(full.0 > 0 && full.1 > 0, "HYQ empty native image");
        let bounds = Fit::new(points, target)?
            .inverse()
            .bounds([0, 0, 1536, 1536])?;
        let rect = std::array::from_fn(|i| {
            bounds[i].clamp(0, i64::from([full.0, full.1][i % 2] - 1)) as u32
        });
        let [l, t, r, b] = rect;
        if r - l < 10 || b - t < 10 {
            return Ok(None);
        }
        let local = points.map(|[x, y]| [x - l as f32, y - t as f32]);
        let fit = Fit::new(&local, target)?;
        let aligned = local.map(|p| fit.project(p));
        let dist = |i: usize| {
            let x = f64::from(points[54][0] - points[i][0]);
            let y = f64::from(points[54][1] - points[i][1]);
            (x * x + y * y).sqrt()
        };
        let ratio = (dist(109) / dist(141)) as f32;
        ensure!(ratio.is_finite() && ratio > 0., "HYQ degenerate yaw");
        let mut windows = Vec::with_capacity(2);
        for (side, i, j, k, visible) in [
            (
                "L",
                0,
                109,
                2,
                f64::from(ratio) >= 0.11 && points[109][0] <= points[54][0],
            ),
            (
                "R",
                9,
                141,
                11,
                ratio <= 9. && points[141][0] >= points[54][0],
            ),
        ] {
            if !visible {
                continue;
            }
            let mid = (aligned[i][0] as i64 + aligned[j][0] as i64) / 2;
            let x = mid.clamp(0, 1535) as usize;
            let nose = (aligned[54][0] as usize).min(1535);
            let top = (aligned[k][1] as usize).min(1535);
            let bottom = (aligned[58][1] as usize).min(1535);
            if x != nose && top < bottom {
                windows.push((side, [x.min(nose), top, x.abs_diff(nose), bottom - top]));
            }
        }
        Ok(Some(Self { rect, fit, windows }))
    }

    pub(super) fn eyes(&self, src: &[u8]) -> Result<Vec<Eye>> {
        let [l, t, r, b] = self.rect.map(|n| n as usize);
        let (sw, sh) = (r - l, b - t);
        ensure!(src.len() == sw * sh * 3, "HYQ expected native RGB8 crop");
        let [a, b, tx, ty] = self.fit.inverse64().map(|v| v as f32);
        let inv = Fit { a, b, tx, ty };
        let mut eyes = Vec::with_capacity(self.windows.len());
        for &(side, rect @ [x, y, w, h]) in &self.windows {
            let [left, top, right, bottom] = inv.bounds(rect)?;
            // Clip the origin first, then limit the original bounding box size.
            let (u, v) = (left.max(0) as usize, top.max(0) as usize);
            let dw = ((right - left) as usize).min(sw.saturating_sub(u));
            let dh = ((bottom - top) as usize).min(sh.saturating_sub(v));
            ensure!(dw > 0 && dh > 0, "HYQ {side} empty inverse window");
            let (x, y) = (x as f64, y as f64);
            let local = Fit {
                tx: (tx as f64 + (a as f64 * x - b as f64 * y - u as f64)) as f32,
                ty: (ty as f64 + (b as f64 * x + a as f64 * y - v as f64)) as f32,
                ..inv
            };
            let n = w.max(h);
            let square = self.fit.warp(src, sw, rect, (n, n), 0)?;
            eyes.push(Eye {
                side,
                rgb: resize_u8::<3>(&square, n, n, N, N),
                size: (w, h),
                local,
                dest: [u, v, dw, dh],
            });
        }
        Ok(eyes)
    }
}

pub(super) fn resize_gray(src: &[u8], w: usize, h: usize, dw: usize, dh: usize) -> Vec<u8> {
    resize_u8::<1>(src, w, h, dw, dh)
}

impl Eye {
    pub(super) fn encode(&self, delta: &[f32], degree: f32) -> Result<(Window, Vec<u8>)> {
        ensure!(
            delta.len() == N * N * 3 && (0.0..=1.0).contains(&degree),
            "HYQ invalid residual dimensions or strength"
        );
        let (w, h) = self.size;
        let n = w.max(h);
        let xs: Vec<_> = (0..w).map(|x| axis(x + (n - w) / 2, N, n)).collect();
        let mut encoded = vec![0; w * h * 3];
        let end = 3 * w / 16 * 16;
        encoded
            .par_chunks_exact_mut(w * 3)
            .enumerate()
            .try_for_each(|(y, row)| -> Result<()> {
                let (y0, y1, ty) = axis(y + (n - h) / 2, N, n);
                for (x, &(x0, x1, tx)) in xs.iter().enumerate() {
                    for c in 0..3 {
                        let sample = |j: usize| {
                            delta[(j * N + x0) * 3 + c] * (1. - tx)
                                + delta[(j * N + x1) * 3 + c] * tx
                        };
                        let d = sample(y0) * (1. - ty) + sample(y1) * ty;
                        let bias = d * degree + 80.;
                        ensure!(bias.is_finite(), "HYQ nonfinite residual");
                        let i = 3 * x + c;
                        // The scalar tail rounds half up, while each complete 16-lane block rounds to even.
                        let q = if i < end {
                            bias.round_ties_even() as u8
                        } else {
                            (f64::from(bias) + 0.5) as u8
                        };
                        row[i] = if q == 79 || q == 81 { 80 } else { q };
                    }
                }
                Ok(())
            })?;
        let [_, _, dw, dh] = self.dest;
        Ok((
            self.dest,
            self.local.warp(&encoded, w, [0, 0, dw, dh], (dw, dh), 80)?,
        ))
    }
}
