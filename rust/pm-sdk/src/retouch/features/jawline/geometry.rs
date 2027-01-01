//! LM194 f32 similarity fits and zero-border native/canonical projection.
use super::super::{affine, resize::axis};
use anyhow::{ensure, Result};
use rayon::prelude::*;

pub(super) type Points = [[f32; 2]; 194];
pub(super) const N: usize = 1536;

#[derive(Clone, Copy)]
struct Fit {
    a: f32,
    b: f32,
    y_sign: f32,
    tx: f32,
    ty: f32,
}

impl Fit {
    fn new(src: &Points, dst: &Points, mirrored: bool) -> Result<Self> {
        // Fit a rotation and scale after restoring landmark handedness.
        // The same reflection must be present in both image warps.
        let y_sign = if mirrored { -1. } else { 1. };
        let mean = |p: &Points, c: usize| p.iter().map(|q| q[c]).sum::<f32>() * (1. / 194.);
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut xy, mut dot, mut cross) = (0., 0., 0., 0., 0.);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (s[0] - sx, y_sign * (s[1] - sy));
            let (u, v) = (t[0] - dx, t[1] - dy);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        ensure!(xx * yy > xy * xy, "Jawline degenerate native landmarks");
        let (a, b) = (dot / (xx + yy), cross / (xx + yy));
        let tx = dx - (a * sx - b * y_sign * sy);
        let ty = dy - (b * sx + a * y_sign * sy);
        let det = a * a + b * b;
        ensure!(
            det > 0.
                && det.recip().is_finite()
                && det.is_finite()
                && tx.is_finite()
                && ty.is_finite(),
            "Jawline invalid similarity fit"
        );
        Ok(Self {
            a,
            b,
            y_sign,
            tx,
            ty,
        })
    }

    fn project(self, [x, y]: [f32; 2]) -> [f32; 2] {
        let y = self.y_sign * y;
        [
            self.a * x + (-self.b * y + self.tx),
            self.b * x + (self.a * y + self.ty),
        ]
    }

    fn inverse(self) -> Self {
        let scale = (self.a * self.a + self.b * self.b).recip();
        let (a, b) = (self.a * scale, -self.y_sign * self.b * scale);
        Self {
            a,
            b,
            y_sign: self.y_sign,
            tx: -a * self.tx + b * self.y_sign * self.ty,
            ty: -b * self.tx - a * self.y_sign * self.ty,
        }
    }

    fn matrix(self) -> [f32; 6] {
        let Self {
            a,
            b,
            y_sign,
            tx,
            ty,
        } = self;
        [a, -b * y_sign, tx, b, a * y_sign, ty]
    }

    fn inverse64(self) -> affine::Affine {
        affine::inverse(self.matrix().map(f64::from))
    }

    fn bounds(self) -> Result<[i64; 4]> {
        let mut bounds = [i64::MAX, i64::MAX, i64::MIN, i64::MIN];
        for x in [0., N as f32] {
            for y in [0., N as f32] {
                for (c, p) in self.project([x, y]).into_iter().enumerate() {
                    ensure!(
                        p.abs() < i32::MAX as f32,
                        "Jawline invalid projected bounds"
                    );
                    let v = p.floor() as i64;
                    bounds[c] = bounds[c].min(v);
                    bounds[c + 2] = bounds[c + 2].max(v + 1);
                }
            }
        }
        Ok(bounds)
    }
}

// OpenCV INTER_LINEAR rounds the column and row independently before its 1/32 grid.
struct Grid {
    cols: Vec<(i64, i64)>,
    rows: Vec<(i64, i64)>,
}

impl Grid {
    fn new([a, b, tx, c, d, ty]: affine::Affine, w: usize, h: usize) -> Result<Self> {
        let fixed = |v: f64| (v * 1024.).round_ties_even() as i64;
        for (p, q, t) in [(a, b, tx), (c, d, ty)] {
            let dx = fixed(p * (w - 1) as f64).unsigned_abs();
            for y in [0, h - 1] {
                let row = fixed(q * y as f64 + t).saturating_add(16);
                ensure!(
                    dx.saturating_add(row.unsigned_abs()) < 1 << 31,
                    "Jawline affine coordinate overflow"
                );
            }
        }
        Ok(Self {
            cols: (0..w)
                .map(|x| (fixed(a * x as f64), fixed(c * x as f64)))
                .collect(),
            rows: (0..h)
                .map(|y| (fixed(b * y as f64 + tx) + 16, fixed(d * y as f64 + ty) + 16))
                .collect(),
        })
    }

    fn taps(&self, x: usize, y: usize) -> [(i64, i64, u32); 4] {
        let (dx, dy) = self.cols[x];
        let (ox, oy) = self.rows[y];
        let (fx, fy) = ((ox + dx) >> 5, (oy + dy) >> 5);
        let (i, j) = (fx >> 5, fy >> 5);
        let (u, v) = ((fx & 31) as u32, (fy & 31) as u32);
        [
            (i, j, (32 - u) * (32 - v)),
            (i + 1, j, u * (32 - v)),
            (i, j + 1, (32 - u) * v),
            (i + 1, j + 1, u * v),
        ]
    }
}

pub(super) struct Geometry {
    pub(super) rect: [u32; 4],
    pub(super) yaw: f32,
    pub(super) profile: bool,
    pub(super) flip: bool,
    pub(super) k: f32,
    fit: Fit,
}

impl Geometry {
    pub(super) fn new(
        points: &Points,
        target: &Points,
        full: (u32, u32),
        mirrored: bool,
    ) -> Result<Option<Self>> {
        ensure!(full.0 > 0 && full.1 > 0, "Jawline empty native image");
        let bounds = Fit::new(points, target, mirrored)?.inverse().bounds()?;
        let rect = std::array::from_fn(|i| {
            bounds[i].clamp(0, i64::from([full.0, full.1][i % 2] - 1)) as u32
        });
        let [l, t, r, b] = rect;
        if r - l < 10 || b - t < 10 {
            return Ok(None);
        }
        let local = points.map(|[x, y]| [x - l as f32, y - t as f32]);
        let fit = Fit::new(&local, target, mirrored)?;
        let aligned = local.map(|p| fit.project(p));
        ensure!(
            aligned.iter().flatten().all(|v| v.is_finite()),
            "Jawline invalid canonical landmarks"
        );
        let dx = aligned[36][0] - aligned[18][0];
        let yaw = if dx == 0. {
            0.
        } else {
            (aligned[57][0] - 0.5 * (aligned[18][0] + aligned[36][0])) / dx
        };
        ensure!(yaw.is_finite(), "Jawline nonfinite yaw");
        let profile = f64::from(yaw.abs()) > 0.22;
        Ok(Some(Self {
            rect,
            yaw,
            profile,
            flip: profile && yaw > 0.,
            k: (0.5 * aligned[54][1]).trunc(),
            fit,
        }))
    }

    // Full output pixel coordinates to the canonical 1536 canvas, for independent evaluation.
    pub(super) fn matrix(&self) -> [f32; 6] {
        let [l, t, _, _] = self.rect.map(|v| v as f32);
        let [a, b, tx, c, d, ty] = self.local_matrix();
        [a, b, tx - a * l - b * t, c, d, ty - c * l - d * t]
    }

    pub(super) fn local_matrix(&self) -> [f32; 6] {
        self.fit.matrix()
    }

    pub(super) fn allowed(&self, x: usize, y: usize) -> bool {
        let [mut u, v] = self.fit.project([x as f32, y as f32]);
        if !(0.0..N as f32).contains(&u) || !(0.0..N as f32).contains(&v) {
            return false;
        }
        if self.profile {
            if self.flip {
                u = (N - 1) as f32 - u;
            }
            u >= 512.
        } else {
            v >= 512.
        }
    }

    pub(super) fn canonical(&self, src: &[u8]) -> Result<Vec<u8>> {
        let [l, t, r, b] = self.rect;
        let (sw, sh) = ((r - l) as usize, (b - t) as usize);
        ensure!(
            src.len() == sw * sh * 3,
            "Jawline expected native RGB8 crop"
        );
        let grid = Grid::new(self.fit.inverse64(), N, N)?;
        let mut out = vec![0; N * N * 3];
        out.par_chunks_exact_mut(N * 3)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                    let mut acc = [512u32; 3];
                    for (i, j, weight) in grid.taps(x, y) {
                        if (i as usize) < sw && (j as usize) < sh {
                            for c in 0..3 {
                                acc[c] +=
                                    src[(j as usize * sw + i as usize) * 3 + c] as u32 * weight;
                            }
                        }
                    }
                    for c in 0..3 {
                        rgb[c] = (acc[c] >> 10) as u8;
                    }
                }
            });
        if self.flip {
            flip_rgb(&mut out, N);
        }
        Ok(out)
    }

    pub(super) fn project(&self, residual: &[f32], degree: f32) -> Result<Vec<f32>> {
        ensure!(
            residual.len() == N * N * 3,
            "Jawline invalid canonical residual size"
        );
        let [l, t, r, b] = self.rect;
        let (w, h) = ((r - l) as usize, (b - t) as usize);
        // Match the reference's f32 stored inverse followed by double-precision warp inversion.
        let inv = self.fit.inverse64().map(|v| f64::from(v as f32));
        let grid = Grid::new(affine::inverse(inv), w, h)?;
        let mut out = vec![0.; w * h * 3];
        out.par_chunks_exact_mut(w * 3)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                    if !self.allowed(x, y) {
                        continue;
                    }
                    for (i, j, weight) in grid.taps(x, y) {
                        if (i as usize) < N && (j as usize) < N {
                            let i = if self.flip {
                                N - 1 - i as usize
                            } else {
                                i as usize
                            };
                            for c in 0..3 {
                                rgb[c] += (residual[(j as usize * N + i) * 3 + c] * degree)
                                    * (weight as f32 * (1. / 1024.));
                            }
                        }
                    }
                }
            });
        ensure!(
            out.iter().all(|v| v.is_finite()),
            "Jawline nonfinite native residual"
        );
        Ok(out)
    }
}

pub(super) fn flip_rgb<T>(rgb: &mut [T], w: usize) {
    for row in rgb.chunks_exact_mut(w * 3) {
        for x in 0..w / 2 {
            for c in 0..3 {
                row.swap(x * 3 + c, (w - 1 - x) * 3 + c);
            }
        }
    }
}

pub(super) fn crop<T: Copy>(src: &[T], stride: usize, [x, y, w, h]: [usize; 4]) -> Vec<T> {
    let mut out = Vec::with_capacity(w * h * 3);
    for j in y..y + h {
        out.extend_from_slice(&src[(j * stride + x) * 3..(j * stride + x + w) * 3]);
    }
    out
}

pub(super) fn resize_f32<const C: usize>(
    src: &[f32],
    w: usize,
    h: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    let xs: Vec<_> = (0..dw).map(|x| axis(x, w, dw)).collect();
    let mut out = vec![0.; dw * dh * C];
    out.par_chunks_exact_mut(dw * C)
        .enumerate()
        .for_each(|(y, row)| {
            let (y0, y1, ty) = axis(y, h, dh);
            for (rgb, &(x0, x1, tx)) in row.chunks_exact_mut(C).zip(&xs) {
                for c in 0..C {
                    let sample = |j: usize| {
                        src[(j * w + x0) * C + c] * (1. - tx) + src[(j * w + x1) * C + c] * tx
                    };
                    rgb[c] = sample(y0) * (1. - ty) + sample(y1) * ty;
                }
            }
        });
    out
}
