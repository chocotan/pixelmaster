//! Pixel-space transforms and zero-border sampling of packed RGB strips.
use rayon::prelude::*;

pub(super) type Affine = [f64; 6];

#[derive(Clone, Copy)]
pub(super) struct Affine2x3 {
    pub(super) m: [[f64; 3]; 2],
}

impl Affine2x3 {
    pub(super) fn coefficients(self) -> Affine {
        let [[a, b, tx], [c, d, ty]] = self.m;
        [a, b, tx, c, d, ty]
    }

    #[inline]
    pub(super) fn apply(&self, x: f64, y: f64) -> [f64; 2] {
        let (u, v) = apply(self.coefficients(), x, y);
        [u, v]
    }

    /// Apply rhs first, then self, in pixel-index coordinates.
    pub(super) fn compose(&self, rhs: &Self) -> Self {
        let a = &self.m;
        let b = &rhs.m;
        Self {
            m: [
                [
                    a[0][0] * b[0][0] + a[0][1] * b[1][0],
                    a[0][0] * b[0][1] + a[0][1] * b[1][1],
                    a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2],
                ],
                [
                    a[1][0] * b[0][0] + a[1][1] * b[1][0],
                    a[1][0] * b[0][1] + a[1][1] * b[1][1],
                    a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2],
                ],
            ],
        }
    }

    /// The lip and neck fits reject singular transforms before sampling.
    pub(super) fn try_inverse(&self) -> Option<Self> {
        let [[a, b, tx], [c, d, ty]] = self.m;
        let det = a * d - b * c;
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let inv = 1.0 / det;
        let ia = d * inv;
        let ib = -b * inv;
        let ic = -c * inv;
        let id = a * inv;
        Some(Self {
            m: [
                [ia, ib, -(ia * tx + ib * ty)],
                [ic, id, -(ic * tx + id * ty)],
            ],
        })
    }
}

/// A similarity transform with an optional reflection of the input y axis.
/// Each feature validates its own fitted scale before taking the inverse.
#[derive(Clone, Copy)]
pub(super) struct Similarity {
    pub(super) a: f64,
    pub(super) b: f64,
    pub(super) y_sign: f64,
    pub(super) tx: f64,
    pub(super) ty: f64,
}

impl Similarity {
    pub(super) fn from_centers(
        [a, b]: [f64; 2],
        y_sign: f64,
        [sx, sy]: [f64; 2],
        [dx, dy]: [f64; 2],
    ) -> Self {
        Self {
            a,
            b,
            y_sign,
            tx: dx - a * sx + b * y_sign * sy,
            ty: dy - b * sx - a * y_sign * sy,
        }
    }

    /// Covariance-gated landmark fits only. The eye-bag fit accumulates the
    /// variance in a different order and has an independent degeneracy rule.
    pub(super) fn fit_non_collinear<const N: usize>(
        src: &[[f32; 2]; N],
        dst: &[[f32; 2]; N],
        y_sign: f64,
    ) -> Option<Self> {
        let mean = |p: &[[f32; 2]; N], c: usize| {
            p.iter().map(|q| f64::from(q[c])).sum::<f64>() / N as f64
        };
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut xy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (f64::from(s[0]) - sx, y_sign * (f64::from(s[1]) - sy));
            let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        (xx * yy - xy * xy > 1e-8).then(|| {
            let coefficients = [dot / (xx + yy), cross / (xx + yy)];
            Self::from_centers(coefficients, y_sign, [sx, sy], [dx, dy])
        })
    }

    pub(super) fn scale_squared(self) -> f64 {
        self.a * self.a + self.b * self.b
    }

    #[inline]
    pub(super) fn project(self, x: f64, y: f64) -> [f64; 2] {
        let y = self.y_sign * y;
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }

    pub(super) fn inverse(self) -> Self {
        let det = self.scale_squared();
        let (a, b) = (self.a / det, -self.y_sign * self.b / det);
        Self {
            a,
            b,
            y_sign: self.y_sign,
            tx: -a * self.tx + b * self.y_sign * self.ty,
            ty: -b * self.tx - a * self.y_sign * self.ty,
        }
    }

    /// Forward fit, reverse lookup. Round each affine axis separately to ten
    /// fractional bits before taking the five-bit bilinear sample coordinates.
    pub(super) fn warp_u8<const C: usize>(
        self,
        src: &[u8],
        [sw, sh]: [usize; 2],
        [dw, dh]: [usize; 2],
        border: u8,
    ) -> Vec<u8> {
        let inv = self.inverse();
        let fixed = |v: f64| (v * 1024.0).round_ties_even() as i64;
        let mut out = vec![border; dw * dh * C];
        out.par_chunks_exact_mut(dw * C)
            .enumerate()
            .for_each(|(y, row)| {
                let ox = fixed(inv.tx - inv.b * inv.y_sign * y as f64) + 16;
                let oy = fixed(inv.ty + inv.a * inv.y_sign * y as f64) + 16;
                for x in 0..dw {
                    let fx = (ox + fixed(inv.a * x as f64)) >> 5;
                    let fy = (oy + fixed(inv.b * x as f64)) >> 5;
                    let (i, j) = (fx >> 5, fy >> 5);
                    let (u, v) = ((fx & 31) as u32, (fy & 31) as u32);
                    let dst = &mut row[x * C..(x + 1) * C];
                    let mut acc = [512u32; C];
                    for (px, py, w) in [
                        (i, j, (32 - u) * (32 - v)),
                        (i + 1, j, u * (32 - v)),
                        (i, j + 1, (32 - u) * v),
                        (i + 1, j + 1, u * v),
                    ] {
                        if px >= 0 && (px as usize) < sw && py >= 0 && (py as usize) < sh {
                            let s = (py as usize * sw + px as usize) * C;
                            for c in 0..C {
                                acc[c] += u32::from(src[s + c]) * w;
                            }
                        } else {
                            for c in 0..C {
                                acc[c] += u32::from(border) * w;
                            }
                        }
                    }
                    for c in 0..C {
                        dst[c] = (acc[c] >> 10).min(255) as u8;
                    }
                }
            });
        out
    }
}

pub(super) fn inverse([a, b, tx, c, d, ty]: Affine) -> Affine {
    let k = (a * d - b * c).recip();
    let (a, b, c, d) = (d * k, -b * k, -c * k, a * k);
    [a, b, -a * tx - b * ty, c, d, -c * tx - d * ty]
}

pub(super) fn apply([a, b, tx, c, d, ty]: Affine, x: f64, y: f64) -> (f64, f64) {
    (a * x + b * y + tx, c * x + d * y + ty)
}

// Round the column and row separately at 10 bits, then quantize to 1/32 or 1 pixel.
fn grid([a, b, tx, c, d, ty]: Affine, x: f64, y: f64, shift: u32) -> [i64; 2] {
    let coord = |col: f64, row: f64| {
        let dx = (col * 1024.).round_ties_even();
        let dy = (row * 1024.).round_ties_even();
        ((dx + dy + (1 << (shift - 1)) as f64) as i64) >> shift
    };
    [coord(a * x, b * y + tx), coord(c * x, d * y + ty)]
}

pub(super) fn bounds(m: Affine, [x0, y0, x1, y1]: [f64; 4], limit: [u32; 2]) -> Option<[u32; 4]> {
    let [mut l, mut t] = limit;
    let (mut r, mut b) = (0, 0);
    for x in [x0, x1] {
        for y in [y0, y1] {
            let (u, v) = apply(m, x, y);
            l = l.min(u.floor() as u32);
            t = t.min(v.floor() as u32);
            r = r.max((u.ceil() as u32).min(limit[0]));
            b = b.max((v.ceil() as u32).min(limit[1]));
        }
    }
    (l < r && t < b).then_some([l, t, r, b])
}

pub(super) fn with_halo([l, t, r, b]: [u32; 4], limit: [u32; 2]) -> [u32; 4] {
    [
        l.saturating_sub(1),
        t.saturating_sub(1),
        r.saturating_add(1).min(limit[0]),
        b.saturating_add(1).min(limit[1]),
    ]
}

pub(super) fn warp_rgb(
    src: &[u8],
    [l, t, r, b]: [u32; 4],
    to_source: Affine,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let (sw, sh) = ((r - l) as usize, (b - t) as usize);
    let (ox, oy) = (i64::from(l) << 5, i64::from(t) << 5);
    let mut out = vec![0; width * height * 3];
    out.par_chunks_exact_mut(width * 3)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                let [u, v] = grid(to_source, x as f64, y as f64, 5);
                let rgb = sample(src, sw, sh, u.saturating_sub(ox), v.saturating_sub(oy));
                pixel.copy_from_slice(&rgb.map(|v| v.round() as u8));
            }
        });
    out
}

pub(super) fn nearest_valid(
    to_source: Affine,
    sw: u32,
    sh: u32,
    width: usize,
    height: usize,
) -> Vec<bool> {
    let mut valid = vec![false; width * height];
    valid
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, value) in row.iter_mut().enumerate() {
                let [u, v] = grid(to_source, x as f64, y as f64, 10);
                *value = (0..i64::from(sw)).contains(&u) && (0..i64::from(sh)).contains(&v);
            }
        });
    valid
}

pub(super) fn sample_delta(
    delta: &[f32],
    width: usize,
    height: usize,
    to_strip: Affine,
    x: f64,
    y: f64,
) -> [f32; 3] {
    debug_assert_eq!(delta.len(), width * height * 3);
    if !x.is_finite() || !y.is_finite() {
        return [0.; 3];
    }
    let [u, v] = grid(to_strip, x, y, 5);
    sample(delta, width, height, u, v)
}

fn sample<T: Copy + Into<f32>>(src: &[T], w: usize, h: usize, x: i64, y: i64) -> [f32; 3] {
    if x <= -32 || y <= -32 || x >= w as i64 * 32 || y >= h as i64 * 32 {
        return [0.; 3];
    }
    let (i, j) = (x >> 5, y >> 5);
    let (u, v) = ((x & 31) as f32 / 32., (y & 31) as f32 / 32.);
    let mut rgb = [0.; 3];
    for (x, y, weight) in [
        (i, j, (1. - u) * (1. - v)),
        (i + 1, j, u * (1. - v)),
        (i, j + 1, (1. - u) * v),
        (i + 1, j + 1, u * v),
    ] {
        if (x as usize) < w && (y as usize) < h {
            let start = (y as usize * w + x as usize) * 3;
            for c in 0..3 {
                rgb[c] += src[start + c].into() * weight;
            }
        }
    }
    rgb
}
