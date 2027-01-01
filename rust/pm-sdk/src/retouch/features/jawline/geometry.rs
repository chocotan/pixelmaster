//! LM194 f32 similarity fits and zero-border native/canonical projection.
use super::super::affine::{self, FixedGrid, NativeAlignment, NativeSimilarity, WEIGHT_BITS};
use anyhow::{ensure, Result};
use rayon::prelude::*;

pub(super) use super::super::affine::Points194 as Points;
pub(super) const N: usize = 1536;

fn inverse_for_sampling(fit: NativeSimilarity) -> affine::Affine {
    affine::inverse(fit.matrix().map(f64::from))
}

pub(super) struct Geometry {
    pub(super) rect: [u32; 4],
    pub(super) yaw: f32,
    pub(super) profile: bool,
    pub(super) flip: bool,
    pub(super) k: f32,
    fit: NativeSimilarity,
}

impl Geometry {
    pub(super) fn new(
        points: &Points,
        target: &Points,
        full: (u32, u32),
        mirrored: bool,
    ) -> Result<Option<Self>> {
        let y_sign = if mirrored { -1.0 } else { 1.0 };
        let Some(NativeAlignment { rect, fit, aligned }) =
            NativeAlignment::fit(points, target, full, N, y_sign, "Jawline")?
        else {
            return Ok(None);
        };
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
        let grid = FixedGrid::checked(inverse_for_sampling(self.fit), [0, 0, N, N], "Jawline")?;
        let mut out = grid.warp_u8::<3>(src, [sw, sh], [N, N], 0);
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
        let inv = inverse_for_sampling(self.fit).map(|v| f64::from(v as f32));
        let grid = FixedGrid::checked(affine::inverse(inv), [0, 0, w, h], "Jawline")?;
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
                                    * (weight as f32 * (1. / (1_u32 << WEIGHT_BITS) as f32));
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
