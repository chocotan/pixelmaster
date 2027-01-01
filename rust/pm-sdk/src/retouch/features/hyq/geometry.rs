//! HYQ uses native landmark coordinates and independent, unmirrored eye windows.
use super::super::affine::{FixedGrid, NativeAlignment, NativeSimilarity};
use super::super::resize::{axis, resize_u8};
use anyhow::{ensure, Result};
use rayon::prelude::*;

pub(super) use super::super::affine::Points194 as Points;
type Window = [usize; 4]; // x, y, width, height
const N: usize = 384;

pub(super) struct Geometry {
    pub(super) rect: [u32; 4],
    fit: NativeSimilarity,
    windows: Vec<(&'static str, Window)>,
}

pub(super) struct Eye {
    pub(super) rgb: Vec<u8>,
    pub(super) side: &'static str,
    size: (usize, usize),
    local: NativeSimilarity,
    dest: Window,
}

// Eye windows preserve orientation. The resampler takes the inverse in
// f64, while the enclosing face bounds use the original f32 inverse.
fn inverse_for_sampling(fit: NativeSimilarity) -> [f64; 4] {
    let [a, b, tx, ty] = [fit.a, fit.b, fit.tx, fit.ty].map(f64::from);
    let scale = (a * a + b * b).recip();
    let (a, b) = (a * scale, -b * scale);
    [a, b, -a * tx + b * ty, -b * tx - a * ty]
}

// Round the column and row independently on the full 1536 grid, even for a subwindow.
fn warp(
    fit: NativeSimilarity,
    src: &[u8],
    sw: usize,
    window: Window,
    (dw, dh): (usize, usize),
    border: u8,
) -> Result<Vec<u8>> {
    let [a, b, tx, ty] = inverse_for_sampling(fit);
    let grid = FixedGrid::checked([a, -b, tx, b, a, ty], window, "HYQ")?;
    Ok(grid.warp_u8::<3>(src, [sw, src.len() / (3 * sw)], [dw, dh], border))
}

impl Geometry {
    pub(super) fn new(points: &Points, target: &Points, full: (u32, u32)) -> Result<Option<Self>> {
        let Some(NativeAlignment { rect, fit, aligned }) =
            NativeAlignment::fit(points, target, full, 1536, 1.0, "HYQ")?
        else {
            return Ok(None);
        };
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
        let [a, b, tx, ty] = inverse_for_sampling(self.fit).map(|v| v as f32);
        let inv = NativeSimilarity { a, b, tx, ty, y_sign: 1.0 };
        let mut eyes = Vec::with_capacity(self.windows.len());
        for &(side, rect @ [x, y, w, h]) in &self.windows {
            let [left, top, right, bottom] = inv.bounds(rect, "HYQ")?;
            // Clip the origin first, then limit the original bounding box size.
            let (u, v) = (left.max(0) as usize, top.max(0) as usize);
            let dw = ((right - left) as usize).min(sw.saturating_sub(u));
            let dh = ((bottom - top) as usize).min(sh.saturating_sub(v));
            ensure!(dw > 0 && dh > 0, "HYQ {side} empty inverse window");
            let (x, y) = (x as f64, y as f64);
            let local = NativeSimilarity {
                tx: (tx as f64 + (a as f64 * x - b as f64 * y - u as f64)) as f32,
                ty: (ty as f64 + (b as f64 * x + a as f64 * y - v as f64)) as f32,
                ..inv
            };
            let n = w.max(h);
            let square = warp(self.fit, src, sw, rect, (n, n), 0)?;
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
            warp(self.local, &encoded, w, [0, 0, dw, dh], (dw, dh), 80)?,
        ))
    }
}
