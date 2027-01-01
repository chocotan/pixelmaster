//! Qyd's 1024 LM194 alignment and unmirrored, rectangular eye/strip windows.
use super::super::affine::{fit_variance, FixedGrid, Similarity, WEIGHT_BITS};
use super::super::resize::{crop_rgb, resize_u8};
use anyhow::{ensure, Result};
use rayon::prelude::*;

pub(super) const N: usize = 1024;
pub(super) use super::super::affine::Points194 as Points;
pub(super) type Window = [usize; 4];

fn fit_landmarks(src: &Points, dst: &Points, y_sign: f64) -> Result<Similarity> {
    let fit = fit_variance(src, dst, y_sign, 1e-12)
        .ok_or_else(|| anyhow::anyhow!("Qyd degenerate LM194"))?;
    ensure!(
        fit.scale_squared() > 1e-20 && [fit.a, fit.b, fit.tx, fit.ty].iter().all(|v| v.is_finite()),
        "Qyd invalid similarity fit"
    );
    Ok(fit)
}

pub(super) struct Geometry {
    pub(super) rect: [u32; 4],
    pub(super) points: Points,
    pub(super) windows: Vec<(&'static str, Window)>,
    fit: Similarity,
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
        let inv = fit_landmarks(points, target, y_sign)?.inverse();
        let corners = [
            inv.project(0., 0.),
            inv.project(0., N as f64),
            inv.project(N as f64, 0.),
            inv.project(N as f64, N as f64),
        ];
        ensure!(
            corners
                .iter()
                .flatten()
                .all(|v| v.is_finite() && v.abs() < i32::MAX as f64),
            "Qyd invalid face bounds"
        );
        let rect = super::super::affine::clip_template_corners(corners, full, [false; 2]);
        let [l, t, r, b] = rect;
        if r - l < 10 || b - t < 10 {
            return Ok(None);
        }
        let local = points.map(|[x, y]| [x - l as f32, y - t as f32]);
        let fit = fit_landmarks(&local, target, y_sign)?;
        let aligned = local.map(|[x, y]| fit.project(f64::from(x), f64::from(y)).map(|v| v as f32));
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
        self.fit.as_affine().coefficients()
    }
    pub(super) fn canonical<const C: usize>(&self, src: &[u8]) -> Result<Vec<u8>> {
        let [l, t, r, b] = self.rect;
        let (sw, sh) = ((r - l) as usize, (b - t) as usize);
        ensure!(src.len() == sw * sh * C, "Qyd warp shape mismatch");
        // All four factors are multiples of 1/1024 and the byte-weighted
        // sum fits in 18 bits. Integer half-up rounding matches the f32 path.
        let grid = FixedGrid::checked_sums(self.fit, [N; 2], "Qyd")?;
        Ok(grid.warp_u8::<C>(src, [sw, sh], [N; 2], 0))
    }
    /// Map a pixel center on the aligned semantic grid into the full image.
    pub(super) fn semantic_sampler(&self, side: usize) -> impl Fn(usize, usize) -> [f64; 2] {
        let inv = self.fit.inverse();
        let [l, t, _, _] = self.rect;
        let scale = N as f64 / side as f64;
        move |x, y| {
            let pos = |i: usize| (i as f64 + 0.5) * scale - 0.5;
            let [u, v] = inv.project(pos(x), pos(y));
            [u + l as f64, v + t as f64]
        }
    }
    pub(super) fn back<const C: usize>(&self, src: &[f32]) -> Result<Vec<f32>> {
        let [l, t, r, b] = self.rect;
        ensure!(src.len() == N * N * C, "Qyd warp shape mismatch");
        let (w, h) = ((r - l) as usize, (b - t) as usize);
        let grid = FixedGrid::checked_sums(self.fit.inverse(), [w, h], "Qyd")?;
        let mut out = vec![0.; w * h * C];
        out.par_chunks_exact_mut(w * C)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, dst) in row.chunks_exact_mut(C).enumerate() {
                    for (i, j, weight) in grid.taps(x, y) {
                        if (i as usize) < N && (j as usize) < N {
                            let start = (j as usize * N + i as usize) * C;
                            let k = weight as f32 * (1. / (1_u32 << WEIGHT_BITS) as f32);
                            for c in 0..C {
                                dst[c] += src[start + c] * k;
                            }
                        }
                    }
                }
            });
        Ok(out)
    }
}

pub(super) fn crop(src: &[u8], [x, y, w, h]: Window, dw: usize, dh: usize) -> Vec<u8> {
    resize_u8::<3>(&crop_rgb(src, N, [x, y, w, h]), w, h, dw, dh)
}

pub(super) fn paste<const C: usize>(dst: &mut [f32], src: &[f32], [x, y, w, h]: Window) {
    for j in 0..h {
        dst[((y + j) * N + x) * C..((y + j) * N + x + w) * C]
            .copy_from_slice(&src[j * w * C..(j + 1) * w * C]);
    }
}
pub(super) fn blur(src: &[f32], size: usize) -> Vec<f32> {
    crate::retouch::dsp::blur::box_blur_reflected(src, N, N, size)
}

pub(super) fn dilate<const SIDE: usize>(src: &[u8], size: usize) -> Vec<u8> {
    use pm_render_contract::raster::{BoxWindow, Morphology};
    if size == 0 {
        return vec![0; SIDE * SIDE];
    }
    crate::retouch::dsp::morphology::extrema(
        src,
        [SIDE, SIDE],
        BoxWindow::anchored(size),
        Morphology::Dilate,
    )
}
