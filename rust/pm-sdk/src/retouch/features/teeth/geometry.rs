//! Native LM142 → 2048 work frame → dynamic, roll-aligned mouth strip.
use super::super::{
    affine::{self, apply, bounds, inverse, warp_rgb, with_halo, Affine},
    resize::axis,
};
use anyhow::{ensure, Result};
use pm_ai::face_flow::fit_similarity_2d_slice;
use rayon::prelude::*;

const TARGET: [[f32; 2]; 4] = [[128., 352.], [512., 224.], [896., 352.], [512., 480.]];

fn full_rank(anchors: [[f32; 2]; 4]) -> bool {
    let mean = |i: usize| anchors.iter().map(|p| f64::from(p[i])).sum::<f64>() / 4.;
    let (cx, cy) = (mean(0), mean(1));
    let (mut xx, mut xy, mut yy) = (0., 0., 0.);
    for [x, y] in anchors {
        let (u, v) = (f64::from(x) - cx, f64::from(y) - cy);
        xx += u * u;
        xy += u * v;
        yy += v * v;
    }
    let largest = 0.5 * (xx + yy + (xx - yy).hypot(2. * xy));
    xx * yy - xy * xy > (largest * 4. * f64::from(f32::EPSILON)).powi(2)
}

pub(super) struct Geometry {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) rect: [u32; 4],
    full: [u32; 2],
    work: [u32; 2],
    work_rect: [u32; 4],
    to_work: Affine,
    to_native: Affine,
    from_native: Affine,
}

impl Geometry {
    pub(super) fn new(
        points: &[[f32; 2]],
        full: (u32, u32),
        mapper: &crate::masks::OutputToSourceMapper,
    ) -> Option<Self> {
        let points = points.get(..142)?;
        let full = [full.0, full.1];
        let pixels = (full[0] as usize).checked_mul(full[1] as usize)?;
        if pixels == 0
            || pixels > isize::MAX as usize / 3
            || !points.iter().flatten().all(|v| v.is_finite())
        {
            return None;
        }
        let anchors = [73, 78, 83, 89].map(|i| points[i]);
        if !full_rank(anchors) {
            return None;
        }
        let scale = (2048. / f64::from(full[0].max(full[1]))).min(1.);
        let work = full.map(|n| (f64::from(n) * scale).round_ties_even() as u32);
        if work.contains(&0) {
            return None;
        }
        // Rounding the short edge makes the two native-to-work scales independent.
        let [sx, sy] = [0, 1].map(|i| (f64::from(work[i]) / f64::from(full[i])) as f32);
        // A single canvas flip reverses the winding of the ordered LM142
        // anchors. Restore it for the orientation-preserving fit, then fold
        // the reflection into both warps. Keep the signed opening test below.
        let [[x0, y0], [x1, y1], [x2, y2]] =
            [[0., 0.], [1., 0.], [0., 1.]].map(|uv| mapper.output_to_source_boundary(uv));
        let (ux, uy, vx, vy) = (x1 - x0, y1 - y0, x2 - x0, y2 - y0);
        let handedness = if ux * vy < uy * vx { -1. } else { 1. };
        let scaled = anchors.map(|[x, y]| [x * sx * handedness, y * sy]);
        let ([a, b, tx, c, d, ty], _) = fit_similarity_2d_slice(&scaled, &TARGET)?;
        let (a, c) = (a * handedness, c * handedness);
        let [ax, by, cx, dy] = [a * sx, b * sy, c * sx, d * sy];
        let cavity: [[f32; 2]; 12] = points[95..107].try_into().ok()?;
        let q = cavity.map(|[x, y]| [ax * x + (by * y + tx), cx * x + (dy * y + ty)]);
        let gap = (q[9][1] - q[3][1]).trunc() as i32; // LM104 − LM98
        if !q.iter().flatten().all(|v| v.is_finite()) || gap < 3 {
            return None;
        }
        let window = |i: usize, limit: i32| {
            let lo = q.iter().map(|p| p[i]).fold(f32::INFINITY, f32::min);
            let hi = q.iter().map(|p| p[i]).fold(f32::NEG_INFINITY, f32::max);
            let lo = (lo.trunc() - 50.).max(0.) as i32;
            let hi = (hi.trunc() + 50.).min(limit as f32) as i32;
            if hi <= lo {
                return None;
            }
            let size = (hi - lo + 63) / 64 * 64;
            let start = (lo - (size - hi + lo) / 2).clamp(0, limit - size);
            Some((start as f32, size as usize))
        };
        let (x, width) = window(0, 1024)?;
        let (y, height) = window(1, 768)?;
        let mut to_work = inverse([a, b, tx - x, c, d, ty - y].map(f64::from));
        // Reversing an axis before scaling pixel indices yields (N-1-i)*s.
        // Sampling the reflected work image requires (N*s-1)-i*s instead.
        // Only the input grid needs this offset, not the native projection.
        if ux + uy < 0. {
            to_work[2] += f64::from(sx - 1.);
        }
        if vx + vy < 0. {
            to_work[5] += f64::from(sy - 1.);
        }
        let to_native = inverse([ax, by, tx - x, cx, dy, ty - y].map(f64::from));
        // The inverse warp stores its strip-to-image matrix in f32 before inversion.
        let from_native = inverse(to_native.map(|v| f64::from(v as f32)));
        if !from_native.iter().all(|v| v.is_finite()) {
            return None;
        }
        // Include the one-pixel bilinear footprint in strip space.
        let footprint = [-1., -1., width as f64, height as f64];
        let rect = bounds(to_native, footprint, full)?;
        let work_rect = with_halo(bounds(to_work, footprint, work)?, work);
        Some(Self {
            width,
            height,
            rect,
            full,
            work,
            work_rect,
            to_work,
            to_native,
            from_native,
        })
    }

    pub(super) fn source(&self, x: usize, y: usize) -> (f64, f64) {
        apply(self.to_native, x as f64, y as f64)
    }

    pub(super) fn sample_delta(&self, delta: &[f32], x: f64, y: f64) -> [f32; 3] {
        affine::sample_delta(delta, self.width, self.height, self.from_native, x, y)
    }

    pub(super) fn strip(
        &self,
        mut fetch: impl FnMut([u32; 4]) -> Result<Vec<u8>>,
    ) -> Result<Vec<u8>> {
        let rect = self.work_rect;
        let src = if self.work == self.full {
            let src = fetch(rect)?;
            ensure!(src.len() == area(rect) * 3, "Invalid mouth RGB8 crop");
            src
        } else {
            resize_crop(self.full, self.work, rect, fetch)?
        };
        Ok(warp_rgb(&src, rect, self.to_work, self.width, self.height))
    }
}

fn area([l, t, r, b]: [u32; 4]) -> usize {
    (r - l) as usize * (b - t) as usize
}

// Resize only the requested work pixels, keeping the full-frame half-pixel phase.
fn resize_crop(
    full: [u32; 2],
    work: [u32; 2],
    rect: [u32; 4],
    mut fetch: impl FnMut([u32; 4]) -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    let coords = |i: usize| {
        (rect[i]..rect[i + 2])
            .map(|p| {
                let (a, b, t) = axis(p as usize, full[i] as usize, work[i] as usize);
                (a, b, (t * 2048.).round_ties_even() as u32)
            })
            .collect::<Vec<_>>()
    };
    let (xs, ys) = (coords(0), coords(1));
    let (l, t) = (xs[0].0, ys[0].0);
    let r = xs[xs.len() - 1].1 + 1;
    let b = ys[ys.len() - 1].1 + 1;
    let src = fetch([l as u32, t as u32, r as u32, b as u32])?;
    ensure!(
        src.len() == (r - l) * (b - t) * 3,
        "Invalid mouth RGB8 source"
    );
    let mut out = vec![0; area(rect) * 3];
    out.par_chunks_exact_mut(xs.len() * 3)
        .zip(&ys)
        .for_each(|(row, &(y0, y1, ty))| {
            for (pixel, &(x0, x1, tx)) in row.chunks_exact_mut(3).zip(&xs) {
                for (c, value) in pixel.iter_mut().enumerate() {
                    let sample = |y: usize| {
                        let base = (y - t) * (r - l);
                        let a = src[(base + x0 - l) * 3 + c] as u32;
                        let b = src[(base + x1 - l) * 3 + c] as u32;
                        (a * (2048 - tx) + b * tx) >> 4
                    };
                    *value = ((((sample(y0) * (2048 - ty)) >> 16) + ((sample(y1) * ty) >> 16) + 2)
                        >> 2) as u8;
                }
            }
        });
    Ok(out)
}
