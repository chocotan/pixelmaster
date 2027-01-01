//! Eyelid model support and its exact output guard.
use super::MaskRequest;
use crate::retouch::dsp::{box_blur_gray_2d, smoothstep};
use crate::retouch::features::rois::SemanticPoint;
use anyhow::Result;
use pm_ai::body_parser::LocalToneSemantic as Sem;
use rayon::prelude::*;

pub(super) struct CreaseGuard {
    max_sclera: f32,
    max_iris: f32,
    eye_lo: f32,
}

impl CreaseGuard {
    pub(super) const INPUT: Self = Self {
        max_sclera: 0.18,
        max_iris: 0.12,
        eye_lo: 0.04,
    };
    const AFTER_BLUR: Self = Self {
        max_sclera: 0.12,
        max_iris: 0.08,
        eye_lo: 0.02,
    };

    #[inline]
    pub(super) fn support(&self, point: &SemanticPoint<'_>, slot: usize) -> Option<[f32; 3]> {
        let face_skin = point.mask(slot, Sem::FaceSkin as usize);
        let sclera = point.mask(slot, Sem::EyeWhite as usize);
        let iris = point.mask(slot, Sem::Iris as usize);
        let brow = point.mask(slot, Sem::Brows as usize);
        if sclera > self.max_sclera || iris > self.max_iris || brow > 0.45 || face_skin < 0.15 {
            return None;
        }
        Some([face_skin, sclera.max(iris), brow])
    }

    #[inline]
    fn keep(&self, point: &SemanticPoint<'_>, slot: usize, base: f32) -> Option<f32> {
        let [face_skin, eye, brow] = self.support(point, slot)?;
        let skin_pos = smoothstep(0.15, 0.50, face_skin);
        let eye_excl = smoothstep(self.eye_lo, self.max_sclera, eye);
        let brow_excl = smoothstep(0.18, 0.45, brow);
        Some(base * skin_pos * (1.0 - eye_excl) * (1.0 - brow_excl))
    }
}

/// The 256-pixel template uses a soft arc centered at (128, 135), with
/// radii (56, 25) and angles 202..338 degrees. Rotate it to the eye axis.
pub(super) fn sample_eyelid_crease(request: MaskRequest<'_>) -> Result<Vec<f32>> {
    let MaskRequest {
        context,
        roi,
        edge,
        checkpoint,
        ..
    } = request;
    let grid = request.grid();
    let [cos_a, sin_a] = context.eye_axis_in_output(roi.slot);
    let scale = edge as f32 / 256.0;
    let (cx, cy, ax, ay) = (
        edge as f32 * 0.5,
        edge as f32 * (135.0 / 256.0),
        56.0 * scale,
        25.0 * scale,
    );
    let arc_pts: [[f32; 2]; 49] = std::array::from_fn(|k| {
        let rad = (202.0 + (338.0 - 202.0) * (k as f32 / 48.0)).to_radians();
        [ax * rad.cos(), ay * rad.sin()]
    });
    let (inv_rx, inv_ry) = (1.0 / (10.5 * scale).max(1.0), 1.0 / (6.5 * scale).max(1.0));
    let blur_r = (4.5 * scale).round().clamp(1.0, 8.0) as usize;
    let mut raw_arc = vec![0.0f32; edge * edge];
    raw_arc
        .par_chunks_exact_mut(edge)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
            checkpoint()?;
            let (dy0, py) = ((y as f32 + 0.5) - cy, grid.y(y));
            for (x, dst) in row.iter_mut().enumerate() {
                let dx0 = (x as f32 + 0.5) - cx;
                let (lx, ly) = (dx0 * cos_a + dy0 * sin_a, -dx0 * sin_a + dy0 * cos_a);
                if lx.abs() > ax + 24.0 * scale || ly > 16.0 * scale || ly < -(ay + 24.0 * scale) {
                    continue;
                }
                let best_e2 = arc_pts.iter().fold(f32::INFINITY, |acc, pt| {
                    let (ex, ey) = ((lx - pt[0]) * inv_rx, (ly - pt[1]) * inv_ry);
                    acc.min(ex * ex + ey * ey)
                });
                if best_e2 >= 4.0 {
                    continue;
                }
                let point = context.semantic_point(grid.x(x), py);
                let Some(skin_keep) = CreaseGuard::INPUT.keep(&point, roi.slot, 1.0) else {
                    continue;
                };
                if skin_keep <= 1e-4 {
                    continue;
                }
                let band = if best_e2 <= 1.0 {
                    1.0
                } else {
                    let d = best_e2.sqrt() - 1.0;
                    (-0.5 * d * d * 2.2).exp()
                };
                *dst = (band * skin_keep).clamp(0.0, 1.0);
            }
            Ok(())
        })?;
    let mut mask = box_blur_gray_2d(&raw_arc, edge, blur_r);
    // Re-apply positive face-skin and hard sclera/iris/brow exclusion after blur.
    mask.par_chunks_exact_mut(edge)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
            checkpoint()?;
            let py = grid.y(y);
            for (x, v) in row.iter_mut().enumerate() {
                let c = if v.is_finite() {
                    v.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if c < (1.0 / 255.0) {
                    *v = 0.0;
                    continue;
                }
                let point = context.semantic_point(grid.x(x), py);
                *v = CreaseGuard::AFTER_BLUR
                    .keep(&point, roi.slot, c)
                    .map_or(0.0, |g| {
                        let g = g.clamp(0.0, 1.0);
                        if g < (1.0 / 255.0) {
                            0.0
                        } else {
                            g
                        }
                    });
            }
            Ok(())
        })?;
    Ok(mask)
}
