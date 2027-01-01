//! Keep a mixed edit's existing inverse mapping when limiting FaceLift.
//! The zero-lift reference is built at the same resolution and with the
//! same person selection, before the body backmap is composed.
use super::{DenseWarpField, LiftLimits, LiquifyParams, PhotoAnalysis};
use crate::warp::dense::{
    cache::build_face_only_dense_cached,
    jacobian::{enforce_corner_guard_for_lift, enforce_jacobian_safety_in_bbox_with_pin},
    warp_analysis_identity,
};
use std::sync::Arc;

pub(super) struct LiftSolver<'a> {
    limits: &'a LiftLimits,
    base: Option<Arc<(DenseWarpField, [f32; 4])>>,
    grid: [usize; 2],
    source: [u32; 2],
}

impl<'a> LiftSolver<'a> {
    pub(super) fn prepare(
        analysis: &PhotoAnalysis,
        params: &LiquifyParams,
        active: Option<usize>,
        limits: &'a LiftLimits,
        max_edge: u32,
    ) -> Self {
        let rest = LiquifyParams {
            face_slim: 0.,
            face_slim_left: 0.,
            face_slim_right: 0.,
            ..*params
        };
        // With FaceLift removed there is no recursive reference build.
        // The existing face cache excludes body sliders and releases its
        // lock before computing a miss.
        let base = (rest.contour_active() || rest.organ_active())
            .then(|| {
                build_face_only_dense_cached(
                    analysis,
                    warp_analysis_identity(analysis),
                    &rest,
                    active,
                    max_edge,
                )
            })
            .filter(|entry| entry.0.width > 1 || entry.0.height > 1);
        Self {
            limits,
            base,
            grid: limits.grid_size(),
            source: [analysis.source_width, analysis.source_height],
        }
    }

    /// Inverse maps must first be evaluated at a common output position.
    /// The base lookup may already be on a moved lock of hair.
    fn project(&self, xy: &mut [f32], pins: &mut [u8], [x0, y0, x1, y1]: [usize; 4]) {
        let [w, h] = self.grid;
        let sx = w as f32 / self.source[0] as f32;
        let sy = h as f32 / self.source[1] as f32;
        let base = self.base.as_ref().map(|entry| entry.0.xy.as_slice());
        for y in y0..=y1 {
            for x in x0..=x1 {
                let i = y * w + x;
                let [u, v] = base.map_or([0., 0.], |b| [b[2 * i], b[2 * i + 1]]);
                let q = [x as f32 + u * sx, y as f32 + v * sy];
                let dx = xy[2 * i] - u;
                let dy = xy[2 * i + 1] - v;
                let keep = self.limits.limit(q, [dx * sx, dy * sy]);
                if keep == 0. {
                    pins[i] = 1;
                    xy[2 * i] = u;
                    xy[2 * i + 1] = v;
                } else if keep < 1. {
                    xy[2 * i] = u + dx * keep;
                    xy[2 * i + 1] = v + dy * keep;
                }
            }
        }
    }

    pub(super) fn relax(&self, xy: &mut [f32], bbox: [usize; 4], existing: Option<&[u8]>) {
        let [w, h] = self.grid;
        let step_x = self.source[0] as f32 / w as f32;
        let step_y = self.source[1] as f32 / h as f32;
        let mut pins = existing.map_or_else(|| vec![0; w * h], <[u8]>::to_vec);
        self.project(xy, &mut pins, bbox);
        enforce_jacobian_safety_in_bbox_with_pin(xy, w, h, step_x, step_y, bbox, Some(&pins));
        self.project(xy, &mut pins, bbox);
        let reference = self.base.as_ref().map(|entry| entry.0.xy.as_slice());
        enforce_corner_guard_for_lift(xy, w, h, step_x, step_y, Some(&pins), reference);
    }
}
