//! Multi-face proximity protection for canonical UV-mesh face slimming.
//!
//! Two faces whose jaw boundaries nearly touch (hugging / shoulder-to-shoulder portraits) must not
//! drag each other's features: the current face's 33 jaw points are compared against the 38
//! boundary points of every other face and the canvas gain falls from `1.0` to `0.2`.

use super::spline::dist2;
use super::topology_526::{
    resolve_194_points, LM194_COUNT, LM194_NOSE_ROOT, LM194_TEMPLE_L, LM194_TEMPLE_R,
};
use crate::warp::FaceFrame;
use crate::Face;

pub(super) type Points194 = [[f32; 2]; LM194_COUNT];

/// 194-point layout: nose bridge point used to extrapolate the forehead-top boundary point.
const LM194_NOSE_BRIDGE: usize = 58;
const FOREHEAD_EXTRAPOLATION: f32 = 1.8;
const PROXIMITY_FLOOR: f32 = 0.2;
const PROXIMITY_SLOPE: f32 = 2.0;
const BOUNDARY_POINTS: usize = (LM194_TEMPLE_R - LM194_TEMPLE_L + 1) + 5;

/// 194-point landmarks of every face except `skip` (faces without usable landmarks are ignored).
pub(crate) fn neighbor_face_points(faces: &[Face], skip: usize) -> Vec<Points194> {
    faces
        .iter()
        .enumerate()
        .filter(|(idx, _)| *idx != skip)
        .filter_map(|(_, face)| {
            let frame = FaceFrame::from_face(face);
            resolve_194_points(face, frame.as_ref())
        })
        .collect()
}

fn lerp(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

/// Jaw `109..=141` plus the extrapolated forehead-top point and its 1/3, 2/3 blends towards
/// both temples.
fn boundary_points(q: &Points194) -> [[f32; 2]; BOUNDARY_POINTS] {
    let (nose, bridge) = (q[LM194_NOSE_ROOT], q[LM194_NOSE_BRIDGE]);
    let top = [
        nose[0] + FOREHEAD_EXTRAPOLATION * (nose[0] - bridge[0]),
        nose[1] + FOREHEAD_EXTRAPOLATION * (nose[1] - bridge[1]),
    ];
    let mut out = [[0.0f32; 2]; BOUNDARY_POINTS];
    out[..BOUNDARY_POINTS - 5].copy_from_slice(&q[LM194_TEMPLE_L..=LM194_TEMPLE_R]);
    let tail = BOUNDARY_POINTS - 5;
    out[tail] = top;
    out[tail + 1] = lerp(top, q[LM194_TEMPLE_L], 1.0 / 3.0);
    out[tail + 2] = lerp(top, q[LM194_TEMPLE_L], 2.0 / 3.0);
    out[tail + 3] = lerp(top, q[LM194_TEMPLE_R], 1.0 / 3.0);
    out[tail + 4] = lerp(top, q[LM194_TEMPLE_R], 2.0 / 3.0);
    out
}

/// `min(1, min_{a in jaw33, b in other38} (2 * |a - b| / d(p54, p141) + 0.2))`; `1.0` when alone.
pub(crate) fn multi_face_proximity_factor(curr: &Points194, others: &[Points194]) -> f32 {
    let d_ref = dist2(curr[LM194_NOSE_ROOT], curr[LM194_TEMPLE_R]);
    if others.is_empty() || !(d_ref > 1e-3) {
        return 1.0;
    }
    let jaw = &curr[LM194_TEMPLE_L..=LM194_TEMPLE_R];
    let mut min_dist = f32::INFINITY;
    for other in others {
        for b in boundary_points(other) {
            for &a in jaw {
                min_dist = min_dist.min(dist2(a, b));
            }
        }
    }
    (PROXIMITY_SLOPE * min_dist / d_ref + PROXIMITY_FLOOR).min(1.0)
}
