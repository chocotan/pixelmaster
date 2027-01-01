//! Full-span long-leg geometry eligibility, sole clearance, group aggregation, and strip mesh.
//!
//! Inputs are in CURRENT body-space continuous top-left boundary pixels (caller owns any
//! pixel-center `+0.5` offset and preceding forward transforms). Every eligible pose is
//! mapped into a canonical oriented `[cross, along]` frame where `along = 0` is the feet-side
//! border and `along = axis_len` is the head-side border.
//!
//! Safety and eligibility gates:
//! - Finite coordinates/scores and confident shoulder/hip/knee/ankle chains (`score > 0.3`).
//! - Close-up head-size guard (`head_extent / axis_len <= 0.45`).
//! - 4-way orientation classification (`VerticalDown`, `VerticalUp`, `HorizontalRight`,
//!   `HorizontalLeft`) requiring torso and both hip-to-ankle axes within `50°` of the dominant
//!   axis (plus `>= 0.70 * R` leg span for horizontal poses).
//! - Seated & bent-pose rejection via bilateral knee angle, inter-thigh angle, and
//!   foreshortened thigh-to-calf / thigh-to-torso checks.
//! - Segment-length completeness (`>= 0.30 * R`) and cropped-border pileup rejection.
//! - Multi-person primary/substantial eligibility, representative selection by largest
//!   projected torso area, and conservative independent-minima control aggregation.
//! - Shifted knee (`k_raw - 0.20 * L_calf`), footwear-preserving ankle collar (`a_high + 0.08 * L`),
//!   and measured sole clearance (from forwarded whole-person mask + tight bbox, with fallback).
//! - Common-gain clearance cap preserving exact thigh/calf ratio for boosted child sliders, plus
//!   per-segment strain / anti-collapse guards guaranteeing zero Jacobian folds.
//! - Face interval overlap guard (including full enclosure) and non-anchor torso overlap guard.
//! - 5-row, 10-vertex oriented triangle-strip mesh (`LongLegStripMesh`).

use super::body_shaping_geometry::{
    long_leg_budget, GeometryError, HorizontalControlLine, LegOrientation, LongLegBudget,
    LongLegGeometry, LongLegStripMesh,
};
use super::LiquifyParams;
use crate::{body_parser::LocalToneSemantic, pose::PoseInstance, Face};
use pm_render_contract::semantics::Bank;
use std::fmt;

const KP_CONFIDENCE: f32 = 0.3_f32;
const MAX_HEAD_SIZE_RATIO: f32 = 0.45_f32;
const MAX_AXIS_ANGLE_DEG: f32 = 50.0_f32;
const MIN_HORIZONTAL_LEG_SPAN_RATIO: f32 = 0.70_f32;
const MAX_INTER_THIGH_ANGLE_DEG: f32 = 60.0_f32;
const KNEE_BENT_TRIGGER_DEG: f32 = 140.0_f32;
const KNEE_DEEP_BEND_DEG: f32 = 90.0_f32;
const BILATERAL_KNEE_MIN_DEG: f32 = 142.0_f32;
const SEATED_THIGH_CALF_RATIO: f32 = 0.72_f32;
const SEATED_THIGH_TORSO_RATIO: f32 = 0.65_f32;
const MIN_SEGMENT_TORSO_RATIO: f32 = 0.30_f32;
const BORDER_ANKLE_MARGIN_RATIO: f32 = 0.028_f32;
const BORDER_BBOX_MARGIN_RATIO: f32 = 0.015_f32;
const CROPPED_THIGH_CALF_MAX_RATIO: f32 = 1.75_f32;
const CROPPED_ANKLE_MARGIN_RATIO: f32 = 0.04_f32;
const KNEE_CALF_SHIFT_FACTOR: f32 = 0.20_f32;
const ANKLE_COLLAR_FACTOR: f32 = 0.08_f32;
const HORIZONTAL_HIP_OFFSET_FACTOR: f32 = 0.22_f32;
const HORIZONTAL_HEAD_MARGIN_FRAC: f32 = 0.01_f32;
const FALLBACK_SOLE_CALF_RESERVE: f32 = 0.44_f32;
const SOLE_SAFETY_PAD_FRAC: f32 = 0.004_f32;
// Signed shortening may expand the empty floor or the empty band above the head.
const MAX_BACKGROUND_EXPANSION: f32 = 1.6_f32;
const MAX_POSITIVE_STRAIN: f32 = 0.65_f32;
const MIN_NEGATIVE_SPAN_RATIO: f32 = 0.35_f32;
const MAX_TORSO_OVERLAP_RATIO: f32 = 0.20_f32;
const MAX_TORSO_STRETCH_RATIO: f32 = 0.01_f32;
const DUPLICATE_BOX_OVERLAP: f32 = 0.70_f32;
const SUBSTANTIAL_GROUP_AREA_RATIO: f32 = 0.40_f32;
const ACTIVE_AGGREGATE_AREA_RATIO: f32 = 0.25_f32;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RawLegParams {
    pub parent: f32,
    pub thigh_offset: f32,
    pub calf_offset: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegTopology {
    RecoveredExtension,
    SignedFixedBottom,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegNotApplicable {
    InvalidActiveFace,
    NoReliablePose,
    PostureNotApplicable,
    MarginUnavailable,
    FaceProtection { face_index: usize },
    TorsoOverlap { pose_index: usize },
    InvalidTopology(GeometryError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegDisposition {
    Identity,
    Applicable(LegTopology),
    NotApplicable(LegNotApplicable),
}

/// Trust-boundary failures retain the unmodified user values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LegPrepareError {
    pub raw_params: RawLegParams,
    pub reason: &'static str,
}

impl fmt::Display for LegPrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.reason)
    }
}
impl std::error::Error for LegPrepareError {}

#[derive(Debug, Clone)]
pub struct PreparedLegWarp {
    pub raw_params: RawLegParams,
    /// Rendered `[t, c]`, including parent coupling and the 0.88 thigh factor.
    pub strengths: [f32; 2],
    pub disposition: LegDisposition,
    /// Representative pose index in the supplied, already-forwarded pose list.
    pub chosen_pose_index: Option<usize>,
    pub orientation: Option<LegOrientation>,
    pub geometry: Option<LongLegGeometry>,
    pub budget: Option<LongLegBudget>,
    pub lowest_side_is_left: Option<bool>,
    pub bounded: bool,
    canvas: [f32; 2],
    mesh: Option<LongLegStripMesh>,
}

impl PreparedLegWarp {
    pub fn reason(&self) -> &'static str {
        match self.disposition {
            LegDisposition::Identity => "zero effective long-leg displacement",
            LegDisposition::Applicable(_) => {
                if self.bounded {
                    "全图 full-width strips; bounded/capped to preserve sole clearance and stability"
                } else {
                    "全图 full-width strips; selected face chooses anchor only"
                }
            }
            LegDisposition::NotApplicable(reason) => match reason {
                LegNotApplicable::InvalidActiveFace => {
                    "active face is outside the supplied face list"
                }
                LegNotApplicable::NoReliablePose => {
                    "no real reliable shoulder/hip/knee/ankle candidate"
                }
                LegNotApplicable::PostureNotApplicable => {
                    "pose ineligible for leg extension (seated, cropped, non-upright, or close-up)"
                }
                LegNotApplicable::MarginUnavailable => {
                    "long-leg bottom margin unavailable for positive extension"
                }
                LegNotApplicable::FaceProtection { .. } => {
                    "face bbox overlaps active leg stretch band"
                }
                LegNotApplicable::TorsoOverlap { .. } => {
                    "another person's torso overlaps the global leg stretch band"
                }
                LegNotApplicable::InvalidTopology(error) => error.0,
            },
        }
    }

    /// Active control lines `[hip, knee, ankle, near_edge]` in oriented axis coordinates.
    pub fn control_lines(&self) -> &[HorizontalControlLine] {
        match &self.mesh {
            Some(mesh) => mesh.active_lines(),
            None => &[],
        }
    }

    /// 10-vertex 5-row triangle strip `(source_vertices, target_vertices)` in top-left pixels.
    pub fn strip_vertices(&self) -> Option<([[f32; 2]; 10], [[f32; 2]; 10])> {
        self.mesh.as_ref().map(LongLegStripMesh::strip_vertices)
    }

    /// Target-to-source map in continuous top-left coordinates; `None` keeps original coordinates.
    pub fn inverse_top_left(&self, point: [f32; 2]) -> Option<[f32; 2]> {
        if !self.valid_point(point) {
            return None;
        }
        self.mesh.as_ref()?.inverse_top_left(point)
    }

    /// Source-to-target companion for forwarding geometry into the height stage.
    pub fn forward_top_left(&self, point: [f32; 2]) -> Option<[f32; 2]> {
        if !self.valid_point(point) {
            return None;
        }
        self.mesh.as_ref()?.forward_top_left(point)
    }

    fn valid_point(&self, [x, y]: [f32; 2]) -> bool {
        x.is_finite()
            && y.is_finite()
            && match self.orientation.unwrap_or(LegOrientation::VerticalDown) {
                LegOrientation::VerticalDown | LegOrientation::VerticalUp => {
                    x >= 0.0 && x <= self.canvas[0]
                }
                LegOrientation::HorizontalRight | LegOrientation::HorizontalLeft => {
                    y >= 0.0 && y <= self.canvas[1]
                }
            }
    }
}

fn distance(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn mid(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [(a[0] + b[0]) * 0.5_f32, (a[1] + b[1]) * 0.5_f32]
}

fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn angle_deg(u: [f32; 2], v: [f32; 2]) -> f32 {
    let nu = u[0].hypot(u[1]);
    let nv = v[0].hypot(v[1]);
    if !nu.is_finite() || !nv.is_finite() || nu <= 1e-6 || nv <= 1e-6 {
        return 180.0;
    }
    let cos = ((u[0] * v[0] + u[1] * v[1]) / (nu * nv)).clamp(-1.0, 1.0);
    cos.acos().to_degrees()
}

fn bbox_area(b: [f32; 4]) -> f32 {
    (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0)
}

fn bbox_intersection_area(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[2].min(b[2]);
    let y1 = a[3].min(b[3]);
    (x1 - x0).max(0.0) * (y1 - y0).max(0.0)
}

fn is_full_canvas_bbox(b: [f32; 4], canvas: [f32; 2]) -> bool {
    b[0] <= 0.5 && b[1] <= 0.5 && b[2] >= canvas[0] - 0.5 && b[3] >= canvas[1] - 0.5
}

fn detect_orientation(
    torso_vec: [f32; 2],
    left_leg_vec: [f32; 2],
    right_leg_vec: [f32; 2],
    torso_len: f32,
) -> Option<LegOrientation> {
    let candidates = [
        LegOrientation::VerticalDown,
        LegOrientation::VerticalUp,
        LegOrientation::HorizontalRight,
        LegOrientation::HorizontalLeft,
    ];
    for orientation in candidates {
        let axis = orientation.head_to_feet_unit();
        let max_angle = angle_deg(torso_vec, axis)
            .max(angle_deg(left_leg_vec, axis))
            .max(angle_deg(right_leg_vec, axis));
        if max_angle > MAX_AXIS_ANGLE_DEG {
            continue;
        }
        if orientation.is_horizontal() {
            let max_leg_span = left_leg_vec[0]
                .hypot(left_leg_vec[1])
                .max(right_leg_vec[0].hypot(right_leg_vec[1]));
            if max_leg_span < MIN_HORIZONTAL_LEG_SPAN_RATIO * torso_len {
                continue;
            }
        }
        return Some(orientation);
    }
    None
}

/// Measure one pose's farthest whole-person mask point beyond its ankles in source top-left
/// coordinates (continuous boundary convention `+0.5` applied), ready to be forwarded through
/// upstream warp stages before leg preparation.
pub fn measure_pose_sole_point(
    pose: &PoseInstance,
    bank: &[u8],
    proxy_dims: [u32; 2],
    source_dims: [u32; 2],
) -> Option<[f32; 2]> {
    let bank = Bank::new(bank, proxy_dims[0] as usize, proxy_dims[1] as usize)?;
    measure_sole(pose, bank, None, proxy_dims, source_dims)
}

pub(super) fn measure_sole(
    pose: &PoseInstance,
    bank: Bank<'_>,
    owner: Option<usize>,
    proxy_dims: [u32; 2],
    source_dims: [u32; 2],
) -> Option<[f32; 2]> {
    let (pw, ph) = (proxy_dims[0] as usize, proxy_dims[1] as usize);
    let (sw, sh) = (source_dims[0] as f32, source_dims[1] as f32);
    if pw == 0 || ph == 0 || sw <= 0.0 || sh <= 0.0 {
        return None;
    }
    if [5, 6, 11, 12, 13, 14, 15, 16]
        .iter()
        .any(|&i| !pose.keypoints[i][2].is_finite() || pose.keypoints[i][2] <= KP_CONFIDENCE)
    {
        return None;
    }
    let pt = |i: usize| [pose.keypoints[i][0] + 0.5, pose.keypoints[i][1] + 0.5];
    let (lsh, rsh) = (pt(5), pt(6));
    let (lh, rh) = (pt(11), pt(12));
    let (lk, rk) = (pt(13), pt(14));
    let (la, ra) = (pt(15), pt(16));
    let msh = mid(lsh, rsh);
    let mhp = mid(lh, rh);
    let torso_len = distance(msh, mhp);
    if !torso_len.is_finite() || torso_len <= 1e-3 {
        return None;
    }
    let orientation = detect_orientation(sub(mhp, msh), sub(la, lh), sub(ra, rh), torso_len)?;
    let calf_len = distance(lk, la).max(distance(rk, ra));
    let canvas = [sw, sh];
    let la_o = orientation.to_oriented(la, canvas);
    let ra_o = orientation.to_oriented(ra, canvas);
    let cross_pad = 0.6_f32 * calf_len;
    let c_lo = (la_o[0].min(ra_o[0]) - cross_pad).max(0.0);
    let c_hi = (la_o[0].max(ra_o[0]) + cross_pad).min(orientation.cross_len(canvas));
    let a_hi = la_o[1].max(ra_o[1]).min(orientation.axis_len(canvas));
    if a_hi <= 0.0 || c_hi <= c_lo {
        return None;
    }
    let whole_person = LocalToneSemantic::WholePerson as usize;
    let is_person = |px: usize, py: usize| -> bool {
        let pixel = py * pw + px;
        match owner {
            Some(slot) => bank.slot(pixel, slot)[whole_person] >= 128,
            None => (0..bank.slots()).any(|slot| bank.slot(pixel, slot)[whole_person] >= 128),
        }
    };
    let mut best_along = f32::INFINITY;
    let mut best_cross = 0.5 * (la_o[0] + ra_o[0]);
    match orientation {
        LegOrientation::VerticalDown => {
            let x0 = ((c_lo * pw as f32 / sw).floor() as isize).clamp(0, pw as isize - 1) as usize;
            let x1 = ((c_hi * pw as f32 / sw).ceil() as isize).clamp(x0 as isize + 1, pw as isize)
                as usize;
            let y0 = (((sh - a_hi) * ph as f32 / sh).floor() as isize).clamp(0, ph as isize - 1)
                as usize;
            for py in (y0..ph).rev() {
                if let Some(px) = (x0..x1).find(|&px| is_person(px, py)) {
                    let y_src = (py + 1) as f32 * sh / ph as f32;
                    best_along = sh - y_src;
                    best_cross = (px as f32 + 0.5) * sw / pw as f32;
                    break;
                }
            }
        }
        LegOrientation::VerticalUp => {
            let x0 = ((c_lo * pw as f32 / sw).floor() as isize).clamp(0, pw as isize - 1) as usize;
            let x1 = ((c_hi * pw as f32 / sw).ceil() as isize).clamp(x0 as isize + 1, pw as isize)
                as usize;
            let y1 = ((a_hi * ph as f32 / sh).ceil() as isize).clamp(1, ph as isize) as usize;
            for py in 0..y1 {
                if let Some(px) = (x0..x1).find(|&px| is_person(px, py)) {
                    best_along = py as f32 * sh / ph as f32;
                    best_cross = (px as f32 + 0.5) * sw / pw as f32;
                    break;
                }
            }
        }
        LegOrientation::HorizontalRight => {
            let y0 = ((c_lo * ph as f32 / sh).floor() as isize).clamp(0, ph as isize - 1) as usize;
            let y1 = ((c_hi * ph as f32 / sh).ceil() as isize).clamp(y0 as isize + 1, ph as isize)
                as usize;
            let x0 = (((sw - a_hi) * pw as f32 / sw).floor() as isize).clamp(0, pw as isize - 1)
                as usize;
            for px in (x0..pw).rev() {
                if let Some(py) = (y0..y1).find(|&py| is_person(px, py)) {
                    let x_src = (px + 1) as f32 * sw / pw as f32;
                    best_along = sw - x_src;
                    best_cross = (py as f32 + 0.5) * sh / ph as f32;
                    break;
                }
            }
        }
        LegOrientation::HorizontalLeft => {
            let y0 = ((c_lo * ph as f32 / sh).floor() as isize).clamp(0, ph as isize - 1) as usize;
            let y1 = ((c_hi * ph as f32 / sh).ceil() as isize).clamp(y0 as isize + 1, ph as isize)
                as usize;
            let x1 = ((a_hi * pw as f32 / sw).ceil() as isize).clamp(1, pw as isize) as usize;
            for px in 0..x1 {
                if let Some(py) = (y0..y1).find(|&py| is_person(px, py)) {
                    best_along = px as f32 * sw / pw as f32;
                    best_cross = (py as f32 + 0.5) * sh / ph as f32;
                    break;
                }
            }
        }
    }
    if !best_along.is_finite() {
        return None;
    }
    Some(orientation.from_oriented([best_cross, best_along], canvas))
}

#[derive(Debug, Clone)]
struct LegPoseCandidate {
    pose_index: usize,
    orientation: LegOrientation,
    hip_along: f32,
    knee_raw_along: f32,
    knee_along: f32,
    ankle_protected_along: f32,
    ankle_low_along: f32,
    torso_length: f32,
    torso_area_score: f32,
    bbox_area: f32,
    bbox: [f32; 4],
    selected_calf_length: f32,
    lowest_side_is_left: bool,
    sole_along: f32,
    head_cap_along: Option<f32>,
}

enum PoseEvaluation {
    Eligible(LegPoseCandidate),
    PostureRejected,
    Incomplete,
}

fn evaluate_pose_candidate(
    pose_index: usize,
    pose: &PoseInstance,
    faces: &[Face],
    canvas: [f32; 2],
    sole_point: Option<[f32; 2]>,
) -> PoseEvaluation {
    if !pose.score.is_finite()
        || !pose.reliability.is_finite()
        || !pose.keypoints.iter().flatten().all(|v| v.is_finite())
        || !pose.bbox.iter().all(|v| v.is_finite())
    {
        return PoseEvaluation::Incomplete;
    }
    if [5, 6, 11, 12, 13, 14, 15, 16]
        .iter()
        .any(|&i| pose.keypoints[i][2] <= KP_CONFIDENCE)
    {
        return PoseEvaluation::Incomplete;
    }
    let pt = |i: usize| [pose.keypoints[i][0], pose.keypoints[i][1]];
    let (lsh, rsh) = (pt(5), pt(6));
    let (lh, rh) = (pt(11), pt(12));
    let (lk, rk) = (pt(13), pt(14));
    let (la, ra) = (pt(15), pt(16));
    let msh = mid(lsh, rsh);
    let mhp = mid(lh, rh);
    let torso_length = distance(msh, mhp);
    if !torso_length.is_finite() || torso_length <= 0.0 {
        return PoseEvaluation::Incomplete;
    }

    let Some(orientation) =
        detect_orientation(sub(mhp, msh), sub(la, lh), sub(ra, rh), torso_length)
    else {
        return PoseEvaluation::PostureRejected;
    };
    let axis_len = orientation.axis_len(canvas);
    let cross_len = orientation.cross_len(canvas);

    // Close-up head-size guard (maxHeadSize = 0.45).
    if let Some(fi) = pose.face_index {
        if let Some(face) = faces.get(fi) {
            let head_extent = if orientation.is_horizontal() {
                (face.bbox[2] - face.bbox[0]).abs()
            } else {
                (face.bbox[3] - face.bbox[1]).abs()
            };
            if head_extent / axis_len > MAX_HEAD_SIZE_RATIO {
                return PoseEvaluation::PostureRejected;
            }
        }
    } else if pose.keypoints[0][2] > KP_CONFIDENCE {
        if distance(pt(0), msh) / axis_len > MAX_HEAD_SIZE_RATIO {
            return PoseEvaluation::PostureRejected;
        }
    }

    let to_o = |p: [f32; 2]| orientation.to_oriented(p, canvas);
    let (lh_o, rh_o) = (to_o(lh), to_o(rh));
    let (lk_o, rk_o) = (to_o(lk), to_o(rk));
    let (la_o, ra_o) = (to_o(la), to_o(ra));

    // Both hips must sit inside canvas cross bounds and upper axis bound; ankles not beyond far edge.
    if lh_o[0] < 0.0
        || lh_o[0] > cross_len
        || rh_o[0] < 0.0
        || rh_o[0] > cross_len
        || lh_o[1] <= 0.0
        || rh_o[1] <= 0.0
        || lh_o[1] > axis_len
        || rh_o[1] > axis_len
        || la_o[1].min(ra_o[1]) >= axis_len
    {
        return PoseEvaluation::PostureRejected;
    }

    // Both leg chains must strictly descend toward feet in oriented coordinates.
    if !(lh_o[1] > lk_o[1] && lk_o[1] > la_o[1] && rh_o[1] > rk_o[1] && rk_o[1] > ra_o[1]) {
        return PoseEvaluation::PostureRejected;
    }

    // Knee and inter-thigh angle gates (reject seated / crouched / deeply bent poses).
    let lk_angle = angle_deg(sub(lh, lk), sub(la, lk));
    let rk_angle = angle_deg(sub(rh, rk), sub(ra, rk));
    let inter_thigh = angle_deg(sub(lk, lh), sub(rk, rh));
    if (inter_thigh > MAX_INTER_THIGH_ANGLE_DEG
        || lk_angle < KNEE_BENT_TRIGGER_DEG
        || rk_angle < KNEE_BENT_TRIGGER_DEG)
        && lk_angle < KNEE_DEEP_BEND_DEG
        && rk_angle < KNEE_DEEP_BEND_DEG
    {
        return PoseEvaluation::PostureRejected;
    }
    if lk_angle < BILATERAL_KNEE_MIN_DEG && rk_angle < BILATERAL_KNEE_MIN_DEG {
        return PoseEvaluation::PostureRejected;
    }

    // Foreshortened-thigh seated gate: seated frontal poses collapse femur projection relative
    // to both shin length and torso height.
    let avg_thigh_len = 0.5 * (distance(lh, lk) + distance(rh, rk));
    let avg_calf_len = 0.5 * (distance(lk, la) + distance(rk, ra));
    let avg_thigh_along = 0.5 * ((lh_o[1] - lk_o[1]) + (rh_o[1] - rk_o[1]));
    if avg_calf_len > 1e-3
        && (avg_thigh_len / avg_calf_len) < SEATED_THIGH_CALF_RATIO
        && (avg_thigh_along / torso_length) < SEATED_THIGH_TORSO_RATIO
    {
        return PoseEvaluation::PostureRejected;
    }

    // Control positions along oriented foot-to-head axis.
    let left_lowest = ra_o[1] > la_o[1]; // equal ankles choose right
    let left_calf_len = distance(lk, la);
    let right_calf_len = distance(rk, ra);
    let selected_calf_length = if left_lowest {
        left_calf_len
    } else {
        right_calf_len
    };
    let max_calf_len = left_calf_len.max(right_calf_len);

    // Lower hip protects anchor torso when pelvis is tilted.
    let mut hip_along = lh_o[1].min(rh_o[1]);
    let knee_raw_along = lk_o[1].min(rk_o[1]);
    let ankle_low_along = la_o[1].min(ra_o[1]);
    let ankle_high_along = la_o[1].max(ra_o[1]);

    // Segment completeness guard on raw projected spans (catches cropped ankles piled at border).
    let raw_thigh_ratio = (hip_along - knee_raw_along) / torso_length;
    let raw_calf_ratio = (knee_raw_along - ankle_low_along) / torso_length;
    if raw_thigh_ratio < MIN_SEGMENT_TORSO_RATIO || raw_calf_ratio < MIN_SEGMENT_TORSO_RATIO {
        return PoseEvaluation::PostureRejected;
    }

    // Border pileup guard for cropped-shin half-body photos.
    let full_box = is_full_canvas_bbox(pose.bbox, canvas);
    let bbox_near_margin = match orientation {
        LegOrientation::VerticalDown => canvas[1] - pose.bbox[3],
        LegOrientation::VerticalUp => pose.bbox[1],
        LegOrientation::HorizontalRight => canvas[0] - pose.bbox[2],
        LegOrientation::HorizontalLeft => pose.bbox[0],
    };
    if ankle_low_along < BORDER_ANKLE_MARGIN_RATIO * axis_len
        && !full_box
        && bbox_near_margin < BORDER_BBOX_MARGIN_RATIO * axis_len
    {
        return PoseEvaluation::PostureRejected;
    }
    if avg_calf_len > 1e-3
        && (avg_thigh_len / avg_calf_len) > CROPPED_THIGH_CALF_MAX_RATIO
        && ankle_low_along < CROPPED_ANKLE_MARGIN_RATIO * axis_len
    {
        return PoseEvaluation::PostureRejected;
    }

    // Horizontal orientation hip offset and head-boundary guard.
    let mut head_cap_along = None;
    if orientation.is_horizontal() {
        let head_extent = (0..5)
            .filter(|&i| pose.keypoints[i][2] > KP_CONFIDENCE)
            .map(|i| to_o(pt(i))[1])
            .fold(f32::INFINITY, f32::min);
        if head_extent.is_finite() {
            let cap = head_extent - HORIZONTAL_HEAD_MARGIN_FRAC * axis_len;
            head_cap_along = Some(cap);
            hip_along = hip_along.min(cap);
        }
        let shifted_hip = hip_along - HORIZONTAL_HIP_OFFSET_FACTOR * torso_length;
        if shifted_hip > knee_raw_along {
            hip_along = shifted_hip;
        }
    }

    // Shifted knee placement (`-0.20 * L`) and footwear-preserving ankle collar (`+0.08 * L`).
    let knee_along = knee_raw_along - KNEE_CALF_SHIFT_FACTOR * max_calf_len;
    let ankle_protected_along = ankle_high_along + ANKLE_COLLAR_FACTOR * max_calf_len;

    // Measure actual sole clearance from forwarded mask sole point + tight bbox, else fallback.
    let mut sole_along = if let Some(sp) = sole_point.filter(|p| p[0].is_finite() && p[1].is_finite()) {
        to_o(sp)[1]
    } else {
        ankle_low_along - FALLBACK_SOLE_CALF_RESERVE * selected_calf_length
    };
    if !full_box
        && bbox_near_margin > 1.0
        && bbox_near_margin < axis_len
        && (ankle_low_along - bbox_near_margin) > 0.10 * max_calf_len
    {
        sole_along = sole_along.min(bbox_near_margin);
    }

    let hip_width = distance(lh, rh);
    let torso_area_score = torso_length * hip_width.max(1.0);

    PoseEvaluation::Eligible(LegPoseCandidate {
        pose_index,
        orientation,
        hip_along,
        knee_raw_along,
        knee_along,
        ankle_protected_along,
        ankle_low_along,
        torso_length,
        torso_area_score,
        bbox_area: bbox_area(pose.bbox),
        bbox: pose.bbox,
        selected_calf_length,
        lowest_side_is_left: left_lowest,
        sole_along,
        head_cap_along,
    })
}

/// Prepare long-leg warp geometry without external mask sole points (uses tight bbox + fallback).
pub fn prepare_long_legs(
    poses: &[PoseInstance],
    faces: &[Face],
    params: &LiquifyParams,
    active_face: Option<usize>,
    canvas: [f32; 2],
) -> Result<PreparedLegWarp, LegPrepareError> {
    prepare_long_legs_with_soles(poses, faces, params, active_face, canvas, &[])
}

/// Prepare long-leg warp geometry with optional per-pose forwarded sole points measured from
/// the whole-person segmentation mask.
pub fn prepare_long_legs_with_soles(
    poses: &[PoseInstance],
    faces: &[Face],
    params: &LiquifyParams,
    active_face: Option<usize>,
    canvas: [f32; 2],
    sole_points: &[Option<[f32; 2]>],
) -> Result<PreparedLegWarp, LegPrepareError> {
    let raw_params = RawLegParams {
        parent: params.long_legs,
        thigh_offset: params.long_legs_thigh,
        calf_offset: params.long_legs_calf,
    };
    let error = |reason| LegPrepareError { raw_params, reason };
    if !canvas.iter().all(|v| v.is_finite() && *v > 0.0) {
        return Err(error("canvas dimensions must be finite and positive"));
    }
    if ![
        raw_params.parent,
        raw_params.thigh_offset,
        raw_params.calf_offset,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(error("long-leg raw parameters must be finite"));
    }
    let p = raw_params.parent * 0.01_f32;
    let u = 1.0_f32 + raw_params.thigh_offset * 0.01_f32;
    let v = 1.0_f32 + raw_params.calf_offset * 0.01_f32;
    let t = (u * p) * 0.88_f32;
    let c = v * p;
    if ![p, u, v, t, c].iter().all(|v| v.is_finite()) {
        return Err(error("long-leg parameter coupling overflow"));
    }
    if faces.iter().any(|f| {
        !f.score.is_finite()
            || !f.bbox.iter().all(|v| v.is_finite())
            || f.bbox[0] > f.bbox[2]
            || f.bbox[1] > f.bbox[3]
    }) {
        return Err(error(
            "face guard requires finite scores and finite ordered bboxes",
        ));
    }

    let mut prepared = PreparedLegWarp {
        raw_params,
        strengths: [t, c],
        disposition: LegDisposition::Identity,
        chosen_pose_index: None,
        orientation: None,
        geometry: None,
        budget: None,
        lowest_side_is_left: None,
        bounded: false,
        canvas,
        mesh: None,
    };

    if active_face.is_some_and(|i| i >= faces.len()) {
        prepared.disposition = LegDisposition::NotApplicable(LegNotApplicable::InvalidActiveFace);
        return Ok(prepared);
    }

    // Evaluate all poses in scope (and all poses for global primary/group checks).
    let mut evals = Vec::with_capacity(poses.len());
    let mut eligible = Vec::new();
    let mut saw_posture_reject = false;
    for (index, pose) in poses.iter().enumerate() {
        let sole = sole_points.get(index).copied().flatten();
        let eval = evaluate_pose_candidate(index, pose, faces, canvas, sole);
        let in_scope = active_face.is_none_or(|face_idx| pose.face_index == Some(face_idx));
        match &eval {
            PoseEvaluation::Eligible(cand) if in_scope => eligible.push(cand.clone()),
            PoseEvaluation::PostureRejected if in_scope => saw_posture_reject = true,
            _ => {}
        }
        evals.push(eval);
    }

    if eligible.is_empty() {
        prepared.disposition = LegDisposition::NotApplicable(if saw_posture_reject {
            LegNotApplicable::PostureNotApplicable
        } else {
            LegNotApplicable::NoReliablePose
        });
        return Ok(prepared);
    }

    // Multi-person global eligibility & substantial-subject selection.
    let active_group: Vec<LegPoseCandidate> = if active_face.is_none() && poses.len() > 1 {
        let mut non_dup: Vec<(usize, f32)> = Vec::new();
        for (i, pose) in poses.iter().enumerate() {
            let ba = bbox_area(pose.bbox);
            let is_eligible = matches!(evals[i], PoseEvaluation::Eligible(_));
            let is_dup = !is_eligible
                && ba > 0.0
                && eligible.iter().any(|ec| {
                    ec.bbox_area > ba
                        && bbox_intersection_area(pose.bbox, ec.bbox) / ba >= DUPLICATE_BOX_OVERLAP
                });
            if !is_dup {
                non_dup.push((i, ba));
            }
        }
        let max_ba = non_dup.iter().map(|&(_, ba)| ba).fold(0.0_f32, f32::max);
        // Primary foreground subject (largest non-duplicate bbox) must be eligible.
        if max_ba > 0.0 {
            let primary_idx = non_dup
                .iter()
                .copied()
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(i, _)| i)
                .unwrap();
            if !matches!(evals[primary_idx], PoseEvaluation::Eligible(_)) {
                prepared.disposition =
                    LegDisposition::NotApplicable(LegNotApplicable::PostureNotApplicable);
                return Ok(prepared);
            }
            // Any other substantial non-duplicate pose with confident legs failing a posture gate
            // (e.g., seated group where one subject looks borderline upright) vetoes global mode.
            for &(i, ba) in &non_dup {
                if ba >= SUBSTANTIAL_GROUP_AREA_RATIO * max_ba
                    && matches!(evals[i], PoseEvaluation::PostureRejected)
                {
                    prepared.disposition =
                        LegDisposition::NotApplicable(LegNotApplicable::PostureNotApplicable);
                    return Ok(prepared);
                }
            }
        }
        let primary_cand = eligible
            .iter()
            .max_by(|a, b| {
                a.bbox_area
                    .total_cmp(&b.bbox_area)
                    .then_with(|| a.torso_area_score.total_cmp(&b.torso_area_score))
                    .then_with(|| b.pose_index.cmp(&a.pose_index))
            })
            .unwrap();
        let primary_orient = primary_cand.orientation;
        eligible
            .iter()
            .filter(|c| {
                c.orientation == primary_orient
                    && (c.torso_area_score >= ACTIVE_AGGREGATE_AREA_RATIO * primary_cand.torso_area_score
                        || c.bbox_area >= ACTIVE_AGGREGATE_AREA_RATIO * primary_cand.bbox_area)
            })
            .cloned()
            .collect()
    } else {
        eligible
    };

    // Representative skeleton: largest projected torso-size score (tie-break: lowest ankle, then pose order).
    let rep = active_group
        .iter()
        .max_by(|a, b| {
            a.torso_area_score
                .total_cmp(&b.torso_area_score)
                .then_with(|| b.ankle_low_along.total_cmp(&a.ankle_low_along))
                .then_with(|| b.pose_index.cmp(&a.pose_index))
        })
        .unwrap();

    let orientation = rep.orientation;
    let axis_len = orientation.axis_len(canvas);
    let r_ref = rep.torso_length;

    // Independent-minima aggregation across substantial eligible subjects:
    // - hip = min (lowest hip protects every standing person's torso)
    // - knee = min
    // - ankle = max (highest collar-protected ankle protects every standing person's shoes)
    // - sole = min (lowest sole protects every standing person from bottom clipping)
    let mut hip_along = active_group
        .iter()
        .map(|c| c.hip_along)
        .fold(f32::INFINITY, f32::min);
    let knee_raw_along = active_group
        .iter()
        .map(|c| c.knee_raw_along)
        .fold(f32::INFINITY, f32::min);
    let mut knee_along = active_group
        .iter()
        .map(|c| c.knee_along)
        .fold(f32::INFINITY, f32::min);
    let mut ankle_along = active_group
        .iter()
        .map(|c| c.ankle_protected_along)
        .fold(f32::NEG_INFINITY, f32::max);
    let ankle_low_along = active_group
        .iter()
        .map(|c| c.ankle_low_along)
        .fold(f32::INFINITY, f32::min);
    let sole_along = active_group
        .iter()
        .map(|c| c.sole_along)
        .fold(f32::INFINITY, f32::min);

    if let Some(cap) = active_group
        .iter()
        .filter_map(|c| c.head_cap_along)
        .reduce(f32::min)
    {
        hip_along = hip_along.min(cap);
        knee_along = knee_along.min(cap);
    }

    // Per-segment 0.30 * R suppression (suppressing calf protects lifted shoes in the calf zone).
    let mut thigh_active = (hip_along - knee_along) / r_ref >= MIN_SEGMENT_TORSO_RATIO;
    let calf_active = (knee_along - ankle_along) / r_ref >= MIN_SEGMENT_TORSO_RATIO;
    if !calf_active {
        let clamped_knee = knee_raw_along.max(ankle_along);
        thigh_active = (hip_along - clamped_knee) / r_ref >= MIN_SEGMENT_TORSO_RATIO;
        if thigh_active {
            knee_along = clamped_knee;
            // Place ankle row strictly below knee for valid 5-row strip (zero calf shift => rigid below knee).
            ankle_along = ankle_low_along
                .min(knee_along - 1.0_f32)
                .max(0.5_f32 * knee_along.min(1.0_f32));
        }
    }
    if !thigh_active && !calf_active {
        prepared.disposition =
            LegDisposition::NotApplicable(LegNotApplicable::PostureNotApplicable);
        return Ok(prepared);
    }
    if hip_along <= knee_along || knee_along <= ankle_along {
        prepared.disposition =
            LegDisposition::NotApplicable(LegNotApplicable::PostureNotApplicable);
        return Ok(prepared);
    }

    let geometry = LongLegGeometry {
        hip_y: hip_along,
        knee_y: knee_along,
        ankle_y: ankle_along,
        torso_length: r_ref,
        lowest_ankle: ankle_low_along,
        selected_calf_length: rep.selected_calf_length,
    };
    prepared.chosen_pose_index = Some(rep.pose_index);
    prepared.orientation = Some(orientation);
    prepared.geometry = Some(geometry);
    prepared.lowest_side_is_left = Some(rep.lowest_side_is_left);

    let t_eff = if thigh_active { t } else { 0.0_f32 };
    let c_eff = if calf_active { c } else { 0.0_f32 };
    if t_eff == 0.0 && c_eff == 0.0 {
        return Ok(prepared);
    }

    // Segment length proportions (suppressed segment never donates its budget to the other).
    let thigh_len = hip_along - knee_along;
    let calf_len_eff = if calf_active {
        knee_along - ankle_along
    } else {
        (knee_along - ankle_low_along).max(0.0)
    };
    let denominator = thigh_len + calf_len_eff;
    if !denominator.is_finite() || denominator <= 0.0 {
        prepared.disposition = LegDisposition::NotApplicable(LegNotApplicable::InvalidTopology(
            GeometryError("long-leg length denominator must be finite and positive"),
        ));
        return Ok(prepared);
    }

    // Actual sole clearance (with resolution-scaled safety pad); never bypassed by off-canvas ankles.
    let desired_total = 0.30_f32 * r_ref;
    let safety_pad = (SOLE_SAFETY_PAD_FRAC * axis_len).max(1.0_f32);
    let safe_room = if ankle_low_along > 0.0 {
        (sole_along - safety_pad).max(0.0)
    } else {
        0.0
    };

    // The band above all heads can compress during extension or expand during
    // shortening. Signed child boosts can exhaust the floor even if it would
    // have been sufficient for a normal positive adjustment.
    let (head_band_along, safe_top_room) = if ankle_low_along > 0.0
        && hip_along + 4.0 < axis_len
        && (safe_room < desired_total || t_eff < 0.0 || c_eff < 0.0)
    {
        let mut highest_crown_along = hip_along;
        for pose in poses {
            if !pose.score.is_finite() || pose.score <= KP_CONFIDENCE {
                continue;
            }
            for idx in [5usize, 6] {
                if pose.keypoints[idx][2] > KP_CONFIDENCE {
                    let a = orientation
                        .to_oriented([pose.keypoints[idx][0], pose.keypoints[idx][1]], canvas)[1];
                    if a.is_finite() {
                        highest_crown_along = highest_crown_along.max(a);
                    }
                }
            }
            let mut kp_head_hi = f32::NEG_INFINITY;
            for idx in 0..5 {
                if pose.keypoints[idx][2] > KP_CONFIDENCE {
                    let a = orientation
                        .to_oriented([pose.keypoints[idx][0], pose.keypoints[idx][1]], canvas)[1];
                    if a.is_finite() {
                        kp_head_hi = kp_head_hi.max(a);
                    }
                }
            }
            let pose_torso = if [5, 6, 11, 12]
                .iter()
                .all(|&i| pose.keypoints[i][2] > KP_CONFIDENCE)
            {
                let msh = mid(
                    [pose.keypoints[5][0], pose.keypoints[5][1]],
                    [pose.keypoints[6][0], pose.keypoints[6][1]],
                );
                let mhp = mid(
                    [pose.keypoints[11][0], pose.keypoints[11][1]],
                    [pose.keypoints[12][0], pose.keypoints[12][1]],
                );
                distance(msh, mhp)
            } else {
                r_ref
            };
            if kp_head_hi.is_finite() {
                highest_crown_along = highest_crown_along.max(kp_head_hi + 0.35 * pose_torso);
            }
            if !is_full_canvas_bbox(pose.bbox, canvas) && pose.bbox.iter().all(|v| v.is_finite()) {
                let bbox_far_along = match orientation {
                    LegOrientation::VerticalDown => canvas[1] - pose.bbox[1],
                    LegOrientation::VerticalUp => pose.bbox[3],
                    LegOrientation::HorizontalRight => canvas[0] - pose.bbox[0],
                    LegOrientation::HorizontalLeft => pose.bbox[2],
                };
                if bbox_far_along.is_finite() {
                    highest_crown_along = highest_crown_along.max(bbox_far_along);
                }
            }
        }
        for face in faces {
            let c0 = orientation.to_oriented([face.bbox[0], face.bbox[1]], canvas)[1];
            let c1 = orientation.to_oriented([face.bbox[2], face.bbox[3]], canvas)[1];
            let f_lo = c0.min(c1);
            let f_hi = c0.max(c1);
            let fh = (f_hi - f_lo).abs();
            highest_crown_along = highest_crown_along.max(f_hi + 0.50 * fh);
        }
        let head_reserve = (0.045 * r_ref).max(2.0).min(0.08 * axis_len);
        let head_band = (highest_crown_along + head_reserve).clamp(hip_along + 4.0, axis_len);
        let raw_top = (axis_len - head_band).max(0.0);
        if raw_top >= (0.015 * axis_len).max(1.0) && head_band > hip_along + 4.0 {
            let positive_room = if safe_room < desired_total { raw_top * 0.70 } else { 0.0 };
            (head_band, positive_room)
        } else {
            (axis_len, 0.0)
        }
    } else {
        (axis_len, 0.0)
    };

    let total_room = safe_room + safe_top_room;
    let positive_total = desired_total.min(total_room);
    let make_budget = |total: f32| LongLegBudget {
        total,
        thigh: total * thigh_len / denominator,
        calf: total * calf_len_eff / denominator,
    };
    let positive_budget = make_budget(positive_total);
    let signed_budget = make_budget(desired_total);

    let net_probe = if positive_budget.total > 0.0 {
        t_eff * positive_budget.thigh + c_eff * positive_budget.calf
    } else {
        t_eff * signed_budget.thigh + c_eff * signed_budget.calf
    };
    if !net_probe.is_finite() {
        return Err(error("long-leg net displacement overflow"));
    }

    let signed = net_probe < 0.0;
    let budget = if signed {
        signed_budget
    } else {
        positive_budget
    };
    prepared.budget = Some(budget);
    if !signed && budget.total <= 0.0 {
        prepared.disposition = LegDisposition::NotApplicable(LegNotApplicable::MarginUnavailable);
        return Ok(prepared);
    }

    let mut thigh_shift = t_eff * budget.thigh;
    let mut calf_shift = c_eff * budget.calf;
    if !thigh_shift.is_finite() || !calf_shift.is_finite() {
        return Err(error("long-leg target displacement overflow"));
    }

    let mut bounded = false;
    if !signed {
        let mut gain = 1.0_f32;
        let total_shift = thigh_shift + calf_shift;
        if total_shift > total_room && total_shift > 0.0 {
            gain = gain.min(total_room / total_shift);
        }
        // Smooth strain cap preserves positive Jacobian margin standalone and paired with body_slim.
        if thigh_shift > MAX_POSITIVE_STRAIN * thigh_len {
            gain = gain.min((MAX_POSITIVE_STRAIN * thigh_len) / thigh_shift);
        }
        let actual_calf_span = knee_along - ankle_along;
        if calf_active && calf_shift > MAX_POSITIVE_STRAIN * actual_calf_span {
            gain = gain.min((MAX_POSITIVE_STRAIN * actual_calf_span) / calf_shift);
        }
        if gain < 1.0 {
            thigh_shift *= gain;
            calf_shift *= gain;
            bounded = true;
        }
    }

    let has_sole_row = sole_along > 2.0 && sole_along < ankle_along - 2.0;
    let (down_shift, up_shift) = if signed {
        // A fixed bottom and a lifted ankle stretch the shoes when there is
        // no floor below them. Transfer only the excess lift to a rigid
        // downward translation from crown to hip. This keeps both requested
        // leg segment deltas intact, including the single-segment cases.
        let lift = -(thigh_shift + calf_shift);
        let floor_room = if has_sole_row {
            sole_along * MAX_BACKGROUND_EXPANSION
        } else {
            0.0
        };
        let crown_room = (axis_len - head_band_along) * MAX_BACKGROUND_EXPANSION;
        let lower_torso = (lift - floor_room).clamp(0.0, crown_room);
        (lower_torso - lift, -lower_torso)
    } else {
        let total_shift = (thigh_shift + calf_shift).max(0.0);
        let down = total_shift.min(safe_room);
        let up = (total_shift - down).clamp(0.0, safe_top_room);
        (down, up)
    };
    let use_headroom = up_shift.abs() > 1e-4 && head_band_along < axis_len - 1.0;

    let hip_target = hip_along + up_shift;
    let knee_target = knee_along + up_shift - thigh_shift;
    let ankle_target = ankle_along + up_shift - thigh_shift - calf_shift;
    if ![thigh_shift, calf_shift, hip_target, knee_target, ankle_target]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(error("long-leg target displacement overflow"));
    }

    // Anti-collapse guard for negative / mixed-sign shortening (guarantees zero folds).
    let actual_calf_span = knee_along - ankle_along;
    if (hip_target - knee_target) < MIN_NEGATIVE_SPAN_RATIO * thigh_len
        || (knee_target - ankle_target) < MIN_NEGATIVE_SPAN_RATIO * actual_calf_span
    {
        prepared.disposition = LegDisposition::NotApplicable(LegNotApplicable::InvalidTopology(
            GeometryError("long-leg segment compression exceeds fold-free limit"),
        ));
        return Ok(prepared);
    }

    // Build validated oriented triangle-strip mesh (5 rows + optional head_row / sole_row).
    let near_target = if signed {
        if ankle_low_along <= 0.0 || ankle_along <= 0.0 || ankle_target <= 0.0 {
            prepared.disposition =
                LegDisposition::NotApplicable(LegNotApplicable::InvalidTopology(GeometryError(
                    "long-leg ankle crosses fixed bottom boundary",
                )));
            return Ok(prepared);
        }
        0.0_f32
    } else {
        -down_shift
    };
    let far_edge = if axis_len > hip_target {
        axis_len
    } else {
        hip_target + 1.0_f32
    };
    let rows = [
        HorizontalControlLine {
            source_y: far_edge,
            target_y: far_edge,
        },
        HorizontalControlLine {
            source_y: hip_along,
            target_y: hip_target,
        },
        HorizontalControlLine {
            source_y: knee_along,
            target_y: knee_target,
        },
        HorizontalControlLine {
            source_y: ankle_along,
            target_y: ankle_target,
        },
        HorizontalControlLine {
            source_y: 0.0_f32,
            target_y: near_target,
        },
    ];
    if rows.iter().all(|r| r.source_y == r.target_y) {
        return Ok(prepared);
    }
    let head_row = if use_headroom {
        let head_target = head_band_along + up_shift;
        if head_band_along > hip_along + 1.0
            && head_band_along < far_edge - 1.0
            && head_target > hip_target + 1.0
            && head_target < far_edge - 1.0
        {
            Some(HorizontalControlLine {
                source_y: head_band_along,
                target_y: head_target,
            })
        } else {
            None
        }
    } else {
        None
    };
    // For negative shortening, insert a rigid sole control row between ankle and bottom edge so
    // footwear translates rigidly upward without vertical stretching; only pure floor below expands.
    let sole_row = if signed && has_sole_row {
        let ankle_lift = ankle_target - ankle_along;
        // Clamp floor stretch ratio safely when soles sit very close to the bottom frame border.
        let safe_sole_lift =
            ankle_lift.min((sole_along * MAX_BACKGROUND_EXPANSION).max(ankle_lift * 0.85));
        let sole_target = sole_along + safe_sole_lift;
        if sole_target > 0.0 && sole_target < ankle_target - 1.0 {
            Some(HorizontalControlLine {
                source_y: sole_along,
                target_y: sole_target,
            })
        } else {
            None
        }
    } else {
        None
    };
    let mesh = match LongLegStripMesh::new_with_head_and_sole(
        canvas,
        orientation,
        rows,
        head_row,
        sole_row,
        budget,
    ) {
        Ok(mesh) => mesh,
        Err(e) => {
            prepared.disposition =
                LegDisposition::NotApplicable(LegNotApplicable::InvalidTopology(e));
            return Ok(prepared);
        }
    };

    // Face interval overlap guard across ALL detected faces (rejects partial AND full enclosure).
    let band_low = ankle_target.min(hip_along);
    let band_high = ankle_target.max(hip_along);
    for (face_index, face) in faces.iter().enumerate() {
        let c0 = orientation.to_oriented([face.bbox[0], face.bbox[1]], canvas)[1];
        let c1 = orientation.to_oriented([face.bbox[2], face.bbox[3]], canvas)[1];
        let f_low = c0.min(c1);
        let f_high = c0.max(c1);
        if f_high.min(band_high) > f_low.max(band_low) {
            prepared.disposition =
                LegDisposition::NotApplicable(LegNotApplicable::FaceProtection { face_index });
            return Ok(prepared);
        }
    }

    // Torso contour overlap & stretch guard across ALL confident poses in the scene.
    let active_stretch_low = if calf_active { ankle_along } else { knee_along };
    for (pose_index, pose) in poses.iter().enumerate() {
        if [5, 6, 11, 12]
            .iter()
            .any(|&i| !pose.keypoints[i][2].is_finite() || pose.keypoints[i][2] <= KP_CONFIDENCE)
        {
            continue;
        }
        let msh = mid(
            [pose.keypoints[5][0], pose.keypoints[5][1]],
            [pose.keypoints[6][0], pose.keypoints[6][1]],
        );
        let mhp = mid(
            [pose.keypoints[11][0], pose.keypoints[11][1]],
            [pose.keypoints[12][0], pose.keypoints[12][1]],
        );
        let sh_a = orientation.to_oriented(msh, canvas)[1];
        let hp_a = orientation.to_oriented(mhp, canvas)[1];
        if !(0.0..=axis_len).contains(&sh_a) || !(0.0..=axis_len).contains(&hp_a) {
            continue;
        }
        let span = sh_a - hp_a;
        if span <= 0.05_f32 * axis_len {
            continue;
        }
        let overlap = (sh_a.min(hip_along) - hp_a.max(active_stretch_low)).max(0.0) / span;
        let mapped_span = mesh.forward_axis(sh_a) - mesh.forward_axis(hp_a);
        let stretch = (mapped_span / span - 1.0_f32).abs();
        if overlap > MAX_TORSO_OVERLAP_RATIO || stretch > MAX_TORSO_STRETCH_RATIO {
            prepared.disposition =
                LegDisposition::NotApplicable(LegNotApplicable::TorsoOverlap { pose_index });
            return Ok(prepared);
        }
    }

    let topology = if signed {
        LegTopology::SignedFixedBottom
    } else {
        LegTopology::RecoveredExtension
    };
    prepared.bounded = bounded;
    prepared.mesh = Some(mesh);
    prepared.disposition = LegDisposition::Applicable(topology);
    let _ = long_leg_budget;
    Ok(prepared)
}

#[cfg(test)]
mod tests {
    use super::*;

    const CANVAS: [f32; 2] = [800.0, 1000.0];

    fn pose() -> PoseInstance {
        let mut keypoints = [[0.0; 3]; 17];
        for (i, x, y) in [
            (5, 350.0, 200.0),
            (6, 450.0, 200.0),
            (11, 360.0, 400.0),
            (12, 440.0, 400.0),
            (13, 355.0, 600.0),
            (14, 445.0, 600.0),
            (15, 350.0, 800.0),
            (16, 450.0, 800.0),
        ] {
            keypoints[i] = [x, y, 1.0];
        }
        PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [300.0, 100.0, 500.0, 800.0],
            score: 1.0,
            reliability: 1.0,
            keypoints,
            face_index: None,
        }
    }

    fn params(parent: f32, thigh: f32, calf: f32) -> LiquifyParams {
        LiquifyParams {
            long_legs: parent,
            long_legs_thigh: thigh,
            long_legs_calf: calf,
            ..LiquifyParams::default()
        }
    }

    fn face(top: f32, bottom: f32) -> Face {
        Face {
            bbox: [100.0, top, 200.0, bottom],
            score: 1.0,
            kps: [[0.0; 2]; 5],
            landmarks: Vec::new(),
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
            skin_tone: [0.0; 3],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    fn prepare(p: &LiquifyParams) -> PreparedLegWarp {
        prepare_long_legs(&[pose()], &[], p, None, CANVAS).unwrap()
    }

    fn close(a: f32, b: f32) {
        assert!((a - b).abs() <= 0.01, "{a} != {b}");
    }

    #[test]
    fn neutral_children_keep_parent_100_active_and_minus_100_disables_one_segment() {
        let w = prepare(&params(100.0, 0.0, 0.0));
        assert_eq!(
            w.disposition,
            LegDisposition::Applicable(LegTopology::RecoveredExtension)
        );
        assert_eq!(w.strengths, [0.88_f32, 1.0]);
        let g = w.geometry.unwrap();
        let b = w.budget.unwrap();
        close(b.total, 60.0);
        let th = g.hip_y - g.knee_y;
        let cf = g.knee_y - g.ankle_y;
        close(b.thigh, 60.0 * th / (th + cf));
        close(b.calf, 60.0 * cf / (th + cf));
        close(
            w.forward_top_left([400.0, 800.0]).unwrap()[1],
            800.0 + 0.88 * b.thigh + b.calf,
        );
        assert_eq!(w.strip_vertices().unwrap().0.len(), 10);
        let thigh_off = prepare(&params(100.0, -100.0, 0.0));
        assert_eq!(thigh_off.strengths, [0.0, 1.0]);
        assert_eq!(
            thigh_off.forward_top_left([400.0, 600.0]),
            Some([400.0, 600.0])
        );
        assert_eq!(
            prepare(&params(100.0, -100.0, -100.0)).disposition,
            LegDisposition::Identity
        );
    }

    #[test]
    fn parent_zero_disables_all_children_without_mutating_any_parameter() {
        let mut p = params(0.0, 100.0, 100.0);
        p.slim_waist = 37.0;
        p.neck_len = 22.0;
        p.little_head = -19.0;
        let copy = p;
        let w = prepare(&p);
        assert_eq!(p, copy);
        assert_eq!(w.strengths, [0.0, 0.0]);
        assert_eq!(w.disposition, LegDisposition::Identity);
        assert_eq!(w.chosen_pose_index, Some(0));
        assert!(w.control_lines().is_empty());
        assert_eq!(w.forward_top_left([400.0, 800.0]), None);
        assert_eq!(w.inverse_top_left([400.0, 800.0]), None);
    }

    #[test]
    fn insufficient_bottom_margin_is_unavailable_but_zero_and_shortening_still_work() {
        let mut p = pose();
        p.keypoints[0] = [400.0, 10.0, 1.0];
        p.bbox[1] = 0.0;
        p.keypoints[15][1] = 950.0;
        p.keypoints[16][1] = 950.0;
        let original = p.clone();
        let requested = params(50.0, 50.0, 50.0);
        let w = prepare_long_legs(&[p.clone()], &[], &requested, None, CANVAS).unwrap();
        assert_eq!(
            w.disposition,
            LegDisposition::NotApplicable(LegNotApplicable::MarginUnavailable)
        );
        assert_eq!(w.raw_params.parent, 50.0);
        assert!(w.reason().contains("bottom margin"));
        assert!(w.control_lines().is_empty());
        assert_eq!(w.inverse_top_left([400.0, 800.0]), None);
        let neutral =
            prepare_long_legs(&[p.clone()], &[], &params(0.0, 50.0, 50.0), None, CANVAS).unwrap();
        assert_eq!(neutral.disposition, LegDisposition::Identity);
        let disabled =
            prepare_long_legs(&[p.clone()], &[], &params(50.0, -100.0, -100.0), None, CANVAS)
                .unwrap();
        assert_eq!(disabled.disposition, LegDisposition::Identity);
        let shorter =
            prepare_long_legs(&[p.clone()], &[], &params(-50.0, 50.0, 50.0), None, CANVAS).unwrap();
        assert_eq!(
            shorter.disposition,
            LegDisposition::Applicable(LegTopology::SignedFixedBottom)
        );
        assert_eq!(p.keypoints, original.keypoints);
    }

    #[test]
    fn positive_long_legs_uses_upward_headroom_fallback_when_sole_touches_bottom_edge() {
        // Standing full-body pose whose shoes touch the bottom edge (`sole_along = 0`),
        // with ample top headroom above the head crown (`y = 0..150`).
        let mut p = pose();
        p.keypoints[0] = [400.0, 220.0, 1.0];
        p.keypoints[5] = [350.0, 290.0, 1.0];
        p.keypoints[6] = [450.0, 290.0, 1.0];
        p.keypoints[11] = [360.0, 490.0, 1.0];
        p.keypoints[12] = [440.0, 490.0, 1.0];
        p.keypoints[13] = [355.0, 700.0, 1.0];
        p.keypoints[14] = [445.0, 700.0, 1.0];
        p.keypoints[15] = [350.0, 920.0, 1.0];
        p.keypoints[16] = [450.0, 920.0, 1.0];
        p.bbox = [300.0, 160.0, 500.0, 1000.0];
        p.face_index = Some(0);
        let faces = [face(190.0, 250.0)];

        let w = prepare_long_legs_with_soles(
            &[p],
            &faces,
            &params(100.0, 0.0, 0.0),
            None,
            CANVAS,
            &[Some([400.0, 1000.0])], // sole touching bottom border => sole_along = 0!
        )
        .unwrap();
        assert_eq!(
            w.disposition,
            LegDisposition::Applicable(LegTopology::RecoveredExtension)
        );
        // Shoes/ankles stay anchored cleanly at the bottom edge (zero downward clipping).
        close(w.forward_top_left([400.0, 995.0]).unwrap()[1], 995.0);
        close(w.forward_top_left([400.0, 920.0]).unwrap()[1], 920.0);
        // Hip, torso, and face translate rigidly upward into top headroom (zero torso/face stretch!).
        let hip_dst = w.forward_top_left([400.0, 490.0]).unwrap()[1];
        let sh_dst = w.forward_top_left([400.0, 290.0]).unwrap()[1];
        let f_top_dst = w.forward_top_left([150.0, 190.0]).unwrap()[1];
        let f_bot_dst = w.forward_top_left([150.0, 250.0]).unwrap()[1];
        assert!(hip_dst < 450.0, "hip must lift upward, got {hip_dst}");
        close(hip_dst - sh_dst, 200.0);
        close(f_bot_dst - f_top_dst, 60.0);
        // Leg span (ankle - hip) elongated cleanly!
        assert!(920.0 - hip_dst > 470.0, "leg span should elongate >40px");
        // Continuous exact forward/inverse roundtrip across entire height.
        for i in 0..=1000 {
            let y = i as f32;
            let f = w.forward_top_left([400.0, y]).unwrap();
            assert!((0.0..=1000.0).contains(&f[1]));
            close(w.inverse_top_left(f).unwrap()[1], y);
        }
    }

    #[test]
    fn parent_and_offset_products_preserve_f32_operation_order() {
        for (parent, thigh, calf) in [
            (13.123_f32, 33.333336_f32, -12.242_f32),
            (-73.333336, 91.23456, -100.0),
            (100.0, 100.0, 100.0),
            (100.0, -150.0, 0.0),
        ] {
            let w = prepare(&params(parent, thigh, calf));
            let p = parent * 0.01_f32;
            let u = 1.0_f32 + thigh * 0.01_f32;
            let v = 1.0_f32 + calf * 0.01_f32;
            assert_eq!(w.strengths[0].to_bits(), ((u * p) * 0.88_f32).to_bits());
            assert_eq!(w.strengths[1].to_bits(), (v * p).to_bits());
            assert_eq!(
                w.raw_params,
                RawLegParams {
                    parent,
                    thigh_offset: thigh,
                    calf_offset: calf
                }
            );
        }
    }

    #[test]
    fn equal_ankles_choose_right_calf_and_h_k_a_use_extrema_not_average() {
        let mut p = pose();
        p.keypoints[12][1] = 420.0;
        p.keypoints[14] = [600.0, 590.0, 1.0];
        let w = prepare_long_legs(&[p], &[], &params(100.0, 0.0, 0.0), None, CANVAS).unwrap();
        let g = w.geometry.unwrap();
        assert_eq!(w.lowest_side_is_left, Some(false));
        let max_calf = (150.0_f32 * 150.0 + 210.0 * 210.0).sqrt();
        close(g.hip_y, 580.0);
        close(g.knee_y, 400.0 - 0.20 * max_calf);
        close(g.ankle_y, 200.0 + 0.08 * max_calf);
        close(g.lowest_ankle, 200.0);
        assert_eq!(g.torso_length, 210.0);
        close(g.selected_calf_length, max_calf);
        let mut left = pose();
        left.keypoints[16][1] = 790.0;
        let w = prepare_long_legs(&[left], &[], &params(100.0, 0.0, 0.0), None, CANVAS).unwrap();
        assert_eq!(w.lowest_side_is_left, Some(true));
        close(
            w.geometry.unwrap().selected_calf_length,
            (5.0_f32 * 5.0 + 200.0 * 200.0).sqrt(),
        );
    }

    #[test]
    fn stable_lowest_real_candidate_is_one_mesh_not_a_person_average() {
        let mut missing = pose();
        missing.keypoints[15][1] = 950.0;
        missing.keypoints[15][2] = 0.0;
        missing.bbox = [300.0, 100.0, 350.0, 400.0];
        let mut first = pose();
        first.keypoints[15][1] = 850.0;
        first.keypoints[16][1] = 850.0;
        let mut larger = first.clone();
        larger.keypoints[5][1] = 150.0;
        larger.keypoints[6][1] = 150.0;
        let p = params(100.0, 0.0, 0.0);
        let w = prepare_long_legs(&[missing, first, larger, pose()], &[], &p, None, CANVAS)
            .unwrap();
        // Representative skeleton is the largest projected torso-size subject (`larger`, index 2).
        assert_eq!(w.chosen_pose_index, Some(2));
        assert_eq!(
            w.disposition,
            LegDisposition::Applicable(LegTopology::RecoveredExtension)
        );
    }

    #[test]
    fn missing_legs_and_unreliable_or_inverted_chains_are_unavailable() {
        for index in [5, 6, 11, 12, 13, 14, 15, 16] {
            let mut p = pose();
            p.keypoints[index][2] = 0.3;
            let w = prepare_long_legs(&[p], &[], &params(100.0, 0.0, 0.0), None, CANVAS).unwrap();
            assert_eq!(
                w.disposition,
                LegDisposition::NotApplicable(LegNotApplicable::NoReliablePose)
            );
            assert_eq!(w.raw_params.parent, 100.0);
            assert!(w.control_lines().is_empty());
        }
        let mut p = pose();
        p.keypoints[13][1] = 300.0;
        assert_eq!(
            prepare_long_legs(&[p], &[], &params(100.0, 0.0, 0.0), None, CANVAS)
                .unwrap()
                .chosen_pose_index,
            None
        );
    }

    #[test]
    fn all_point_numbers_and_scores_must_be_finite() {
        for (index, axis, bad) in [
            (15, 0, f32::NAN),
            (14, 1, f32::INFINITY),
            (16, 2, f32::NAN),
            (0, 2, f32::NEG_INFINITY),
        ] {
            let mut p = pose();
            p.keypoints[index][axis] = bad;
            p.bbox = [0.0, 0.0, 10.0, 10.0];
            assert_eq!(
                prepare_long_legs(&[p, pose()], &[], &params(100.0, 0.0, 0.0), None, CANVAS)
                    .unwrap()
                    .chosen_pose_index,
                Some(1)
            );
        }
        for reliability in [false, true] {
            let mut p = pose();
            if reliability {
                p.reliability = f32::NAN;
            } else {
                p.score = f32::NAN;
            }
            assert_eq!(
                prepare_long_legs(&[p], &[], &params(100.0, 0.0, 0.0), None, CANVAS)
                    .unwrap()
                    .chosen_pose_index,
                None
            );
        }
    }

    #[test]
    fn face_guard_is_strict_for_both_edges_and_does_not_use_union_masks() {
        let p = params(100.0, -100.0, 0.0);
        let probe = prepare(&p);
        let ankle_target_top = CANVAS[1] - probe.control_lines()[2].target_y;
        // Disjoint faces touching boundary edges remain allowed.
        for f in [
            face(100.0, 400.0),
            face(ankle_target_top, ankle_target_top + 70.0),
        ] {
            let w = prepare_long_legs(&[pose()], &[f], &p, None, CANVAS).unwrap();
            assert_eq!(
                w.disposition,
                LegDisposition::Applicable(LegTopology::RecoveredExtension)
            );
        }
        // Any positive interior overlap — including full enclosure — is rejected.
        for f in [
            face(399.0, 401.0),
            face(ankle_target_top - 1.0, ankle_target_top + 1.0),
            face(400.0, ankle_target_top),
            face(399.0, ankle_target_top + 1.0),
        ] {
            let w = prepare_long_legs(&[pose()], &[f], &p, None, CANVAS).unwrap();
            assert_eq!(
                w.disposition,
                LegDisposition::NotApplicable(LegNotApplicable::FaceProtection { face_index: 0 })
            );
            assert_eq!(
                w.raw_params,
                RawLegParams {
                    parent: 100.0,
                    thigh_offset: -100.0,
                    calf_offset: 0.0
                }
            );
            assert!(w.control_lines().is_empty());
        }
    }

    #[test]
    fn active_face_restricts_anchor_candidates_but_all_faces_still_guard() {
        let mut a = pose();
        a.face_index = Some(0);
        let mut b = pose();
        b.face_index = Some(1);
        b.keypoints[15][1] = 850.0;
        b.keypoints[16][1] = 850.0;
        let poses = [a, b];
        let faces = [face(100.0, 200.0), face(100.0, 200.0)];
        let p = params(100.0, 0.0, 0.0);
        let w = prepare_long_legs(&poses, &faces, &p, Some(0), CANVAS).unwrap();
        assert_eq!(w.chosen_pose_index, Some(0));
        assert!(w.reason().contains("全图"));
        assert_eq!(
            prepare_long_legs(&poses, &faces, &p, None, CANVAS)
                .unwrap()
                .chosen_pose_index,
            Some(1)
        );
        assert_eq!(
            prepare_long_legs(&poses, &faces, &p, Some(9), CANVAS)
                .unwrap()
                .disposition,
            LegDisposition::NotApplicable(LegNotApplicable::InvalidActiveFace)
        );
        let guarded = [face(100.0, 200.0), face(500.0, 550.0)];
        assert_eq!(
            prepare_long_legs(&poses, &guarded, &p, Some(0), CANVAS)
                .unwrap()
                .disposition,
            LegDisposition::NotApplicable(LegNotApplicable::FaceProtection { face_index: 1 })
        );
    }

    #[test]
    fn no_person_outside_pose_and_outside_query_keep_original() {
        let p = params(100.0, 0.0, 0.0);
        let empty = prepare_long_legs(&[], &[], &p, None, CANVAS).unwrap();
        assert_eq!(empty.chosen_pose_index, None);
        assert_eq!(empty.inverse_top_left([400.0, 700.0]), None);
        let mut outside = pose();
        for kp in &mut outside.keypoints {
            kp[0] += 900.0;
        }
        assert_eq!(
            prepare_long_legs(&[outside], &[], &p, None, CANVAS)
                .unwrap()
                .chosen_pose_index,
            None
        );
        let w = prepare(&p);
        for xy in [
            [-1.0, 700.0],
            [801.0, 700.0],
            [400.0, -1.0],
            [400.0, 1100.0],
            [f32::NAN, 700.0],
        ] {
            assert_eq!(w.inverse_top_left(xy), None);
            assert_eq!(w.forward_top_left(xy), None);
        }
    }

    #[test]
    fn negative_contracts_real_legs_preserves_head_waist_and_has_continuous_fixed_bottom() {
        let w = prepare(&params(-100.0, 0.0, 0.0));
        assert_eq!(
            w.disposition,
            LegDisposition::Applicable(LegTopology::SignedFixedBottom)
        );
        assert_eq!(
            w.control_lines().last(),
            Some(&HorizontalControlLine {
                source_y: 0.0,
                target_y: 0.0
            })
        );
        for y in [0.0, 100.0, 300.0, 399.0, 400.0] {
            let xy = [400.0, y];
            assert_eq!(w.forward_top_left(xy).unwrap_or(xy), xy);
            assert_eq!(w.inverse_top_left(xy).unwrap_or(xy), xy);
        }
        let g = w.geometry.unwrap();
        let b = w.budget.unwrap();
        let ankle_line_top = CANVAS[1] - g.ankle_y;
        close(
            w.forward_top_left([400.0, ankle_line_top]).unwrap()[1],
            ankle_line_top - 0.88 * b.thigh - b.calf,
        );
        assert_eq!(w.forward_top_left([400.0, 1000.0]), Some([400.0, 1000.0]));
        assert_eq!(w.inverse_top_left([400.0, 1000.0]), Some([400.0, 1000.0]));
        for y in [999.0, 999.9, 999.99, 999.999] {
            let f = w.forward_top_left([400.0, y]).unwrap();
            assert!(f[1] < 1000.0 && f[1] > y - 1.0);
            close(w.inverse_top_left(f).unwrap()[1], y);
        }
        for pair in w.control_lines().windows(2) {
            assert!(pair[0].source_y > pair[1].source_y);
            assert!(pair[0].target_y > pair[1].target_y);
        }
    }

    #[test]
    fn signed_budget_is_point_three_b_even_when_positive_budget_is_zero() {
        let mut p = pose();
        p.keypoints[15][1] = 980.0;
        p.keypoints[16][1] = 980.0;
        let w = prepare_long_legs(&[p], &[], &params(-100.0, 0.0, 0.0), None, CANVAS).unwrap();
        assert_eq!(
            w.disposition,
            LegDisposition::Applicable(LegTopology::SignedFixedBottom)
        );
        assert_eq!(w.geometry.unwrap().lowest_ankle, 20.0);
        assert_eq!(long_leg_budget(w.geometry.unwrap()).unwrap().total, 0.0);
        assert_eq!(w.budget.unwrap().total, 0.30_f32 * 200.0);
    }

    #[test]
    fn mixed_sign_external_offsets_choose_topology_by_actual_net_shift() {
        for (p, topology, negative) in [
            (
                params(100.0, -150.0, 0.0),
                LegTopology::RecoveredExtension,
                false,
            ),
            (
                params(100.0, 0.0, -300.0),
                LegTopology::SignedFixedBottom,
                true,
            ),
        ] {
            let w = prepare(&p);
            assert_eq!(w.disposition, LegDisposition::Applicable(topology));
            assert!(w.strengths[0] * w.strengths[1] < 0.0);
            let budget = w.budget.unwrap();
            let net = w.strengths[0] * budget.thigh + w.strengths[1] * budget.calf;
            assert_eq!(net < 0.0, negative);
            let target = w.forward_top_left([400.0, 800.0]).unwrap()[1];
            assert_eq!(target < 800.0, negative);
            assert_eq!(w.raw_params.thigh_offset, p.long_legs_thigh);
            assert_eq!(w.raw_params.calf_offset, p.long_legs_calf);
        }
    }

    #[test]
    fn mixed_sign_budget_rounding_uses_actual_recovered_net_not_unrestricted_sign() {
        let mut p = pose();
        p.keypoints[13][1] = 743.0;
        p.keypoints[14][1] = 743.0;
        p.keypoints[15][1] = 880.0;
        p.keypoints[16][1] = 880.0;
        let w = prepare_long_legs(
            &[p],
            &[],
            &params(100.0, -150.0, 10.160572_f32),
            None,
            CANVAS,
        )
        .unwrap();
        assert_eq!(
            w.disposition,
            LegDisposition::Applicable(LegTopology::SignedFixedBottom)
        );
        assert_eq!(w.inverse_top_left([400.0, 1000.0]), Some([400.0, 1000.0]));
    }

    #[test]
    fn plus_100_children_double_effect_without_clamp_and_folds_preserve_raw_values() {
        // Common-gain clearance cap protects sole clearance while preserving exact thigh/calf ratio.
        let normal = prepare(&params(100.0, 0.0, 0.0));
        let boosted = prepare(&params(100.0, 100.0, 100.0));
        assert_eq!(boosted.strengths, [1.76_f32, 2.0]);
        assert!(boosted.bounded);
        assert!(boosted.reason().contains("bounded/capped"));
        let n_lines = normal.control_lines();
        let b_lines = boosted.control_lines();
        let n_th = n_lines[1].source_y - n_lines[1].target_y;
        let n_cf = (n_lines[2].source_y - n_lines[2].target_y) - n_th;
        let b_th = b_lines[1].source_y - b_lines[1].target_y;
        let b_cf = (b_lines[2].source_y - b_lines[2].target_y) - b_th;
        close(b_th / b_cf, n_th / n_cf);
        for p in [params(-1000.0, 0.0, 0.0), params(100.0, -2000.0, 100.0)] {
            let w = prepare(&p);
            assert!(matches!(
                w.disposition,
                LegDisposition::NotApplicable(LegNotApplicable::InvalidTopology(_))
            ));
            assert_eq!(w.raw_params.parent, p.long_legs);
            assert_eq!(w.raw_params.thigh_offset, p.long_legs_thigh);
            assert_eq!(w.raw_params.calf_offset, p.long_legs_calf);
            assert_eq!(w.chosen_pose_index, Some(0));
            assert_eq!(w.geometry.unwrap().lowest_ankle, 200.0);
            assert!(w.control_lines().is_empty());
            assert_eq!(w.inverse_top_left([400.0, 700.0]), None);
        }
    }

    #[test]
    fn off_canvas_ankles_use_recovered_scheme_two_and_signed_crossing_is_explicit() {
        let mut p = pose();
        p.keypoints[15][1] = 1000.0;
        p.keypoints[16][1] = 1000.0;
        // Off-canvas ankles have zero bottom clearance and must never bypass margin checks.
        let w =
            prepare_long_legs(&[p.clone()], &[], &params(100.0, 0.0, 0.0), None, CANVAS).unwrap();
        assert_eq!(
            w.disposition,
            LegDisposition::NotApplicable(LegNotApplicable::MarginUnavailable)
        );
        assert!(w.control_lines().is_empty());
        let w = prepare_long_legs(&[p], &[], &params(-100.0, 0.0, 0.0), None, CANVAS).unwrap();
        assert!(matches!(
            w.disposition,
            LegDisposition::NotApplicable(LegNotApplicable::InvalidTopology(_))
        ));
        assert_eq!(w.geometry.unwrap().lowest_ankle, 0.0);
    }

    #[test]
    fn whole_width_has_same_y_displacement_and_forward_inverse_roundtrip() {
        for p in [
            params(100.0, 100.0, 100.0),
            params(-100.0, 0.0, 0.0),
            params(100.0, 0.0, -300.0),
        ] {
            let w = prepare(&p);
            for i in 0..=1000 {
                let y = i as f32;
                let expected = w.inverse_top_left([400.0, y]).unwrap_or([400.0, y])[1];
                for x in [0.0, 1.0, 400.0, 799.0, 800.0] {
                    let xy = [x, y];
                    assert_eq!(w.inverse_top_left(xy).unwrap_or(xy), [x, expected]);
                    let forward = w.forward_top_left(xy).unwrap_or(xy);
                    if forward[1] <= CANVAS[1] {
                        close(w.inverse_top_left(forward).unwrap_or(forward)[1], y);
                    }
                }
            }
        }
    }

    #[test]
    fn malformed_trust_boundary_errors_keep_raw_parameters() {
        let p = params(77.0, -23.0, 19.0);
        for canvas in [[0.0, 1000.0], [800.0, f32::NAN], [800.0, f32::INFINITY]] {
            let error = prepare_long_legs(&[], &[], &p, None, canvas).unwrap_err();
            assert_eq!(
                error.raw_params,
                RawLegParams {
                    parent: 77.0,
                    thigh_offset: -23.0,
                    calf_offset: 19.0
                }
            );
        }
        let p = params(f32::NAN, 42.0, 10.0);
        let e = prepare_long_legs(&[], &[], &p, None, CANVAS).unwrap_err();
        assert_eq!(e.raw_params.parent.to_bits(), p.long_legs.to_bits());
        assert_eq!(e.raw_params.thigh_offset, 42.0);
        let mut f = face(100.0, 200.0);
        f.score = f32::NAN;
        assert!(
            prepare_long_legs(&[pose()], &[f], &params(100.0, 0.0, 0.0), None, CANVAS).is_err()
        );
        let mut f = face(200.0, 100.0);
        f.bbox[0] = f32::INFINITY;
        assert!(
            prepare_long_legs(&[pose()], &[f], &params(100.0, 0.0, 0.0), None, CANVAS).is_err()
        );
    }
}
