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

mod clearance;
mod mesh;
mod motion;
mod selection;
mod sole;

#[cfg(test)]
use super::body_shaping_geometry::long_leg_budget;
use super::body_shaping_geometry::{
    GeometryError, HorizontalControlLine, LegOrientation, LongLegBudget, LongLegGeometry,
    LongLegStripMesh,
};
use super::LiquifyParams;
use crate::{pose::PoseInstance, Face};
use std::fmt;

pub use sole::measure_pose_sole_point;
pub(super) use sole::measure_sole;

const KP_CONFIDENCE: f32 = 0.3_f32;
const MAX_AXIS_ANGLE_DEG: f32 = 50.0_f32;
const MIN_HORIZONTAL_LEG_SPAN_RATIO: f32 = 0.70_f32;
const MIN_SEGMENT_TORSO_RATIO: f32 = 0.30_f32;
// Signed shortening may expand the empty floor or the empty band above the head.
const MAX_BACKGROUND_EXPANSION: f32 = 1.6_f32;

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
    let scene = Scene {
        poses,
        faces,
        canvas,
    };
    let mut report = PreparedLegWarp::requested(params, &scene)?;
    match report.resolve(&scene, active_face, sole_points) {
        Ok(()) => Ok(report),
        Err(Stop::Unavailable(reason)) => {
            report.disposition = LegDisposition::NotApplicable(reason);
            Ok(report)
        }
        Err(Stop::Overflow(reason)) => Err(LegPrepareError {
            raw_params: report.raw_params,
            reason,
        }),
    }
}

struct Scene<'a> {
    poses: &'a [PoseInstance],
    faces: &'a [Face],
    canvas: [f32; 2],
}

// Ineligible geometry preserves the last successful preparation stage for
// diagnostics. Arithmetic overflow is an invalid request, not a disabled edit.
enum Stop {
    Unavailable(LegNotApplicable),
    Overflow(&'static str),
}

impl From<LegNotApplicable> for Stop {
    fn from(reason: LegNotApplicable) -> Self {
        Self::Unavailable(reason)
    }
}

impl PreparedLegWarp {
    fn requested(params: &LiquifyParams, scene: &Scene<'_>) -> Result<Self, LegPrepareError> {
        let canvas = scene.canvas;
        let faces = scene.faces;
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

        Ok(Self {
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
        })
    }

    fn resolve(
        &mut self,
        scene: &Scene<'_>,
        active_face: Option<usize>,
        sole_points: &[Option<[f32; 2]>],
    ) -> Result<(), Stop> {
        let segments = selection::select(scene, active_face, sole_points)?;
        self.chosen_pose_index = Some(segments.pose_index);
        self.orientation = Some(segments.orientation);
        self.geometry = Some(segments.geometry);
        self.lowest_side_is_left = Some(segments.lowest_side_is_left);

        let effective = segments.enabled_strengths(self.strengths);
        if effective == [0.0, 0.0] {
            return Ok(());
        }
        let plan = motion::allocate(scene, &segments, effective)?;
        self.budget = Some(plan.budget);
        let targets = plan.targets(&segments)?;
        let Some(mesh) = mesh::build(scene, &segments, &plan, &targets)? else {
            return Ok(());
        };
        self.bounded = targets.bounded;
        self.mesh = Some(mesh);
        self.disposition = LegDisposition::Applicable(plan.topology);
        Ok(())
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
