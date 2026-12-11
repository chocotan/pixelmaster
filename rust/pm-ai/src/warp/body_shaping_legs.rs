//! Recovered positive-domain long-leg formula + PixelMaster signed/offset compatibility.
//!
//! Evidence: `prior-height-findings.md:100..217`. The original accepts p/u/v in
//! [0,1] and does not draw both-negative strengths. THIS adapter preserves our
//! signed UI percentages: p=P*.01, u=1+U*.01, v=1+V*.01, t=(u*p)*.88, c=v*p,
//! in that f32 order. Child zero is neutral, -100 disables its segment, +100
//! doubles it; parent zero disables both. This is not the original UI/negative
//! domain. Finite external values extrapolate too; folds are rejected, never
//! clamped or retried with smaller parameters. No second legacy/RBF warp runs.
//!
//! Inputs are already in CURRENT body-space continuous top-left boundary pixels
//! (the caller owns any pixel-center +.5 and preceding forward transforms).
//! Conversion is H-y, never H-1-y. Missing legs are not inferred from a bbox,
//! defaults or a fixed band. Our safety policy requires finite points/scores,
//! shoulders/hips/knees/ankles with score > .3, and both hip > knee > ankle
//! chains in bottom-up coordinates; this is not a claim of original IsValid parity.
//!
//! Stable lowest-ankle selection chooses ONE anchor pose. active_face restricts
//! candidates via pose.face_index, not affected pixels: the strip is 全图 / full
//! width x=0..W, including other people and background at the same Y. Face bbox
//! edges strictly inside the predicted ankle-to-hip interval disable this stage.
//! There is no person-X fade, segmentation mask or multi-person denominator.
//!
//! Net shift is evaluated with the actual recovered budget before choosing a
//! topology, including opposite-sign t/c from external child offsets below -100.
//! If that budget is zero, .3B supplies the sign so shortening still works with
//! no footroom. Net >= 0 uses long_leg_budget and LongLegMesh unchanged (A<=0's
//! three-line scheme included). Net < 0 uses our own .3B budget and real h/k/a lines plus
//! a fixed source=target=0 bottom line. It inserts that line in source order even
//! for off-canvas ankles; any source/target crossing is explicitly unavailable.
//! This avoids the uncovered bottom seam of a negative native mesh. Above-hip
//! and outside maps return None (KEEP ORIGINAL); inactive stages do the same.
//! The parent consumes this stage and forwards poses/faces again before height.

use super::body_shaping_geometry::{
    long_leg_budget, GeometryError, HorizontalControlLine, LongLegBudget, LongLegGeometry,
    LongLegMesh, LongLegScheme,
};
use super::LiquifyParams;
use crate::{pose::PoseInstance, Face};
use std::fmt;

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
    MarginUnavailable,
    FaceProtection { face_index: usize },
    InvalidTopology(GeometryError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LegDisposition {
    Identity,
    Applicable(LegTopology),
    NotApplicable(LegNotApplicable),
}

/// Trust-boundary failures also retain the unmodified user values.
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
enum LegMesh {
    Recovered(LongLegMesh),
    Signed(Vec<HorizontalControlLine>),
}

#[derive(Debug, Clone)]
pub struct PreparedLegWarp {
    pub raw_params: RawLegParams,
    /// Rendered [t,c], including parent coupling and the recovered .88 factor.
    pub strengths: [f32; 2],
    pub disposition: LegDisposition,
    /// Index into the supplied, already-forwarded pose list (chosenPoseIndex).
    pub chosen_pose_index: Option<usize>,
    pub geometry: Option<LongLegGeometry>,
    pub budget: Option<LongLegBudget>,
    pub lowest_side_is_left: Option<bool>,
    canvas: [f32; 2],
    mesh: Option<LegMesh>,
}

impl PreparedLegWarp {
    pub fn reason(&self) -> &'static str {
        match self.disposition {
            LegDisposition::Identity => "zero effective long-leg displacement",
            LegDisposition::Applicable(_) => {
                "全图 full-width strips; selected face chooses anchor only"
            }
            LegDisposition::NotApplicable(reason) => match reason {
                LegNotApplicable::InvalidActiveFace => {
                    "active face is outside the supplied face list"
                }
                LegNotApplicable::NoReliablePose => {
                    "no real reliable shoulder/hip/knee/ankle candidate"
                }
                LegNotApplicable::MarginUnavailable => {
                    "long-leg bottom margin unavailable for positive extension"
                }
                LegNotApplicable::FaceProtection { .. } => {
                    "face bbox edge strictly inside ankle-to-hip interval"
                }
                LegNotApplicable::InvalidTopology(error) => error.0,
            },
        }
    }

    /// Full-width bottom-up source/target lines; empty when not applied.
    pub fn control_lines(&self) -> &[HorizontalControlLine] {
        match &self.mesh {
            Some(LegMesh::Recovered(mesh)) => mesh.control_lines(),
            Some(LegMesh::Signed(lines)) => lines,
            None => &[],
        }
    }

    /// None means keep the original coordinate/UV outside the mesh. Its real
    /// Y controls may extend beyond the canvas; geometry queries are not clamped.
    pub fn inverse_top_left(&self, point: [f32; 2]) -> Option<[f32; 2]> {
        if !self.valid_point(point) {
            return None;
        }
        match &self.mesh {
            Some(LegMesh::Recovered(mesh)) => mesh.inverse_top_left(point),
            Some(LegMesh::Signed(lines)) => self.map_lines(lines, point, true),
            None => None,
        }
    }

    /// Source-to-target companion for forwarding geometry into the height stage.
    /// Positive extension can return a target below the canvas; do not clamp it.
    pub fn forward_top_left(&self, point: [f32; 2]) -> Option<[f32; 2]> {
        if !self.valid_point(point) {
            return None;
        }
        self.map_lines(self.control_lines(), point, false)
    }

    fn valid_point(&self, [x, y]: [f32; 2]) -> bool {
        x.is_finite() && y.is_finite() && x >= 0.0 && x <= self.canvas[0]
    }

    fn map_lines(
        &self,
        lines: &[HorizontalControlLine],
        [x, y]: [f32; 2],
        inverse: bool,
    ) -> Option<[f32; 2]> {
        // Transform endpoints, not H-(H-y): the latter can lose f32 boundaries.
        for pair in lines.windows(2) {
            let endpoints = |line: HorizontalControlLine| {
                let (from, to) = if inverse {
                    (line.target_y, line.source_y)
                } else {
                    (line.source_y, line.target_y)
                };
                [self.canvas[1] - from, self.canvas[1] - to]
            };
            let [from, to] = endpoints(pair[0]);
            let [next, to_next] = endpoints(pair[1]);
            if y < from || y > next {
                continue;
            }
            // Return exact control points, including the fixed hip/bottom.
            let result = if y == from {
                to
            } else if y == next {
                to_next
            } else {
                to + (y - from) / (next - from) * (to_next - to)
            };
            return result.is_finite().then_some([x, result]);
        }
        None
    }
}

fn distance(a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

fn candidate(pose: &PoseInstance, [width, height]: [f32; 2]) -> Option<(LongLegGeometry, bool)> {
    if !pose.score.is_finite()
        || !pose.reliability.is_finite()
        || !pose.keypoints.iter().flatten().all(|v| v.is_finite())
        || [5, 6, 11, 12, 13, 14, 15, 16]
            .iter()
            .any(|&i| pose.keypoints[i][2] <= 0.3_f32)
    {
        return None;
    }
    let point = |i: usize| [pose.keypoints[i][0], height - pose.keypoints[i][1]];
    let (lh, rh, lk, rk, la, ra) = (
        point(11),
        point(12),
        point(13),
        point(14),
        point(15),
        point(16),
    );
    if !(lh[1] > lk[1] && lk[1] > la[1] && rh[1] > rk[1] && rk[1] > ra[1]) {
        return None;
    }
    let anchors = [lh, rh, lk, rk, la, ra];
    if anchors.iter().all(|p| p[0] < 0.0)
        || anchors.iter().all(|p| p[0] > width)
        || lh[1].max(rh[1]) <= 0.0
        || la[1].min(ra[1]) >= height
    {
        return None;
    }
    let mid = |a: [f32; 2], b: [f32; 2]| [(a[0] + b[0]) * 0.5_f32, (a[1] + b[1]) * 0.5_f32];
    let left = ra[1] > la[1]; // equal ankles choose right
    let geometry = LongLegGeometry {
        hip_y: lh[1].max(rh[1]),
        knee_y: lk[1].min(rk[1]),
        ankle_y: la[1].min(ra[1]),
        torso_length: distance(mid(point(5), point(6)), mid(lh, rh)),
        lowest_ankle: la[1].min(ra[1]),
        selected_calf_length: if left {
            distance(lk, la)
        } else {
            distance(rk, ra)
        },
    };
    if geometry.torso_length <= 0.0 || long_leg_budget(geometry).is_err() {
        return None;
    }
    Some((geometry, left))
}

/// Validate source AND target ordering in bottom-up and converted f32 top-left.
fn validate_lines(lines: &[HorizontalControlLine], height: f32) -> Result<(), GeometryError> {
    for pair in lines.windows(2) {
        for (a, b) in [
            (pair[0].source_y, pair[1].source_y),
            (pair[0].target_y, pair[1].target_y),
        ] {
            let span = a - b;
            let top_span = (height - b) - (height - a);
            if !span.is_finite() || span <= 0.0 || !top_span.is_finite() || top_span <= 0.0 {
                return Err(GeometryError(
                    "long-leg lines cross or collapse in f32 canvas coordinates",
                ));
            }
        }
    }
    Ok(())
}

/// Prepare geometry only: no inference, model, GPU, mask or parameter mutation.
/// Finite raw percentages extrapolate; topology failure is an explicit state.
/// Malformed canvas, parameters or face bboxes/scores return an error with raw values.
pub fn prepare_long_legs(
    poses: &[PoseInstance],
    faces: &[Face],
    params: &LiquifyParams,
    active_face: Option<usize>,
    canvas: [f32; 2],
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
        geometry: None,
        budget: None,
        lowest_side_is_left: None,
        canvas,
        mesh: None,
    };
    if active_face.is_some_and(|i| i >= faces.len()) {
        prepared.disposition = LegDisposition::NotApplicable(LegNotApplicable::InvalidActiveFace);
        return Ok(prepared);
    }
    let mut candidates: Vec<_> = poses
        .iter()
        .enumerate()
        .filter(|(_, pose)| active_face.is_none_or(|i| pose.face_index == Some(i)))
        .filter_map(|(index, pose)| candidate(pose, canvas).map(|(g, left)| (index, g, left)))
        .collect();
    // sort_by is stable, and numeric equality (including +/-0) retains pose order.
    candidates.sort_by(|a, b| a.1.lowest_ankle.partial_cmp(&b.1.lowest_ankle).unwrap());
    let Some(&(index, geometry, left)) = candidates.first() else {
        prepared.disposition = LegDisposition::NotApplicable(LegNotApplicable::NoReliablePose);
        return Ok(prepared);
    };
    prepared.chosen_pose_index = Some(index);
    prepared.geometry = Some(geometry);
    prepared.lowest_side_is_left = Some(left);
    if t == 0.0 && c == 0.0 {
        return Ok(prepared);
    }

    // Our signed budget is explicit; never falsify lowest_ankle to bypass helper.
    let total = 0.30_f32 * geometry.torso_length;
    let thigh_len = geometry.hip_y - geometry.knee_y;
    let calf_len = geometry.knee_y - geometry.ankle_y;
    let denominator = thigh_len + calf_len;
    let signed_budget = LongLegBudget {
        total,
        thigh: total * thigh_len / denominator,
        calf: total * calf_len / denominator,
    };
    let recovered_budget = long_leg_budget(geometry).map_err(|e| error(e.0))?;
    let net = if recovered_budget.total > 0.0 {
        t * recovered_budget.thigh + c * recovered_budget.calf
    } else {
        t * signed_budget.thigh + c * signed_budget.calf
    };
    if !net.is_finite() {
        return Err(error("long-leg net displacement overflow"));
    }
    let signed = net < 0.0;
    let budget = if signed {
        signed_budget
    } else {
        recovered_budget
    };
    prepared.budget = Some(budget);
    if budget.total == 0.0 {
        prepared.disposition = LegDisposition::NotApplicable(LegNotApplicable::MarginUnavailable);
        return Ok(prepared);
    }
    let thigh_shift = t * budget.thigh;
    let calf_shift = c * budget.calf;
    let ankle_target = geometry.ankle_y - thigh_shift - calf_shift;
    if ![thigh_shift, calf_shift, ankle_target]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err(error("long-leg target displacement overflow"));
    }
    let low = ankle_target.min(geometry.hip_y);
    let high = ankle_target.max(geometry.hip_y);
    for (face_index, face) in faces.iter().enumerate() {
        if [canvas[1] - face.bbox[1], canvas[1] - face.bbox[3]]
            .iter()
            .any(|&y| low < y && y < high)
        {
            prepared.disposition =
                LegDisposition::NotApplicable(LegNotApplicable::FaceProtection { face_index });
            return Ok(prepared);
        }
    }
    let (mesh, topology) = if signed {
        let mut lines = vec![
            HorizontalControlLine {
                source_y: geometry.hip_y,
                target_y: geometry.hip_y,
            },
            HorizontalControlLine {
                source_y: geometry.knee_y,
                target_y: geometry.knee_y - thigh_shift,
            },
            HorizontalControlLine {
                source_y: geometry.ankle_y,
                target_y: ankle_target,
            },
        ];
        let bottom = lines
            .iter()
            .position(|l| l.source_y <= 0.0)
            .unwrap_or(lines.len());
        lines.insert(
            bottom,
            HorizontalControlLine {
                source_y: 0.0,
                target_y: 0.0,
            },
        );
        (Some(LegMesh::Signed(lines)), LegTopology::SignedFixedBottom)
    } else {
        let scheme = if geometry.ankle_y > 0.0 {
            LongLegScheme::Scheme1
        } else {
            LongLegScheme::Scheme2
        };
        match LongLegMesh::new(canvas[0], canvas[1], geometry, scheme, t, c) {
            Ok(mesh) => (
                mesh.map(LegMesh::Recovered),
                LegTopology::RecoveredExtension,
            ),
            Err(e) => {
                prepared.disposition =
                    LegDisposition::NotApplicable(LegNotApplicable::InvalidTopology(e));
                return Ok(prepared);
            }
        }
    };
    prepared.mesh = mesh;
    if let Err(e) = validate_lines(prepared.control_lines(), canvas[1]) {
        prepared.mesh = None;
        prepared.disposition = LegDisposition::NotApplicable(LegNotApplicable::InvalidTopology(e));
    } else if prepared.mesh.is_some() {
        prepared.disposition = LegDisposition::Applicable(topology);
    }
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
        assert!((a - b).abs() <= 0.001, "{a} != {b}");
    }

    #[test]
    fn neutral_children_keep_parent_100_active_and_minus_100_disables_one_segment() {
        let w = prepare(&params(100.0, 0.0, 0.0));
        assert_eq!(
            w.disposition,
            LegDisposition::Applicable(LegTopology::RecoveredExtension)
        );
        assert_eq!(w.strengths, [0.88_f32, 1.0]);
        assert_eq!(
            w.budget.unwrap(),
            LongLegBudget {
                total: 0.30_f32 * 200.0,
                thigh: (0.30_f32 * 200.0) * 200.0 / 400.0,
                calf: (0.30_f32 * 200.0) * 200.0 / 400.0
            }
        );
        close(w.forward_top_left([400.0, 800.0]).unwrap()[1], 856.4);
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
        p.keypoints[15][1] = 950.0;
        p.keypoints[16][1] = 950.0;
        let original = p.clone();
        let requested = params(50.0, 50.0, 50.0);
        let w = prepare_long_legs(&[p.clone()], &[], &requested, None, CANVAS).unwrap();
        assert_eq!(w.disposition, LegDisposition::NotApplicable(LegNotApplicable::MarginUnavailable));
        assert_eq!(w.raw_params.parent, 50.0);
        assert!(w.reason().contains("bottom margin"));
        assert!(w.control_lines().is_empty());
        assert_eq!(w.inverse_top_left([400.0, 800.0]), None);
        let neutral = prepare_long_legs(&[p.clone()], &[], &params(0.0, 50.0, 50.0), None, CANVAS).unwrap();
        assert_eq!(neutral.disposition, LegDisposition::Identity);
        let disabled = prepare_long_legs(&[p.clone()], &[], &params(50.0, -100.0, -100.0), None, CANVAS).unwrap();
        assert_eq!(disabled.disposition, LegDisposition::Identity);
        let shorter = prepare_long_legs(&[p.clone()], &[], &params(-50.0, 50.0, 50.0), None, CANVAS).unwrap();
        assert_eq!(shorter.disposition, LegDisposition::Applicable(LegTopology::SignedFixedBottom));
        assert_eq!(p.keypoints, original.keypoints);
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
        assert_eq!(
            [g.hip_y, g.knee_y, g.ankle_y, g.lowest_ankle],
            [600.0, 400.0, 200.0, 200.0]
        );
        assert_eq!(g.torso_length, 210.0);
        assert_eq!(
            g.selected_calf_length,
            (150.0_f32 * 150.0 + 210.0 * 210.0).sqrt()
        );
        let mut left = pose();
        left.keypoints[16][1] = 790.0;
        let w = prepare_long_legs(&[left], &[], &params(100.0, 0.0, 0.0), None, CANVAS).unwrap();
        assert_eq!(w.lowest_side_is_left, Some(true));
        assert_eq!(
            w.geometry.unwrap().selected_calf_length,
            (5.0_f32 * 5.0 + 200.0 * 200.0).sqrt()
        );
    }

    #[test]
    fn stable_lowest_real_candidate_is_one_mesh_not_a_person_average() {
        let mut missing = pose();
        missing.keypoints[15][1] = 950.0;
        missing.keypoints[15][2] = 0.0;
        let mut first = pose();
        first.keypoints[15][1] = 850.0;
        first.keypoints[16][1] = 850.0;
        let mut tie = first.clone();
        tie.keypoints[5][1] = 150.0;
        tie.keypoints[6][1] = 150.0;
        let p = params(100.0, 0.0, 0.0);
        let alone = prepare_long_legs(&[first.clone()], &[], &p, None, CANVAS).unwrap();
        let w = prepare_long_legs(&[missing, first, tie, pose()], &[], &p, None, CANVAS).unwrap();
        assert_eq!(w.chosen_pose_index, Some(1));
        assert_eq!(w.control_lines(), alone.control_lines());
        assert_eq!(
            w.forward_top_left([23.0, 700.0]),
            alone.forward_top_left([23.0, 700.0])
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
        // t=0,c=1 makes the exact predicted Y-up interval [170,600].
        let p = params(100.0, -100.0, 0.0);
        for f in [
            face(400.0, 830.0),
            face(100.0, 400.0),
            face(830.0, 900.0),
            face(399.0, 831.0),
        ] {
            let w = prepare_long_legs(&[pose()], &[f], &p, None, CANVAS).unwrap();
            assert_eq!(
                w.disposition,
                LegDisposition::Applicable(LegTopology::RecoveredExtension)
            );
        }
        for f in [face(399.0, 401.0), face(829.0, 831.0)] {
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
        close(w.forward_top_left([400.0, 800.0]).unwrap()[1], 743.6);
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
        // UI offsets stop at -100; these are explicit finite external fixtures.
        for (p, topology, negative) in [
            (
                params(100.0, -150.0, 0.0),
                LegTopology::RecoveredExtension,
                false,
            ),
            (
                params(100.0, 0.0, -200.0),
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
        let budget = long_leg_budget(w.geometry.unwrap()).unwrap();
        let native_net = w.strengths[0] * budget.thigh + w.strengths[1] * budget.calf;
        assert_eq!(native_net, -0.0000019073486_f32);
        assert_eq!(
            w.disposition,
            LegDisposition::Applicable(LegTopology::SignedFixedBottom)
        );
        let used = w.budget.unwrap();
        assert_eq!(
            w.strengths[0] * used.thigh + w.strengths[1] * used.calf,
            0.0
        );
        assert_eq!(w.inverse_top_left([400.0, 1000.0]), Some([400.0, 1000.0]));
    }

    #[test]
    fn plus_100_children_double_effect_without_clamp_and_folds_preserve_raw_values() {
        let normal = prepare(&params(100.0, 0.0, 0.0));
        let boosted = prepare(&params(100.0, 100.0, 100.0));
        assert_eq!(boosted.strengths, [1.76_f32, 2.0]);
        close(
            boosted.forward_top_left([400.0, 800.0]).unwrap()[1] - 800.0,
            2.0 * (normal.forward_top_left([400.0, 800.0]).unwrap()[1] - 800.0),
        );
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
        let w =
            prepare_long_legs(&[p.clone()], &[], &params(100.0, 0.0, 0.0), None, CANVAS).unwrap();
        assert_eq!(w.control_lines().len(), 3);
        assert_eq!(w.budget.unwrap().total, 0.30_f32 * 200.0);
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
            params(100.0, 0.0, -200.0),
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
