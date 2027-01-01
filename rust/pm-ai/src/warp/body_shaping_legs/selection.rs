//! The selected face restricts anchor candidates only. Global mode additionally
//! checks the largest subject and other substantial, non-duplicate poses.
mod candidate;

use super::{
    LegNotApplicable, LegOrientation, LongLegGeometry, PoseInstance, Scene, MIN_SEGMENT_TORSO_RATIO,
};
use candidate::evaluate_pose_candidate;

const DUPLICATE_BOX_OVERLAP: f32 = 0.70_f32;
const SUBSTANTIAL_GROUP_AREA_RATIO: f32 = 0.40_f32;
const ACTIVE_AGGREGATE_AREA_RATIO: f32 = 0.25_f32;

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

pub(super) struct Segments {
    pub pose_index: usize,
    pub orientation: LegOrientation,
    pub geometry: LongLegGeometry,
    pub axis_len: f32,
    pub sole_along: f32,
    pub lowest_side_is_left: bool,
    pub calf_active: bool,
    thigh_active: bool,
}

impl Segments {
    pub(super) fn enabled_strengths(&self, [t, c]: [f32; 2]) -> [f32; 2] {
        [
            if self.thigh_active { t } else { 0.0_f32 },
            if self.calf_active { c } else { 0.0_f32 },
        ]
    }
}

pub(super) fn select(
    scene: &Scene<'_>,
    active_face: Option<usize>,
    sole_points: &[Option<[f32; 2]>],
) -> Result<Segments, LegNotApplicable> {
    let Scene {
        poses,
        faces,
        canvas,
    } = *scene;
    if active_face.is_some_and(|i| i >= faces.len()) {
        return Err(LegNotApplicable::InvalidActiveFace);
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
        return Err(if saw_posture_reject {
            LegNotApplicable::PostureNotApplicable
        } else {
            LegNotApplicable::NoReliablePose
        });
    }

    if active_face.is_none() && poses.len() > 1 {
        eligible = group_for_global_mode(poses, &evals, &eligible)?;
    }
    aggregate(&eligible, canvas)
}

fn group_for_global_mode(
    poses: &[PoseInstance],
    evals: &[PoseEvaluation],
    eligible: &[LegPoseCandidate],
) -> Result<Vec<LegPoseCandidate>, LegNotApplicable> {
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
            .ok_or(LegNotApplicable::NoReliablePose)?;
        if !matches!(evals[primary_idx], PoseEvaluation::Eligible(_)) {
            return Err(LegNotApplicable::PostureNotApplicable);
        }
        // Any other substantial non-duplicate pose with confident legs failing a posture gate
        // (e.g., seated group where one subject looks borderline upright) vetoes global mode.
        for &(i, ba) in &non_dup {
            if ba >= SUBSTANTIAL_GROUP_AREA_RATIO * max_ba
                && matches!(evals[i], PoseEvaluation::PostureRejected)
            {
                return Err(LegNotApplicable::PostureNotApplicable);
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
        .ok_or(LegNotApplicable::NoReliablePose)?;
    let primary_orient = primary_cand.orientation;
    Ok(eligible
        .iter()
        .filter(|c| {
            c.orientation == primary_orient
                && (c.torso_area_score
                    >= ACTIVE_AGGREGATE_AREA_RATIO * primary_cand.torso_area_score
                    || c.bbox_area >= ACTIVE_AGGREGATE_AREA_RATIO * primary_cand.bbox_area)
        })
        .cloned()
        .collect())
}

fn aggregate(
    active_group: &[LegPoseCandidate],
    canvas: [f32; 2],
) -> Result<Segments, LegNotApplicable> {
    // Representative skeleton: largest projected torso-size score (tie-break: lowest ankle, then pose order).
    let rep = active_group
        .iter()
        .max_by(|a, b| {
            a.torso_area_score
                .total_cmp(&b.torso_area_score)
                .then_with(|| b.ankle_low_along.total_cmp(&a.ankle_low_along))
                .then_with(|| b.pose_index.cmp(&a.pose_index))
        })
        .ok_or(LegNotApplicable::NoReliablePose)?;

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
        return Err(LegNotApplicable::PostureNotApplicable);
    }
    if hip_along <= knee_along || knee_along <= ankle_along {
        return Err(LegNotApplicable::PostureNotApplicable);
    }

    let geometry = LongLegGeometry {
        hip_y: hip_along,
        knee_y: knee_along,
        ankle_y: ankle_along,
        torso_length: r_ref,
        lowest_ankle: ankle_low_along,
        selected_calf_length: rep.selected_calf_length,
    };
    Ok(Segments {
        geometry,
        orientation,
        axis_len,
        pose_index: rep.pose_index,
        lowest_side_is_left: rep.lowest_side_is_left,
        sole_along,
        thigh_active,
        calf_active,
    })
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
