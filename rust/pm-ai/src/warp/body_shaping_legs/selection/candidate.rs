//! Evaluate a single already-forwarded skeleton in its foot-to-head frame.
use super::super::{
    angle_deg, detect_orientation, distance, is_full_canvas_bbox, mid, sub, Face, LegOrientation,
    PoseInstance, KP_CONFIDENCE, MIN_SEGMENT_TORSO_RATIO,
};
use super::{bbox_area, LegPoseCandidate, PoseEvaluation};

const MAX_HEAD_SIZE_RATIO: f32 = 0.45_f32;
const MAX_INTER_THIGH_ANGLE_DEG: f32 = 60.0_f32;
const KNEE_BENT_TRIGGER_DEG: f32 = 140.0_f32;
const KNEE_DEEP_BEND_DEG: f32 = 90.0_f32;
const BILATERAL_KNEE_MIN_DEG: f32 = 142.0_f32;
const SEATED_THIGH_CALF_RATIO: f32 = 0.72_f32;
const SEATED_THIGH_TORSO_RATIO: f32 = 0.65_f32;
const BORDER_ANKLE_MARGIN_RATIO: f32 = 0.028_f32;
const BORDER_BBOX_MARGIN_RATIO: f32 = 0.015_f32;
const CROPPED_THIGH_CALF_MAX_RATIO: f32 = 1.75_f32;
const CROPPED_ANKLE_MARGIN_RATIO: f32 = 0.04_f32;
const KNEE_CALF_SHIFT_FACTOR: f32 = 0.20_f32;
const ANKLE_COLLAR_FACTOR: f32 = 0.08_f32;
const HORIZONTAL_HIP_OFFSET_FACTOR: f32 = 0.22_f32;
const HORIZONTAL_HEAD_MARGIN_FRAC: f32 = 0.01_f32;
const FALLBACK_SOLE_CALF_RESERVE: f32 = 0.44_f32;

pub(super) fn evaluate_pose_candidate(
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
    let mut sole_along =
        if let Some(sp) = sole_point.filter(|p| p[0].is_finite() && p[1].is_finite()) {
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
