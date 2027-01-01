//! Clearance is measured on the original orientation axis after earlier
//! body transforms. Every visible head constrains the shared upper band.
use super::{
    distance, is_full_canvas_bbox, mid, selection::Segments, LegOrientation, Scene, KP_CONFIDENCE,
};

const SOLE_SAFETY_PAD_FRAC: f32 = 0.004_f32;

pub(super) struct Clearance {
    pub floor: f32,
    pub head_band: f32,
    pub top: f32,
}

pub(super) fn measure(
    scene: &Scene<'_>,
    segments: &Segments,
    [t_eff, c_eff]: [f32; 2],
    desired_total: f32,
) -> Clearance {
    let axis_len = segments.axis_len;
    let ankle_low_along = segments.geometry.lowest_ankle;
    let hip_along = segments.geometry.hip_y;
    let sole_along = segments.sole_along;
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
        headroom(scene, segments, safe_room, desired_total)
    } else {
        (axis_len, 0.0)
    };
    Clearance {
        floor: safe_room,
        head_band: head_band_along,
        top: safe_top_room,
    }
}

fn headroom(
    scene: &Scene<'_>,
    segments: &Segments,
    safe_room: f32,
    desired_total: f32,
) -> (f32, f32) {
    let r_ref = segments.geometry.torso_length;
    let axis_len = segments.axis_len;
    let hip_along = segments.geometry.hip_y;
    let highest_crown_along = highest_crown(scene, segments);
    let head_reserve = (0.045 * r_ref).max(2.0).min(0.08 * axis_len);
    let head_band = (highest_crown_along + head_reserve).clamp(hip_along + 4.0, axis_len);
    let raw_top = (axis_len - head_band).max(0.0);
    if raw_top >= (0.015 * axis_len).max(1.0) && head_band > hip_along + 4.0 {
        let positive_room = if safe_room < desired_total {
            raw_top * 0.70
        } else {
            0.0
        };
        (head_band, positive_room)
    } else {
        (axis_len, 0.0)
    }
}

fn highest_crown(scene: &Scene<'_>, segments: &Segments) -> f32 {
    let Scene {
        poses,
        faces,
        canvas,
    } = *scene;
    let hip_along = segments.geometry.hip_y;
    let orientation = segments.orientation;
    let r_ref = segments.geometry.torso_length;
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
    highest_crown_along
}
