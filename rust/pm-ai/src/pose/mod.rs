//! COCO-17 top-down poses and face-to-person association.

mod executor;
mod simcc;

use crate::anatomy::{
    pose_confidence, Coco17Keypoint, COCO_HEAD_KEYPOINTS, COCO_IMPORTANT_KEYPOINTS,
    COCO_KEYPOINT_COUNT,
};
use crate::Face;
use ort::session::Session;
use serde::{Deserialize, Serialize};

pub const MODEL_FILENAME: &str = "pose_rtmpose_m_body7_256x192_min4_fp16_folded.onnx";
pub const POSE_MICROBATCH: usize = 4;
pub const MAX_PERSONS: usize = pm_render_contract::semantics::PERSON_SLOTS;
const KEYPOINT_THRESHOLD: f32 = pose_confidence::STRICT;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PoseInstance {
    /// Runtime-only compatibility slot, reassigned from current bbox order.
    pub person_id: u8,
    /// Persistent entity identity assigned only by single-photo reconciliation.
    #[serde(default)]
    pub instance_id: Option<pm_domain::InstanceId>,
    /// [x1, y1, x2, y2] in image pixels.
    pub bbox: [f32; 4],
    pub score: f32,
    /// COCO 17 keypoints, each [x, y, confidence].
    pub keypoints: [[f32; 3]; COCO_KEYPOINT_COUNT],
    /// Runtime face-array link for body-slot compilation; never persistent identity authority.
    #[serde(default)]
    pub face_index: Option<usize>,
    /// Confidence used to attenuate person-scoped body edits.
    pub reliability: f32,
}

pub struct PoseEstimator {
    session: Session,
}

pub fn compute_reliability(keypoints: &[[f32; 3]; COCO_KEYPOINT_COUNT]) -> f32 {
    let visible = COCO_IMPORTANT_KEYPOINTS
        .iter()
        .filter(|&&kp| keypoints[kp as usize][2] >= KEYPOINT_THRESHOLD)
        .count() as f32
        / COCO_IMPORTANT_KEYPOINTS.len() as f32;
    let confidence = COCO_IMPORTANT_KEYPOINTS
        .iter()
        .map(|&kp| keypoints[kp as usize][2])
        .sum::<f32>()
        / COCO_IMPORTANT_KEYPOINTS.len() as f32;
    (visible * 0.65 + confidence * 0.35).clamp(0.0, 1.0)
}

fn assign_stable_person_ids(poses: &mut [PoseInstance]) {
    poses.sort_by(|left, right| {
        let left_center = (left.bbox[0] + left.bbox[2]) * 0.5;
        let right_center = (right.bbox[0] + right.bbox[2]) * 0.5;
        left_center.total_cmp(&right_center).then_with(|| {
            let left_y = (left.bbox[1] + left.bbox[3]) * 0.5;
            let right_y = (right.bbox[1] + right.bbox[3]) * 0.5;
            left_y.total_cmp(&right_y)
        })
    });
    for (index, pose) in poses.iter_mut().enumerate() {
        pose.person_id = index as u8;
    }
}

pub fn associate_faces(faces: &mut [Face], poses: &mut [PoseInstance]) {
    for face in faces.iter_mut() {
        face.person_id = None;
    }
    for pose in poses.iter_mut() {
        pose.face_index = None;
    }

    let mut candidates = Vec::new();
    for (face_index, face) in faces.iter().enumerate() {
        let face_center = [
            (face.bbox[0] + face.bbox[2]) * 0.5,
            (face.bbox[1] + face.bbox[3]) * 0.5,
        ];
        for (pose_index, pose) in poses.iter().enumerate() {
            let width = (pose.bbox[2] - pose.bbox[0]).max(1.0);
            let height = (pose.bbox[3] - pose.bbox[1]).max(1.0);
            let expanded = [
                pose.bbox[0] - width * 0.12,
                pose.bbox[1] - height * 0.12,
                pose.bbox[2] + width * 0.12,
                pose.bbox[3] + height * 0.04,
            ];
            if face_center[0] < expanded[0]
                || face_center[0] > expanded[2]
                || face_center[1] < expanded[1]
                || face_center[1] > expanded[3]
            {
                continue;
            }
            let head = estimated_head(pose);
            let dx = (face_center[0] - head[0]) / (width * 0.28).max(1.0);
            let dy = (face_center[1] - head[1]) / (height * 0.20).max(1.0);
            let distance = (dx * dx + dy * dy).sqrt();
            let geometry = (1.0 - distance / 2.5).clamp(0.0, 1.0);
            if geometry <= 0.0 {
                continue;
            }
            let score = geometry * 0.65 + pose.score * 0.25 + face.score * 0.10;
            candidates.push((score, face_index, pose_index));
        }
    }
    candidates.sort_by(|left, right| right.0.total_cmp(&left.0));
    let mut face_used = vec![false; faces.len()];
    let mut pose_used = vec![false; poses.len()];
    for (_, face_index, pose_index) in candidates {
        if face_used[face_index] || pose_used[pose_index] {
            continue;
        }
        face_used[face_index] = true;
        pose_used[pose_index] = true;
        faces[face_index].person_id = Some(poses[pose_index].person_id);
        poses[pose_index].face_index = Some(face_index);
        poses[pose_index].reliability *= face_visibility_reliability(&poses[pose_index].keypoints);
    }
}

/// Drops low-confidence or tiny bokeh/bystander headless poses before semantic parsing
/// and body-shaping material generation. Face-matched poses are always kept; if all poses
/// fail the bystander heuristic, the single largest pose is retained.
pub fn filter_bystander_poses(
    faces: &mut [Face],
    poses: &mut Vec<PoseInstance>,
    img_w: u32,
    img_h: u32,
) {
    if poses.len() <= 1 {
        return;
    }
    let img_area = (img_w.max(1) as f32) * (img_h.max(1) as f32);
    let area_of = |p: &PoseInstance| {
        (p.bbox[2] - p.bbox[0]).max(0.0) * (p.bbox[3] - p.bbox[1]).max(0.0)
    };
    let max_area = poses.iter().map(area_of).fold(0.0f32, f32::max).max(1.0);
    let largest_idx = poses
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| area_of(a).total_cmp(&area_of(b)))
        .map(|(i, _)| i)
        .unwrap_or(0);

    let keep: Vec<bool> = poses
        .iter()
        .map(|pose| {
            if pose.face_index.is_some() {
                return true;
            }
            let visible_kps = pose.keypoints.iter().filter(|kp| kp[2] >= 0.30).count();
            let area = area_of(pose);
            let area_frac = area / img_area;
            pose.score >= 0.60
                && visible_kps >= 8
                && area_frac >= 0.02
                && (area / max_area) >= 0.15
        })
        .collect();

    let kept_any = keep.iter().any(|&k| k);
    let original_len = poses.len();
    let mut idx = 0usize;
    poses.retain(|_| {
        let ok = if kept_any { keep[idx] } else { idx == largest_idx };
        idx += 1;
        ok
    });
    if poses.len() != original_len {
        assign_stable_person_ids(poses);
        for face in faces.iter_mut() {
            face.person_id = None;
        }
        for pose in poses.iter() {
            if let Some(i) = pose.face_index {
                if let Some(face) = faces.get_mut(i) {
                    face.person_id = Some(pose.person_id);
                }
            }
        }
    }
}

/// Faces arrive in matched-first rank order. A matched pose shares its face's slot.
pub fn retain_primary_poses(faces: &mut Vec<Face>, poses: &mut Vec<PoseInstance>, max_persons: usize) {
    let limit = max_persons.min(MAX_PERSONS);
    faces.truncate(limit);
    let mut headless_slots = faces.len()..limit;
    let original_len = poses.len();
    poses.retain(|pose| match pose.face_index {
        Some(i) => i < faces.len(),
        None => headless_slots.next().is_some(),
    });
    if poses.len() != original_len {
        assign_stable_person_ids(poses);
        for pose in poses.iter() {
            if let Some(i) = pose.face_index {
                faces[i].person_id = Some(pose.person_id);
            }
        }
    }
    poses.sort_by_key(|pose| pose.face_index.unwrap_or(usize::MAX));
    debug_assert!(faces.len() + poses.iter().filter(|p| p.face_index.is_none()).count() <= limit);
}

fn estimated_head(pose: &PoseInstance) -> [f32; 2] {
    let mut sum = [0.0f32; 2];
    let mut weight = 0.0f32;
    for kp in COCO_HEAD_KEYPOINTS {
        let keypoint = pose.keypoints[kp as usize];
        if keypoint[2] >= KEYPOINT_THRESHOLD {
            sum[0] += keypoint[0] * keypoint[2];
            sum[1] += keypoint[1] * keypoint[2];
            weight += keypoint[2];
        }
    }
    if weight > 0.0 {
        return [sum[0] / weight, sum[1] / weight];
    }
    let left_shoulder = pose.keypoints[Coco17Keypoint::LeftShoulder as usize];
    let right_shoulder = pose.keypoints[Coco17Keypoint::RightShoulder as usize];
    let shoulder_x = (left_shoulder[0] + right_shoulder[0]) * 0.5;
    let shoulder_y = (left_shoulder[1] + right_shoulder[1]) * 0.5;
    [
        shoulder_x,
        shoulder_y - (pose.bbox[3] - pose.bbox[1]) * 0.16,
    ]
}

fn face_visibility_reliability(keypoints: &[[f32; 3]; COCO_KEYPOINT_COUNT]) -> f32 {
    let left = keypoints[Coco17Keypoint::LeftEye as usize][2]
        .max(keypoints[Coco17Keypoint::LeftEar as usize][2]);
    let right = keypoints[Coco17Keypoint::RightEye as usize][2]
        .max(keypoints[Coco17Keypoint::RightEar as usize][2]);
    let symmetry = left.min(right) / left.max(right).max(0.1);
    let head_visible = COCO_HEAD_KEYPOINTS
        .iter()
        .filter(|&&kp| keypoints[kp as usize][2] >= KEYPOINT_THRESHOLD)
        .count() as f32
        / COCO_HEAD_KEYPOINTS.len() as f32;
    (0.35 + symmetry * 0.35 + head_visible * 0.30).clamp(0.25, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_and_person_ids_are_stable_left_to_right() {
        let rows = [0.78, 0.5, 0.16, 0.62, 0.31, 0.5, 0.16, 0.62, 0.32, 0.5, 0.16, 0.62];
        let boxes = crate::person_detector::decode(&rows, &[0.80, 0.95, 0.85], (320, 160), 0.30);
        let mut poses: Vec<_> = boxes.iter().map(|p| pose(0, p.bbox, p.bbox[0])).collect();
        assign_stable_person_ids(&mut poses);
        assert_eq!(poses.len(), 2);
        assert!(poses[0].bbox[0] < poses[1].bbox[0]);
        assert_eq!(poses[0].person_id, 0);
        assert_eq!(poses[1].person_id, 1);
    }

    fn face(bbox: [f32; 4]) -> Face {
        Face {
            bbox,
            score: 0.95,
            kps: [[0.0; 2]; 5],
            landmarks: Vec::new(),
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
            skin_tone: [0.7, 0.5, 0.4],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    fn pose(person_id: u8, bbox: [f32; 4], head_x: f32) -> PoseInstance {
        let mut keypoints = [[0.0; 3]; 17];
        for index in 0..17 {
            keypoints[index] = [head_x, bbox[1] + 25.0 + index as f32, 0.9];
        }
        PoseInstance {
            person_id,
            instance_id: None,
            bbox,
            score: 0.9,
            keypoints,
            face_index: None,
            reliability: 1.0,
        }
    }

    #[test]
    fn face_pose_matching_is_one_to_one() {
        let mut faces = vec![
            face([20.0, 15.0, 50.0, 50.0]),
            face([150.0, 15.0, 180.0, 50.0]),
        ];
        let mut poses = vec![
            pose(0, [0.0, 0.0, 100.0, 220.0], 35.0),
            pose(1, [120.0, 0.0, 220.0, 220.0], 165.0),
        ];
        associate_faces(&mut faces, &mut poses);
        assert_eq!(faces[0].person_id, Some(0));
        assert_eq!(faces[1].person_id, Some(1));
        assert_eq!(poses[0].face_index, Some(0));
        assert_eq!(poses[1].face_index, Some(1));
    }

    #[test]
    fn face_pose_matching_handles_reverse_detector_order() {
        let mut faces = vec![
            face([150.0, 15.0, 180.0, 50.0]),
            face([20.0, 15.0, 50.0, 50.0]),
        ];
        let mut poses = vec![
            pose(0, [0.0, 0.0, 100.0, 220.0], 35.0),
            pose(1, [120.0, 0.0, 220.0, 220.0], 165.0),
        ];
        associate_faces(&mut faces, &mut poses);
        assert_eq!(faces[0].person_id, Some(1));
        assert_eq!(faces[1].person_id, Some(0));
        assert_eq!(poses[0].face_index, Some(1));
        assert_eq!(poses[1].face_index, Some(0));
    }

    #[test]
    fn side_face_visibility_reduces_reliability() {
        let mut frontal_faces = vec![face([20.0, 15.0, 50.0, 50.0])];
        let mut frontal = vec![pose(0, [0.0, 0.0, 100.0, 220.0], 35.0)];
        associate_faces(&mut frontal_faces, &mut frontal);
        let mut side_faces = vec![face([20.0, 15.0, 50.0, 50.0])];
        let mut side = vec![pose(0, [0.0, 0.0, 100.0, 220.0], 35.0)];
        side[0].keypoints[2][2] = 0.02;
        side[0].keypoints[4][2] = 0.02;
        associate_faces(&mut side_faces, &mut side);
        assert!(side[0].reliability < frontal[0].reliability * 0.85);
    }
}
