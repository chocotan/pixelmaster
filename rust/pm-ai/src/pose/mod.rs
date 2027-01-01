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
        // Reset reliability from base keypoints so repeated calls (e.g. after pose_head_rescue)
        // stay idempotent instead of squaring `face_visibility_reliability`.
        if pose.keypoints.iter().any(|kp| kp[2] > 0.0) {
            pose.reliability = compute_reliability(&pose.keypoints);
        }
    }
    if faces.is_empty() || poses.is_empty() {
        return;
    }

    let mut affinities = vec![vec![None; poses.len()]; faces.len()];
    for (face_index, face) in faces.iter().enumerate() {
        for (pose_index, pose) in poses.iter().enumerate() {
            affinities[face_index][pose_index] = face_pose_affinity(face, pose);
        }
    }

    for (face_index, pose_index) in solve_max_weight_bipartite(&affinities) {
        faces[face_index].person_id = Some(poses[pose_index].person_id);
        poses[pose_index].face_index = Some(face_index);
        poses[pose_index].reliability *= face_visibility_reliability(&poses[pose_index].keypoints);
    }
}

fn face_pose_affinity(face: &Face, pose: &PoseInstance) -> Option<f32> {
    let width = (pose.bbox[2] - pose.bbox[0]).max(1.0);
    let height = (pose.bbox[3] - pose.bbox[1]).max(1.0);
    let face_center = [
        (face.bbox[0] + face.bbox[2]) * 0.5,
        (face.bbox[1] + face.bbox[3]) * 0.5,
    ];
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
        return None;
    }

    let face_w = (face.bbox[2] - face.bbox[0]).max(1.0);
    let face_h = (face.bbox[3] - face.bbox[1]).max(1.0);
    let face_scale = face_w.max(face_h);
    let (head, has_direct_head_kps) = estimated_head(pose);

    // Normalize direct head-keypoint distance by face scale (not raw body width) so wide
    // ballgowns or bloated composite detector boxes cannot inflate their matching radius or
    // outscore a tighter individual detection with identical head keypoints.
    let (scale_x, scale_y) = if has_direct_head_kps {
        ((face_w * 1.15).max(8.0), (face_h * 1.15).max(8.0))
    } else {
        (
            (face_w * 1.5).max(width * 0.22).max(8.0),
            (face_h * 1.5).max(height * 0.18).max(8.0),
        )
    };
    let dx = (face_center[0] - head[0]) / scale_x;
    let dy = (face_center[1] - head[1]) / scale_y;
    let distance = dx.hypot(dy);
    let head_dist_score = (1.0 - distance / 2.6).clamp(0.0, 1.0);
    if head_dist_score <= 0.0 {
        return None;
    }

    let geo = if has_direct_head_kps {
        // Multi-cue head-keypoint-in-face coverage & eye-center alignment (PixCake SplitMask_hp cue).
        let (inside_head, vis_head) = head_coverage(face, pose);
        let head_in_face_cov = if vis_head > 0 {
            inside_head as f32 / vis_head as f32
        } else {
            0.0
        };

        let eye_score = face_pose_eye_score(face, pose, face_scale).unwrap_or(head_dist_score);
        0.55 * head_dist_score + 0.30 * head_in_face_cov + 0.15 * eye_score
    } else {
        head_dist_score
    };

    // Penalize boxes where the face falls into the lower half of another person's body
    // (`rel_y > 0.40`), without penalizing tight upper-body crops vs taller full-body wrappers.
    let rel_y = ((face_center[1] - pose.bbox[1]) / height).clamp(0.0, 1.0);
    let upper_bonus = (1.0 - ((rel_y - 0.40).max(0.0) / 0.55)).clamp(0.0, 1.0);
    let score = geo * 0.65
        + pose.score.clamp(0.0, 1.0) * 0.22
        + face.score.clamp(0.0, 1.0) * 0.08
        + upper_bonus * 0.05;
    (score > 0.0).then_some(score)
}

fn face_pose_eye_score(face: &Face, pose: &PoseInstance, face_scale: f32) -> Option<f32> {
    let fl = face.kps[0];
    let fr = face.kps[1];
    let in_face = |pt: [f32; 2]| {
        pt[0] >= face.bbox[0]
            && pt[0] <= face.bbox[2]
            && pt[1] >= face.bbox[1]
            && pt[1] <= face.bbox[3]
            && (pt[0] != 0.0 || pt[1] != 0.0)
    };
    if !in_face(fl) || !in_face(fr) {
        return None;
    }
    let pl = pose.keypoints[Coco17Keypoint::LeftEye as usize];
    let pr = pose.keypoints[Coco17Keypoint::RightEye as usize];
    if pl[2] < KEYPOINT_THRESHOLD || pr[2] < KEYPOINT_THRESHOLD {
        return None;
    }
    let f_eye = [(fl[0] + fr[0]) * 0.5, (fl[1] + fr[1]) * 0.5];
    let p_eye = [(pl[0] + pr[0]) * 0.5, (pl[1] + pr[1]) * 0.5];
    let dist = (f_eye[0] - p_eye[0]).hypot(f_eye[1] - p_eye[1]);
    Some((1.0 - dist / (1.5 * face_scale).max(1.0)).clamp(0.0, 1.0))
}

/// Exact globally optimal maximum-weight 1-to-1 bipartite matching (Kuhn-Munkres / Jonker-Volgenant).
/// Invalid (`None`) edges carry zero gain and are never selected.
fn solve_max_weight_bipartite(scores: &[Vec<Option<f32>>]) -> Vec<(usize, usize)> {
    let rows = scores.len();
    let cols = scores.first().map_or(0, Vec::len);
    if rows == 0 || cols == 0 {
        return Vec::new();
    }
    const SCALE: f64 = 1_000_000.0;
    let n = rows.max(cols);
    // Minimize negative scaled weights (`<= 0`); invalid/dummy entries have cost `0`.
    let cost = |r: usize, c: usize| -> i64 {
        if r < rows && c < cols {
            scores[r][c]
                .filter(|s| s.is_finite() && *s > 0.0)
                .map_or(0, |s| -((s as f64 * SCALE).round() as i64).max(1))
        } else {
            0
        }
    };

    let mut u = vec![0i64; n + 1];
    let mut v = vec![0i64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![i64::MAX / 4; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = i64::MAX / 4;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost(i0 - 1, j - 1) - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut matches = Vec::new();
    for j in 1..=cols {
        let i = p[j];
        if i >= 1 && i <= rows && scores[i - 1][j - 1].is_some_and(|s| s > 0.0) {
            matches.push((i - 1, j - 1));
        }
    }
    matches.sort_unstable();
    matches
}

fn head_coverage(face: &Face, pose: &PoseInstance) -> (u32, u32) {
    let [l, t, r, b] = face.bbox;
    let pad = (r - l).max(b - t).max(1.0) * 0.20;
    let (mut inside, mut visible) = (0, 0);
    for kp in COCO_HEAD_KEYPOINTS {
        let [x, y, confidence] = pose.keypoints[kp as usize];
        if confidence >= KEYPOINT_THRESHOLD {
            visible += 1;
            if (l - pad..=r + pad).contains(&x) && (t - pad..=b + pad).contains(&y) {
                inside += 1;
            }
        }
    }
    (inside, visible)
}

/// A synthetic crop can rediscover the main subject when a decoration was
/// mistaken for a face. Confirm this conflict before any owner slots are built.
/// Missing evidence, a shallow profile or a low detector score alone never
/// discard a face.
pub(crate) fn verify_synthetic_heads(
    faces: &mut Vec<Face>,
    poses: &mut Vec<PoseInstance>,
    boxes: &[crate::person_detector::PersonBox],
    mut infer: impl FnMut(&Face) -> anyhow::Result<Vec<Face>>,
) -> anyhow::Result<()> {
    use crate::person_detector::DetectionSource;
    let mut rejected = vec![false; faces.len()];
    for pose in poses.iter() {
        let Some(index) = pose.face_index else { continue };
        let face = &faces[index];
        if !boxes.iter().any(|b| {
            b.source == DetectionSource::FaceSynthesis && b.bbox == pose.bbox && b.score == face.score
        }) || head_coverage(face, pose).0 != 0 {
            continue;
        }
        let contradicts = poses.iter().any(|other| {
            let Some(j) = other.face_index else { return false };
            j != index && faces[j].score > face.score
                && head_coverage(&faces[j], pose).0 >= 3
                && head_coverage(&faces[j], other).0 >= 3
                && is_duplicate_skeleton(pose, other)
        });
        if contradicts && infer(face)?.first().is_some_and(unsubstantiated_fit) {
            rejected[index] = true;
        }
    }
    if rejected.iter().any(|&drop| drop) {
        poses.retain(|p| !p.face_index.is_some_and(|i| rejected[i]));
        let mut keep = rejected.into_iter();
        faces.retain(|_| !keep.next().unwrap());
        assign_stable_person_ids(poses);
        associate_faces(faces, poses);
    }
    Ok(())
}

fn unsubstantiated_fit(face: &Face) -> bool {
    use crate::anatomy::lm194;
    let (Some(points), Some(vis)) = (&face.landmarks_194, &face.visibility_142) else {
        return false;
    };
    if !face.valid_visibility_142() || vis.iter().any(|&v| v >= 0.20)
        || face.kps.contains(&[0.0; 2])
    {
        return false;
    }
    let [l, t, r, b] = face.bbox;
    let tolerance = (r - l).max(b - t).max(1.0) * 0.20;
    let anchors = [lm194::LEFT_PUPIL, lm194::RIGHT_PUPIL, lm194::NOSE_TIP,
        lm194::MOUTH_LEFT_CORNER, lm194::MOUTH_RIGHT_CORNER];
    anchors.into_iter().zip(face.kps).filter(|&(i, p)| {
        (points[i][0] - p[0]).hypot(points[i][1] - p[1]) > tolerance
    }).count() >= 3
}

/// Suppresses duplicate top-down poses whose predicted skeletons collapsed onto the same person
/// (e.g., upper-half vs full-body overlapping detector boxes whose IoU fell below NMS 0.65).
/// Face-matched poses always beat headless duplicates; two poses matched to distinct faces are
/// never merged.
pub fn deduplicate_overlapping_poses(faces: &mut [Face], poses: &mut Vec<PoseInstance>) {
    if poses.len() <= 1 {
        return;
    }
    let area_of = |p: &PoseInstance| {
        (p.bbox[2] - p.bbox[0]).max(0.0) * (p.bbox[3] - p.bbox[1]).max(0.0)
    };
    let vis_count = |p: &PoseInstance| p.keypoints.iter().filter(|kp| kp[2] >= 0.30).count();

    let mut dropped = vec![false; poses.len()];
    for i in 0..poses.len() {
        if dropped[i] {
            continue;
        }
        for j in (i + 1)..poses.len() {
            if dropped[j] {
                continue;
            }
            // Never merge two poses matched to distinct faces.
            if poses[i].face_index.is_some() && poses[j].face_index.is_some() {
                continue;
            }
            if !is_duplicate_skeleton(&poses[i], &poses[j]) {
                continue;
            }
            let drop_i = match (poses[i].face_index.is_some(), poses[j].face_index.is_some()) {
                (true, false) => false,
                (false, true) => true,
                _ => {
                    let key = |p: &PoseInstance| (vis_count(p), p.score.to_bits(), area_of(p).to_bits());
                    // Prefer more visible keypoints, then higher score, then larger full-body area.
                    let vi = vis_count(&poses[i]);
                    let vj = vis_count(&poses[j]);
                    if vi != vj {
                        vi < vj
                    } else if (poses[i].score - poses[j].score).abs() > 0.05 {
                        poses[i].score < poses[j].score
                    } else if (area_of(&poses[i]) - area_of(&poses[j])).abs() > 1.0 {
                        area_of(&poses[i]) < area_of(&poses[j])
                    } else {
                        key(&poses[i]) < key(&poses[j])
                    }
                }
            };
            if drop_i {
                dropped[i] = true;
                break;
            } else {
                dropped[j] = true;
            }
        }
    }

    if dropped.iter().any(|&d| d) {
        let mut idx = 0usize;
        poses.retain(|_| {
            let keep = !dropped[idx];
            idx += 1;
            keep
        });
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

fn is_duplicate_skeleton(a: &PoseInstance, b: &PoseInstance) -> bool {
    let wa = (a.bbox[2] - a.bbox[0]).max(1.0);
    let wb = (b.bbox[2] - b.bbox[0]).max(1.0);
    let ha = (a.bbox[3] - a.bbox[1]).max(1.0);
    let hb = (b.bbox[3] - b.bbox[1]).max(1.0);
    let scale = wa.min(wb).max(0.35 * ha.min(hb)).max(1.0);

    // Guard hugging couples: if both poses see distinct noses far apart, they are two people.
    let na = a.keypoints[Coco17Keypoint::Nose as usize];
    let nb = b.keypoints[Coco17Keypoint::Nose as usize];
    if na[2] >= 0.35 && nb[2] >= 0.35 {
        let nose_dist = (na[0] - nb[0]).hypot(na[1] - nb[1]);
        if nose_dist > 0.20 * scale {
            return false;
        }
    }

    let mut dists = Vec::with_capacity(COCO_KEYPOINT_COUNT);
    for (ka, kb) in a.keypoints.iter().zip(b.keypoints.iter()) {
        if ka[2] >= 0.30 && kb[2] >= 0.30 {
            dists.push((ka[0] - kb[0]).hypot(ka[1] - kb[1]));
        }
    }
    if dists.len() < 6 {
        return false;
    }
    dists.sort_by(f32::total_cmp);
    let median = dists[dists.len() / 2];
    median < 0.10 * scale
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
    deduplicate_overlapping_poses(faces, poses);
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

fn estimated_head(pose: &PoseInstance) -> ([f32; 2], bool) {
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
        return ([sum[0] / weight, sum[1] / weight], true);
    }
    let height = (pose.bbox[3] - pose.bbox[1]).max(1.0);
    let left_shoulder = pose.keypoints[Coco17Keypoint::LeftShoulder as usize];
    let right_shoulder = pose.keypoints[Coco17Keypoint::RightShoulder as usize];
    let mut shoulder_sum = [0.0f32; 2];
    let mut shoulder_weight = 0.0f32;
    for shoulder in [left_shoulder, right_shoulder] {
        if shoulder[2] >= KEYPOINT_THRESHOLD {
            shoulder_sum[0] += shoulder[0] * shoulder[2];
            shoulder_sum[1] += shoulder[1] * shoulder[2];
            shoulder_weight += shoulder[2];
        }
    }
    if shoulder_weight > 0.0 {
        return (
            [
                shoulder_sum[0] / shoulder_weight,
                shoulder_sum[1] / shoulder_weight - height * 0.16,
            ],
            false,
        );
    }
    (
        [
            (pose.bbox[0] + pose.bbox[2]) * 0.5,
            pose.bbox[1] + height * 0.14,
        ],
        false,
    )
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

    #[test]
    fn associate_faces_is_idempotent_on_reliability() {
        let mut faces = vec![face([20.0, 15.0, 50.0, 50.0])];
        let mut poses = vec![pose(0, [0.0, 0.0, 100.0, 220.0], 35.0)];
        poses[0].keypoints[2][2] = 0.02;
        poses[0].keypoints[4][2] = 0.02;
        associate_faces(&mut faces, &mut poses);
        let first = poses[0].reliability;
        associate_faces(&mut faces, &mut poses);
        assert!((poses[0].reliability - first).abs() < 1e-6);
    }

    #[test]
    fn estimated_head_ignores_low_confidence_shoulders_and_uses_bbox_upper_center() {
        let mut p = pose(0, [200.0, 100.0, 400.0, 600.0], 300.0);
        for kp in &mut p.keypoints {
            *kp = [0.0, 0.0, 0.01];
        }
        let (head, direct) = estimated_head(&p);
        assert!(!direct);
        assert!((head[0] - 300.0).abs() < 1e-3);
        assert!((head[1] - 170.0).abs() < 1e-3);
    }

    #[test]
    fn tighter_higher_score_box_beats_bloated_composite_box_with_identical_head() {
        // Reproduces DSC04626: B2 (tight, score 0.49) vs B3 (bloated 2.4x composite, score 0.45)
        // with identical head keypoints inside F2.
        let mut faces = vec![face([760.0, 580.0, 860.0, 700.0])];
        let mut bloated = pose(0, [370.0, 436.0, 1172.0, 1677.0], 810.0);
        bloated.score = 0.45;
        for kp in COCO_HEAD_KEYPOINTS {
            bloated.keypoints[kp as usize] = [810.0, 630.0, 0.8];
        }
        let mut tight = pose(1, [556.0, 432.0, 1145.0, 1130.0], 810.0);
        tight.score = 0.49;
        for kp in COCO_HEAD_KEYPOINTS {
            tight.keypoints[kp as usize] = [810.0, 630.0, 0.8];
        }
        let mut poses = vec![bloated, tight];
        associate_faces(&mut faces, &mut poses);
        assert_eq!(faces[0].person_id, Some(1));
        assert_eq!(poses[1].face_index, Some(0));
        assert_eq!(poses[0].face_index, None);
    }

    #[test]
    fn deduplicate_overlapping_poses_drops_headless_duplicate_but_keeps_hugging_pair() {
        let mut faces = vec![face([418.0, 837.0, 505.0, 937.0])];
        let mut full_body = pose(0, [250.0, 739.0, 709.0, 1724.0], 450.0);
        full_body.score = 0.80;
        let mut half_dup = full_body.clone();
        half_dup.person_id = 1;
        half_dup.bbox = [254.0, 739.0, 708.0, 1243.0];
        half_dup.score = 0.53;
        for kp in &mut half_dup.keypoints {
            kp[0] += 4.0;
            kp[1] += 3.0;
        }
        let mut neighbor = pose(2, [530.0, 826.0, 939.0, 1725.0], 775.0);
        neighbor.score = 0.79;
        let mut poses = vec![full_body, half_dup, neighbor];
        associate_faces(&mut faces, &mut poses);
        assert_eq!(poses.len(), 3);
        deduplicate_overlapping_poses(&mut faces, &mut poses);
        assert_eq!(poses.len(), 2);
        assert_eq!(faces[0].person_id, Some(0));
        assert_eq!(poses[0].face_index, Some(0));
        assert_eq!(poses[1].face_index, None);
    }
}
