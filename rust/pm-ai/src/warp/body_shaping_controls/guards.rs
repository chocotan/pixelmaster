//! Fixed material protection guards: hand perimeter BFS sampler, canvas/ROI/face/person anchors.

use super::geom::{
    add, center, face_points, fixed, in_canvas, kp, len, mix, normal, sub, COCO_KEYPOINT_COUNT,
    KP_LEFT_HIP, P,
};
use super::materials::{
    rails, torso_axis, torso_section, Materials, SEMANTIC_THRESHOLD, SEMANTIC_WHOLE_PERSON,
};
use super::{ControlOwner, FeatureKey};
use crate::body_shaping_local_v1::LocalBodyShapingMask;
use crate::warp::body_shaping_mesh::MeshPoint;

/// Encoded labels for local mask hand class IDs 5 and 6 (`class_id * 10`).
const HAND_ENCODED_LABELS: [u8; 2] = [50, 60];
const MAX_HAND_EDGE_SAMPLES: usize = 106;

pub(super) fn hand_guards(mask: &LocalBodyShapingMask) -> Vec<MeshPoint> {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let mut guards = Vec::new();
    for label in HAND_ENCODED_LABELS {
        let mut visited = vec![false; w * h];
        let mut largest = Vec::new();
        for seed in 0..w * h {
            if visited[seed] || mask.encoded_labels[seed] != label {
                continue;
            }
            visited[seed] = true;
            let mut component = vec![seed];
            let mut cursor = 0;
            while cursor < component.len() {
                let i = component[cursor];
                cursor += 1;
                let (x, y) = (i % w, i / w);
                for next in [
                    x.checked_sub(1).map(|x| y * w + x),
                    (x + 1 < w).then_some(y * w + x + 1),
                    y.checked_sub(1).map(|y| y * w + x),
                    (y + 1 < h).then_some((y + 1) * w + x),
                ]
                .into_iter()
                .flatten()
                {
                    if !visited[next] && mask.encoded_labels[next] == label {
                        visited[next] = true;
                        component.push(next);
                    }
                }
            }
            if component.len() > largest.len() {
                largest = component;
            }
        }
        let mut edges = Vec::new();
        for i in largest {
            let (x, y) = (i % w, i / w);
            for (exposed, p, length) in [
                (
                    x == 0 || mask.encoded_labels[i - 1] != label,
                    [x as f32, y as f32 + 0.5],
                    mask.source_from_mask[1],
                ),
                (
                    x + 1 == w || mask.encoded_labels[i + 1] != label,
                    [x as f32 + 1.0, y as f32 + 0.5],
                    mask.source_from_mask[1],
                ),
                (
                    y == 0 || mask.encoded_labels[i - w] != label,
                    [x as f32 + 0.5, y as f32],
                    mask.source_from_mask[0],
                ),
                (
                    y + 1 == h || mask.encoded_labels[i + w] != label,
                    [x as f32 + 0.5, y as f32 + 1.0],
                    mask.source_from_mask[0],
                ),
            ] {
                if exposed {
                    edges.push((p, length));
                }
            }
        }
        let total: f32 = edges.iter().map(|e| e.1).sum();
        let count = edges.len().min(MAX_HAND_EDGE_SAMPLES);
        let mut cursor = 0;
        let mut accumulated = 0.0;
        for j in 0..count {
            let target = total * (j as f32 + 0.5) / count as f32;
            while cursor + 1 < edges.len() && accumulated + edges[cursor].1 < target {
                accumulated += edges[cursor].1;
                cursor += 1;
            }
            let p = edges[cursor].0;
            guards.push(fixed(add(
                mask.roi_origin,
                [
                    p[0] * mask.source_from_mask[0],
                    p[1] * mask.source_from_mask[1],
                ],
            )));
        }
    }
    guards
}

pub(super) fn protection(
    m: &Materials<'_>,
    owner: ControlOwner,
    feature: FeatureKey,
    points: &[MeshPoint],
    hands: &[MeshPoint],
    active: Option<usize>,
) -> (Vec<MeshPoint>, Vec<P>) {
    let mut guards = hands.to_vec();
    let mut canvas_anchors = Vec::new();
    let [w, h] = m.dims;
    for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
        for p in [[w * t, 0.0], [w * t, h], [0.0, h * t], [w, h * t]] {
            guards.push(fixed(p));
            canvas_anchors.push(p);
        }
    }
    let mut lo = [w, h];
    let mut hi = [0.0_f32, 0.0_f32];
    for point in points {
        for d in 0..2 {
            lo[d] = lo[d].min(point.position[d]);
            hi[d] = hi[d].max(point.position[d]);
        }
    }
    let margin = len(sub(hi, lo)) * 0.25 + m.step * 2.0;
    lo = [(lo[0] - margin).max(0.0), (lo[1] - margin).max(0.0)];
    hi = [(hi[0] + margin).min(w), (hi[1] + margin).min(h)];
    for t in [0.0, 0.25, 0.5, 0.75, 1.0] {
        for p in [
            [lo[0] + (hi[0] - lo[0]) * t, lo[1]],
            [lo[0] + (hi[0] - lo[0]) * t, hi[1]],
            [lo[0], lo[1] + (hi[1] - lo[1]) * t],
            [hi[0], lo[1] + (hi[1] - lo[1]) * t],
        ] {
            guards.push(fixed(p));
            if p[0] == 0.0 || p[0] == w || p[1] == 0.0 || p[1] == h {
                canvas_anchors.push(p);
            }
        }
    }
    for (i, face) in m.a.context.faces.iter().enumerate() {
        if feature == FeatureKey::LittleHead && owner.face_index == Some(i) {
            continue;
        }
        if let Some(pts) = face_points(face, m.dims) {
            for &p in pts.iter().step_by(4) {
                guards.push(fixed(center(p)));
            }
            if matches!(feature, FeatureKey::NeckLen | FeatureKey::SwanNeck) && pts.len() == 194 {
                for &p in pts[109..142].iter().step_by(2) {
                    guards.push(fixed(center(p)));
                }
            }
        }
    }
    for (i, pose) in m.a.context.poses.iter().enumerate() {
        let unselected = active.is_some_and(|face| pose.face_index != Some(face));
        for k in 0..COCO_KEYPOINT_COUNT {
            if let Some(p) = kp(pose, k) {
                if unselected || (owner.pose_index == Some(i) && k >= KP_LEFT_HIP) {
                    guards.push(fixed(p));
                }
            }
        }
        if unselected && m.poses_valid {
            let b = pose.bbox;
            for j in 1..8 {
                let y = b[1] + 0.5 + (b[3] - b[1]) * j as f32 / 8.0;
                for k in 1..8 {
                    let p = [b[0] + 0.5 + (b[2] - b[0]) * k as f32 / 8.0, y];
                    if m.owner(p) == Some(i)
                        && m.semantic(p, SEMANTIC_WHOLE_PERSON)
                            .is_some_and(|v| v >= SEMANTIC_THRESHOLD)
                    {
                        guards.push(fixed(p));
                    }
                }
            }
        }
    }
    if matches!(
        feature,
        FeatureKey::SlimArm | FeatureKey::Thigh | FeatureKey::Calf
    ) {
        if let Ok((s, h, down)) = torso_axis(m, owner) {
            for t in [0.0, 0.30, 0.60, 0.80, 1.0] {
                if let Ok(sec) =
                    torso_section(m, owner, mix(s, h, t), normal(down), true, t >= 0.75)
                {
                    rails(&mut guards, sec);
                }
            }
        }
    }
    guards.retain(|p| in_canvas(p.position, m.dims));
    guards.sort_by(|a, b| {
        a.position[0]
            .total_cmp(&b.position[0])
            .then(a.position[1].total_cmp(&b.position[1]))
    });
    guards.dedup_by(|a, b| a.position == b.position);
    (guards, canvas_anchors)
}
