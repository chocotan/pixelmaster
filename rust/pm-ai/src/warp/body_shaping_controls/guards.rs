//! Fixed material protection guards: hand perimeter BFS sampler, canvas/ROI/face/person anchors.

use super::geom::{
    add, center, dot, face_points, fixed, in_canvas, kp, len, mix, mul, normal, sub, unit,
    COCO_KEYPOINT_COUNT, KP_LEFT_ELBOW, KP_LEFT_HIP, KP_LEFT_SHOULDER, KP_LEFT_WRIST, KP_NOSE,
    KP_RIGHT_ELBOW, KP_RIGHT_SHOULDER, KP_RIGHT_WRIST, P,
};
use super::materials::{
    rails, torso_axis, torso_section, Materials, Sample, LOCAL_CLASS_ARM_MAX, LOCAL_CLASS_LIMB_MIN,
    LOCAL_CLASS_UPPER_LIMB_MAX, SEMANTIC_WHOLE_PERSON,
};
use super::{ControlOwner, FeatureKey};
use crate::body_shaping_local_v1::LocalBodyShapingMask;
use crate::pose::PoseInstance;
use crate::warp::body_shaping_mesh::{MeshPoint, PointKind};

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
    // Never inject hard-pinned hand perimeter vertices into head/neck meshes: hands near the face
    // would tear the cheek against the moving head contour. Soft hand protection handles them cleanly.
    let mut guards = if matches!(feature, FeatureKey::LittleHead | FeatureKey::NeckLen) {
        Vec::new()
    } else {
        hands.to_vec()
    };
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
        if matches!(
            feature,
            FeatureKey::LittleHead
                | FeatureKey::NeckLen
                | FeatureKey::UpperBodyLen
                | FeatureKey::WaistLen
        ) && owner.face_index == Some(i)
        {
            continue;
        }
        if let Some(pts) = face_points(face, m.dims) {
            for &p in pts.iter().step_by(4) {
                guards.push(fixed(center(p)));
            }
            if feature == FeatureKey::SwanNeck && pts.len() == 194 {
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
                if unselected
                    || (owner.pose_index == Some(i)
                        && k >= KP_LEFT_HIP
                        && is_plausible_owner_lower_body_kp(m, owner, pose, p))
                {
                    guards.push(fixed(p));
                }
            }
        }
        if unselected && m.poses_valid {
            let other = ControlOwner { pose_index: Some(i), face_index: pose.face_index };
            let b = pose.bbox;
            for j in 1..8 {
                let y = b[1] + 0.5 + (b[3] - b[1]) * j as f32 / 8.0;
                for k in 1..8 {
                    let p = [b[0] + 0.5 + (b[2] - b[0]) * k as f32 / 8.0, y];
                    if m.scene_sample(other, p, SEMANTIC_WHOLE_PERSON) == Sample::Inside {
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
    if matches!(
        feature,
        FeatureKey::SlimWaist
            | FeatureKey::Hips
            | FeatureKey::ChestEnlarge
            | FeatureKey::ChestLift
            | FeatureKey::BodyFluency
            | FeatureKey::UpperBodyLen
            | FeatureKey::WaistLen
    ) {
        append_torso_arm_and_bg_guards(m, owner, points, lo, hi, &mut guards);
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

/// Reject anatomically impossible owner lower-body keypoints (`k >= KP_LEFT_HIP`) hallucinated
/// inside the owner's own head/face region or above the owner's chin/shoulder line, while
/// strictly preserving legitimate lower-body anchors, hand/arm occluders, and neighbor pins.
fn is_plausible_owner_lower_body_kp(
    m: &Materials<'_>,
    owner: ControlOwner,
    pose: &PoseInstance,
    p: P,
) -> bool {
    let mut head_center: Option<P> = None;

    if let Some(face) = owner
        .face_index
        .or(pose.face_index)
        .and_then(|fi| m.a.context.faces.get(fi))
    {
        let mut fx0 = face.bbox[0] + 0.5;
        let mut fy0 = face.bbox[1] + 0.5;
        let mut fx1 = face.bbox[2] + 0.5;
        let mut fy1 = face.bbox[3] + 0.5;
        let pts = face_points(face, m.dims);
        if let Some(pts) = pts {
            for &pt in pts {
                let c = center(pt);
                fx0 = fx0.min(c[0]);
                fy0 = fy0.min(c[1]);
                fx1 = fx1.max(c[0]);
                fy1 = fy1.max(c[1]);
            }
        }
        let fw = (fx1 - fx0).max(1.0);
        let fh = (fy1 - fy0).max(1.0);
        let pad_x = 0.15 * fw;
        let pad_y = 0.15 * fh;
        if p[0] >= fx0 - pad_x
            && p[0] <= fx1 + pad_x
            && p[1] >= fy0 - pad_y
            && p[1] <= fy1 + pad_y
        {
            return false;
        }
        let hc = [0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)];
        head_center = Some(hc);
        if let Some(eye_axis) = unit(sub(center(face.kps[1]), center(face.kps[0]))) {
            let mut down = normal(eye_axis);
            let eye_mid = mix(center(face.kps[0]), center(face.kps[1]), 0.5);
            let mouth_mid = mix(center(face.kps[3]), center(face.kps[4]), 0.5);
            if dot(sub(mouth_mid, eye_mid), down) < 0.0 {
                down = mul(down, -1.0);
            }
            let chin_proj = if let Some(pts) = pts {
                pts.iter()
                    .map(|&pt| dot(sub(center(pt), hc), down))
                    .fold(f32::NEG_INFINITY, f32::max)
            } else {
                0.5 * fh
            };
            if dot(sub(p, hc), down) <= chin_proj {
                return false;
            }
        }
    }

    let sh_ref = match (kp(pose, KP_LEFT_SHOULDER), kp(pose, KP_RIGHT_SHOULDER)) {
        (Some(l), Some(r)) => Some((mix(l, r, 0.5), Some(sub(r, l)))),
        (Some(s), None) | (None, Some(s)) => Some((s, None)),
        (None, None) => None,
    };
    if let Some((sh_mid, sh_vec)) = sh_ref {
        let hc = head_center.or_else(|| kp(pose, KP_NOSE));
        let down = hc.and_then(|c| unit(sub(sh_mid, c))).or_else(|| {
            sh_vec.and_then(unit).map(|lat| {
                let d = normal(lat);
                if d[1] < 0.0 {
                    mul(d, -1.0)
                } else {
                    d
                }
            })
        });
        if let Some(down) = down {
            if dot(sub(p, sh_mid), down) <= 0.0 {
                return false;
            }
        }
    }

    true
}

/// Bounded arm (`classes 1..=6` + elbow/wrist keypoints) and foreground-halo background `Fixed`
/// guards for torso width features so Delaunay triangles cannot bridge across hanging arms or
/// bend far background walls/doorframes.
fn append_torso_arm_and_bg_guards(
    m: &Materials<'_>,
    owner: ControlOwner,
    points: &[MeshPoint],
    lo: P,
    hi: P,
    guards: &mut Vec<MeshPoint>,
) {
    let min_dim = m.dims[0].min(m.dims[1]);
    let min_clear = (0.015 * min_dim).max(m.step * 5.0);
    let bg_halo = (0.024 * min_dim).clamp(m.step * 8.0, m.step * 26.0);
    let var_pts: Vec<P> = points
        .iter()
        .filter(|pt| pt.point_kind == PointKind::Variable)
        .map(|pt| pt.position)
        .collect();
    let clear_of_vars = |p: P, thresh: f32| {
        var_pts.iter().all(|&v| len(sub(p, v)) >= thresh)
    };

    // Pin owner elbows & wrists whenever safely clear of active variable waist/chest nodes.
    if let Some(pi) = owner.pose_index {
        if let Some(pose) = m.a.context.poses.get(pi) {
            for k in [KP_LEFT_ELBOW, KP_RIGHT_ELBOW, KP_LEFT_WRIST, KP_RIGHT_WRIST] {
                if let Some(p) = kp(pose, k) {
                    if clear_of_vars(p, min_clear) {
                        guards.push(fixed(p));
                    }
                }
            }
        }
    }

    let local_mask_pose = owner.pose_index.filter(|&i| m.masks[i].is_some());
    // Per-slice outward Fixed halo anchors for each active variable torso endpoint: stops waist/hip
    // triangles from bridging across touching sleeves or pulling background walls.
    for pt in points.iter().filter(|pt| pt.point_kind == PointKind::Variable) {
        let inward = sub(pt.move_to, pt.position);
        let Some(in_u) = unit(inward) else { continue };
        // Variable points on SlimWaist move inward; march outward along -in_u.
        let outward = [-in_u[0], -in_u[1]];
        let p = pt.position;
        if let Some(pi) = local_mask_pose {
            let probe = add(p, mul(outward, m.step * 2.0));
            if matches!(
                m.class(pi, probe),
                Some(LOCAL_CLASS_LIMB_MIN..=LOCAL_CLASS_ARM_MAX)
            ) {
                let max_march = bg_halo * 2.5;
                let mut dist = m.step * 2.0;
                let mut arm_th = m.step * 6.0;
                while dist <= max_march {
                    let q = add(p, mul(outward, dist));
                    if matches!(
                        m.class(pi, q),
                        Some(LOCAL_CLASS_LIMB_MIN..=LOCAL_CLASS_UPPER_LIMB_MAX)
                    ) {
                        arm_th = dist;
                    } else if dist > m.step * 4.0 {
                        break;
                    }
                    dist += m.step * 1.5;
                }
                for anchor_d in [(0.45 * arm_th).max(m.step * 6.0), arm_th] {
                    let q = add(p, mul(outward, anchor_d));
                    if in_canvas(q, m.dims) && clear_of_vars(q, min_clear) {
                        guards.push(fixed(q));
                    }
                }
                continue;
            }
        }
        let mut gap = bg_halo;
        if let Some(pi) = local_mask_pose {
            let mut dist = m.step * 2.0;
            while dist < bg_halo {
                let q = add(p, mul(outward, dist));
                if matches!(
                    m.class(pi, q),
                    Some(LOCAL_CLASS_LIMB_MIN..=LOCAL_CLASS_UPPER_LIMB_MAX)
                ) {
                    gap = dist;
                    break;
                }
                dist += m.step * 1.5;
            }
        }
        let anchor_d = if gap >= m.step * 4.0 {
            (gap * 0.88).min(bg_halo)
        } else {
            bg_halo
        };
        let q = add(p, mul(outward, anchor_d));
        if in_canvas(q, m.dims) && clear_of_vars(q, min_clear) {
            guards.push(fixed(q));
        }
    }

    // Bounded 16x16 coarse lattice inside the local ROI [lo..hi] pinning arm/hand pixels and
    // pure background pixels outside the foreground halo.
    const GRID: usize = 16;
    for gy in 0..=GRID {
        let ty = gy as f32 / GRID as f32;
        let y = lo[1] + (hi[1] - lo[1]) * ty;
        for gx in 0..=GRID {
            let tx = gx as f32 / GRID as f32;
            let p = [lo[0] + (hi[0] - lo[0]) * tx, y];
            if !in_canvas(p, m.dims) || !clear_of_vars(p, min_clear) {
                continue;
            }
            let is_arm_or_hand = local_mask_pose.is_some_and(|pi| {
                matches!(
                    m.class(pi, p),
                    Some(LOCAL_CLASS_LIMB_MIN..=LOCAL_CLASS_UPPER_LIMB_MAX)
                )
            });
            if is_arm_or_hand {
                guards.push(fixed(p));
                continue;
            }
            if m.bank.is_some()
                && clear_of_vars(p, bg_halo)
                && m.scene_sample(owner, p, SEMANTIC_WHOLE_PERSON) == Sample::Outside
            {
                guards.push(fixed(p));
            }
        }
    }

    // Bounded arm silhouette edge samples from local mask classes 1..=4 (labels 10, 20, 30, 40).
    if let Some(mask) = local_mask_pose.and_then(|pi| m.masks[pi]) {
        let mw = mask.width as usize;
        let mh = mask.height as usize;
        let mut arm_edges = Vec::new();
        for y in 0..mh {
            let row = y * mw;
            for x in 0..mw {
                let lbl = mask.encoded_labels[row + x];
                if !matches!(lbl, 10 | 20 | 30 | 40) {
                    continue;
                }
                let exposed = x == 0
                    || x + 1 == mw
                    || y == 0
                    || y + 1 == mh
                    || mask.encoded_labels[row + x - 1] != lbl
                    || mask.encoded_labels[row + x + 1] != lbl
                    || mask.encoded_labels[row - mw + x] != lbl
                    || mask.encoded_labels[row + mw + x] != lbl;
                if exposed {
                    let p = add(
                        mask.roi_origin,
                        [
                            (x as f32 + 0.5) * mask.source_from_mask[0],
                            (y as f32 + 0.5) * mask.source_from_mask[1],
                        ],
                    );
                    if in_canvas(p, m.dims) && clear_of_vars(p, min_clear) {
                        arm_edges.push(p);
                    }
                }
            }
        }
        const MAX_ARM_EDGE_SAMPLES: usize = 64;
        let stride = (arm_edges.len() / MAX_ARM_EDGE_SAMPLES).max(1);
        for p in arm_edges.into_iter().step_by(stride).take(MAX_ARM_EDGE_SAMPLES) {
            guards.push(fixed(p));
        }
    }
}
