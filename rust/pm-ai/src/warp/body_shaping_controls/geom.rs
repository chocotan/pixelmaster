//! Pure 2D geometry helpers, COCO-17 pose/limb constants, validators, and mesh point constructors.

use crate::warp::body_shaping_mesh::{MeshPoint, PointKind};
use crate::{pose::PoseInstance, Face};

pub(super) type P = [f32; 2];
pub(super) type BuildResult = Result<Vec<MeshPoint>, &'static str>;

const RELIABLE: f32 = 0.35;
pub(super) const MAX_OWNERS: usize = 64;

pub(super) const COCO_KEYPOINT_COUNT: usize = 17;
pub(super) const KP_NOSE: usize = 0;
pub(super) const KP_LEFT_SHOULDER: usize = 5;
pub(super) const KP_RIGHT_SHOULDER: usize = 6;
pub(super) const KP_LEFT_ELBOW: usize = 7;
pub(super) const KP_RIGHT_ELBOW: usize = 8;
pub(super) const KP_LEFT_WRIST: usize = 9;
pub(super) const KP_RIGHT_WRIST: usize = 10;
pub(super) const KP_LEFT_HIP: usize = 11;
pub(super) const KP_RIGHT_HIP: usize = 12;
pub(super) const KP_LEFT_KNEE: usize = 13;
pub(super) const KP_RIGHT_KNEE: usize = 14;
pub(super) const KP_LEFT_ANKLE: usize = 15;
pub(super) const KP_RIGHT_ANKLE: usize = 16;

pub(super) const BONES: [(usize, usize); 14] = [
    (KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER),
    (KP_LEFT_SHOULDER, KP_LEFT_HIP),
    (KP_RIGHT_SHOULDER, KP_RIGHT_HIP),
    (KP_LEFT_HIP, KP_RIGHT_HIP),
    (KP_LEFT_SHOULDER, KP_LEFT_ELBOW),
    (KP_LEFT_ELBOW, KP_LEFT_WRIST),
    (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW),
    (KP_RIGHT_ELBOW, KP_RIGHT_WRIST),
    (KP_LEFT_HIP, KP_LEFT_KNEE),
    (KP_LEFT_KNEE, KP_LEFT_ANKLE),
    (KP_RIGHT_HIP, KP_RIGHT_KNEE),
    (KP_RIGHT_KNEE, KP_RIGHT_ANKLE),
    (KP_NOSE, KP_LEFT_SHOULDER),
    (KP_NOSE, KP_RIGHT_SHOULDER),
];

pub(super) const ARM_BONES: [(usize, usize); 4] = [
    (KP_LEFT_SHOULDER, KP_LEFT_ELBOW),
    (KP_LEFT_ELBOW, KP_LEFT_WRIST),
    (KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW),
    (KP_RIGHT_ELBOW, KP_RIGHT_WRIST),
];

/// Local 11-class mask limb pairs selected by bone proximity, never by guessed side IDs.
pub(super) const LOCAL_UPPER_ARM_PAIR: [u8; 2] = [1, 3];
pub(super) const LOCAL_FOREARM_PAIR: [u8; 2] = [2, 4];
pub(super) const LOCAL_THIGH_PAIR: [u8; 2] = [7, 9];
pub(super) const LOCAL_CALF_PAIR: [u8; 2] = [8, 10];

pub(super) fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}

pub(super) fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}

pub(super) fn mul(a: P, k: f32) -> P {
    [a[0] * k, a[1] * k]
}

pub(super) fn dot(a: P, b: P) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

pub(super) fn len(a: P) -> f32 {
    a[0].hypot(a[1])
}

pub(super) fn mix(a: P, b: P, t: f32) -> P {
    add(a, mul(sub(b, a), t))
}

pub(super) fn center(p: P) -> P {
    add(p, [0.5, 0.5])
}

pub(super) fn unit(a: P) -> Option<P> {
    let l = len(a);
    (l >= 2.0 && l.is_finite()).then(|| mul(a, 1.0 / l))
}

pub(super) fn normal(a: P) -> P {
    [-a[1], a[0]]
}

pub(super) fn distance_segment(p: P, a: P, b: P) -> f32 {
    let d = sub(b, a);
    let n = dot(d, d);
    if n < 1.0 {
        return len(sub(p, a));
    }
    len(sub(p, mix(a, b, (dot(sub(p, a), d) / n).clamp(0.0, 1.0))))
}

pub(super) fn smoothstep_unit(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn confidence(v: f32) -> bool {
    v.is_finite() && (0.0..=1.0).contains(&v)
}

pub(super) fn in_canvas(p: P, dims: P) -> bool {
    p.iter().all(|v| v.is_finite())
        && p[0] >= 0.0
        && p[1] >= 0.0
        && p[0] <= dims[0]
        && p[1] <= dims[1]
}

fn valid_bbox(b: [f32; 4], dims: P) -> bool {
    b.iter().all(|v| v.is_finite())
        && b[2] > b[0]
        && b[3] > b[1]
        && b[0] < dims[0]
        && b[1] < dims[1]
        && b[2] > 0.0
        && b[3] > 0.0
        && b.iter().all(|v| v.abs() <= dims[0].max(dims[1]) * 4.0)
}

pub(super) fn contains(b: [f32; 4], p: P) -> bool {
    p[0] >= b[0] + 0.5 && p[0] <= b[2] + 0.5 && p[1] >= b[1] + 0.5 && p[1] <= b[3] + 0.5
}

pub(super) fn valid_pose(p: &PoseInstance, dims: P, faces: usize) -> bool {
    valid_bbox(p.bbox, dims)
        && confidence(p.score)
        && confidence(p.reliability)
        && p.face_index.is_none_or(|i| i < faces)
        && p.keypoints
            .iter()
            .all(|k| k[0].is_finite() && k[1].is_finite() && confidence(k[2]))
}

pub(super) fn kp(p: &PoseInstance, index: usize) -> Option<P> {
    (p.score >= RELIABLE && p.reliability >= RELIABLE && p.keypoints[index][2] >= RELIABLE)
        .then(|| center([p.keypoints[index][0], p.keypoints[index][1]]))
}

pub(super) fn kp_in_canvas(p: &PoseInstance, index: usize, dims: P) -> Option<P> {
    let pt = kp(p, index)?;
    in_canvas(pt, dims).then_some(pt)
}

pub(super) fn face_points(f: &Face, dims: P) -> Option<&[[f32; 2]]> {
    if !confidence(f.score)
        || f.score < RELIABLE
        || !valid_bbox(f.bbox, dims)
        || !f.kps.iter().all(|&p| in_canvas(p, dims))
    {
        return None;
    }
    let pts = match &f.landmarks_194 {
        Some(p) if p.len() == 194 => p.as_slice(),
        Some(_) => return None,
        None if f.landmarks.len() == 106 => f.landmarks.as_slice(),
        _ => return None,
    };
    if !f.landmarks.iter().all(|&p| in_canvas(p, dims)) || !pts.iter().all(|&p| in_canvas(p, dims))
    {
        return None;
    }
    Some(pts)
}

pub(super) fn fixed(p: P) -> MeshPoint {
    MeshPoint {
        position: p,
        move_to: p,
        move_back: p,
        point_kind: PointKind::Fixed,
        influence_radius: 0.0,
        distort_strength_inner: 1.0,
        zone: 0,
        is_out: true,
    }
}

pub(super) fn variable(p: P, delta: P) -> MeshPoint {
    MeshPoint {
        position: p,
        move_to: add(p, delta),
        move_back: sub(p, delta),
        point_kind: PointKind::Variable,
        is_out: false,
        ..fixed(p)
    }
}
