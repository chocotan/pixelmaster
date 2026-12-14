//! Project-owned, mask/pose guided **local** control-point selection.
//!
//! This is not a recovery of the SDK's complex upstream builders. Photo semantics
//! and real pose/Face106/194 geometry select guides; `body_shaping_mesh` supplies
//! the separately recovered f32 ExpectedPosition/densification arithmetic. Our
//! endpoint recipes use roughly 10–20% of measured widths (not original SDK
//! constants). No old body tables, radial kernels, fixed-band fallback, inference,
//! triangulation, rasterization, global displacement cap or anti-fold lives here.
//!
//! All P/To/Back/Fixed points are SOURCE image-boundary pixels, top-left origin.
//! Pose/Face pixel centers explicitly gain .5. The local mask's cell intervals
//! already use its source ROI/step geometry. Bank sampling uses the analyzer's
//! align-corners source/proxy transform, with the same explicit center conversion.
//! The parent forwards ALL these coordinates through AI before preparing a mesh,
//! then consumes local -> long-leg -> height. Do not multiply intensity into
//! points: inner strength is 1, and normalized intensity is supplied once per zone.
//!
//! WholePerson is max(slot[0..4]), including bank0 when no faces exist. It is a
//! SCENE union, never a selected person's instance mask. Bboxes and distances to
//! all reliable skeletons resolve ownership; ambiguous/cropped silhouettes are
//! unavailable. Local class 0 is never treated as background/person. Limb pairs
//! 1/3, 2/4, 7/9, 8/10 are selected by bone proximity, never by guessed side IDs.
//! Length recipes redistribute length between local fixed rails; they neither
//! stretch an entire image row nor replace the parent's long-leg/height stages.
//!
//! Hand guards use both IDs 5/6, each largest 4-connected component, with at most
//! 106 exposed-edge samples each. This bounded sampler is our alternative, not
//! a claim of identical findContours / 0.02-perimeter simplification. Image/ROI,
//! hands, protected heads and unselected-person guards are our additions, not an
//! assertion that the original upstream chain called `_addBoundaryPoints`.

use super::body_shaping_mesh::{MeshPoint, PointKind};
use super::LiquifyParams;
use crate::{
    analyzer::PhotoAnalysis, body_shaping_local_v1::LocalBodyShapingMask, pose::PoseInstance, Face,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureKey {
    LittleHead,
    NeckLen,
    SlimNeck,
    SwanNeck,
    RightShoulder,
    SlimArm,
    SlimWaist,
    Hips,
    Thigh,
    Calf,
    BodyFluency,
    ChestEnlarge,
    ChestLift,
    ShoulderWidth,
    WaistLen,
    UpperBodyLen,
}

impl FeatureKey {
    pub const ALL: [Self; 16] = [
        Self::LittleHead,
        Self::NeckLen,
        Self::SlimNeck,
        Self::SwanNeck,
        Self::RightShoulder,
        Self::SlimArm,
        Self::SlimWaist,
        Self::Hips,
        Self::Thigh,
        Self::Calf,
        Self::BodyFluency,
        Self::ChestEnlarge,
        Self::ChestLift,
        Self::ShoulderWidth,
        Self::WaistLen,
        Self::UpperBodyLen,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LittleHead => "littleHead",
            Self::NeckLen => "neckLen",
            Self::SlimNeck => "slimNeck",
            Self::SwanNeck => "swanNeck",
            Self::RightShoulder => "rightShoulder",
            Self::SlimArm => "slimArm",
            Self::SlimWaist => "slimWaist",
            Self::Hips => "hips",
            Self::Thigh => "thigh",
            Self::Calf => "calf",
            Self::BodyFluency => "bodyFluency",
            Self::ChestEnlarge => "chestEnlarge",
            Self::ChestLift => "chestLift",
            Self::ShoulderWidth => "shoulderWidth",
            Self::WaistLen => "waistLen",
            Self::UpperBodyLen => "upperBodyLen",
        }
    }

    fn raw(self, p: &LiquifyParams) -> f32 {
        match self {
            Self::LittleHead => p.little_head,
            Self::NeckLen => p.neck_len,
            Self::SlimNeck => p.slim_neck,
            Self::SwanNeck => p.swan_neck,
            Self::RightShoulder => p.right_shoulder,
            Self::SlimArm => p.slim_arm,
            Self::SlimWaist => p.slim_waist,
            Self::Hips => p.hips,
            Self::Thigh => p.thigh,
            Self::Calf => p.calf,
            Self::BodyFluency => p.body_fluency,
            Self::ChestEnlarge => p.chest_enlarge,
            Self::ChestLift => p.chest_lift,
            Self::ShoulderWidth => p.shoulder_width,
            Self::WaistLen => p.waist_len,
            Self::UpperBodyLen => p.upper_body_len,
        }
    }

    fn intensity(self, raw: f32) -> f32 {
        let min = match self {
            Self::LittleHead
            | Self::NeckLen
            | Self::SlimArm
            | Self::ChestEnlarge
            | Self::ShoulderWidth
            | Self::WaistLen
            | Self::UpperBodyLen => -1.0,
            _ => 0.0,
        };
        (raw / 100.0).clamp(min, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlOwner {
    pub pose_index: Option<usize>,
    pub face_index: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct ZoneDescriptor {
    pub feature_key: FeatureKey,
    pub owner: ControlOwner,
    /// Variable points and local fixed rails/joints, in deterministic guide order.
    pub points: Vec<MeshPoint>,
    /// Fixed material protection points, forwarded through AI with main points.
    pub guards: Vec<MeshPoint>,
    /// Positions of structural canvas-edge anchors within guards; keep these on the canvas.
    pub canvas_anchors: Vec<[f32; 2]>,
    pub intensity: f32,
}

#[derive(Debug, Clone)]
pub struct FeatureSupport {
    pub feature_key: FeatureKey,
    /// Unmodified user parameter, even when unavailable or outside its domain.
    pub requested_value: f32,
    pub applicable: bool,
    pub reason: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct LocalControls {
    /// FeatureKey::ALL order, then detector pose order, then face-only owners.
    /// Zero intensity emits no descriptor; support still describes available material.
    pub zones: Vec<ZoneDescriptor>,
    pub support: Vec<FeatureSupport>,
}

type P = [f32; 2];
type BuildResult = Result<Vec<MeshPoint>, &'static str>;
const RELIABLE: f32 = 0.35;
const BONES: [(usize, usize); 14] = [
    (5, 6),
    (5, 11),
    (6, 12),
    (11, 12),
    (5, 7),
    (7, 9),
    (6, 8),
    (8, 10),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (0, 5),
    (0, 6),
];
fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}
fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}
fn mul(a: P, k: f32) -> P {
    [a[0] * k, a[1] * k]
}
fn dot(a: P, b: P) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}
fn len(a: P) -> f32 {
    a[0].hypot(a[1])
}
fn mix(a: P, b: P, t: f32) -> P {
    add(a, mul(sub(b, a), t))
}
fn center(p: P) -> P {
    add(p, [0.5, 0.5])
}
fn unit(a: P) -> Option<P> {
    let l = len(a);
    (l >= 2.0 && l.is_finite()).then(|| mul(a, 1.0 / l))
}
fn normal(a: P) -> P {
    [-a[1], a[0]]
}
fn distance_segment(p: P, a: P, b: P) -> f32 {
    let d = sub(b, a);
    let n = dot(d, d);
    if n < 1.0 {
        return len(sub(p, a));
    }
    len(sub(p, mix(a, b, (dot(sub(p, a), d) / n).clamp(0.0, 1.0))))
}
fn confidence(v: f32) -> bool {
    v.is_finite() && (0.0..=1.0).contains(&v)
}
fn in_canvas(p: P, dims: P) -> bool {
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
fn contains(b: [f32; 4], p: P) -> bool {
    p[0] >= b[0] + 0.5 && p[0] <= b[2] + 0.5 && p[1] >= b[1] + 0.5 && p[1] <= b[3] + 0.5
}
fn valid_pose(p: &PoseInstance, dims: P, faces: usize) -> bool {
    valid_bbox(p.bbox, dims)
        && confidence(p.score)
        && confidence(p.reliability)
        && p.face_index.is_none_or(|i| i < faces)
        && p.keypoints
            .iter()
            .all(|k| confidence(k[2]) && in_canvas([k[0], k[1]], dims))
}
fn kp(p: &PoseInstance, index: usize) -> Option<P> {
    (p.score >= RELIABLE && p.reliability >= RELIABLE && p.keypoints[index][2] >= RELIABLE)
        .then(|| center([p.keypoints[index][0], p.keypoints[index][1]]))
}
fn face_points(f: &Face, dims: P) -> Option<&[[f32; 2]]> {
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
fn fixed(p: P) -> MeshPoint {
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
fn variable(p: P, delta: P) -> MeshPoint {
    MeshPoint {
        position: p,
        move_to: add(p, delta),
        move_back: sub(p, delta),
        point_kind: PointKind::Variable,
        is_out: false,
        ..fixed(p)
    }
}

struct Materials<'a> {
    a: &'a PhotoAnalysis,
    dims: P,
    bank: Option<&'a [u8]>,
    poses_valid: bool,
    masks: Vec<Option<&'a LocalBodyShapingMask>>,
    step: f32,
}
impl<'a> Materials<'a> {
    fn new(a: &'a PhotoAnalysis) -> Self {
        let dims = [a.source_width as f32, a.source_height as f32];
        let bank_len = (a.proxy_width as usize)
            .checked_mul(a.proxy_height as usize)
            .and_then(|n| n.checked_mul(68));
        let bank = a.local_tone_bank.as_deref().filter(|b| {
            a.proxy_width > 1
                && a.proxy_height > 1
                && a.proxy_width <= 2048
                && a.proxy_height <= 2048
                && Some(b.len()) == bank_len
        });
        let masks = a
            .context
            .poses
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let mut matches = a
                    .body_shaping_materials
                    .iter()
                    .filter(|m| m.pose_index == i);
                let m = matches.next()?;
                if matches.next().is_some() || m.source_bbox != p.bbox {
                    return None;
                }
                let mask = m.local_mask.as_ref()?;
                (mask.validate().is_ok()
                    && mask.source_width == a.source_width
                    && mask.source_height == a.source_height
                    && mask.roi_origin.iter().all(|&v| v >= 0.0)
                    && mask.roi_origin[0] < dims[0]
                    && mask.roi_origin[1] < dims[1]
                    && (0..2).all(|d| {
                        (mask.roi_origin[d]
                            + mask.source_from_mask[d] * [mask.width, mask.height][d] as f32)
                            .is_finite()
                    }))
                .then_some(mask)
            })
            .collect();
        let step = if bank.is_some() {
            ((dims[0] - 1.0) / (a.proxy_width - 1) as f32)
                .max((dims[1] - 1.0) / (a.proxy_height - 1) as f32)
                .max(0.5)
        } else {
            1.0
        };
        Self {
            a,
            dims,
            bank,
            masks,
            step,
            poses_valid: a.context.poses.len() <= 64
                && a.context
                    .poses
                    .iter()
                    .all(|p| valid_pose(p, dims, a.context.faces.len())),
        }
    }
    fn semantic(&self, p: P, semantic: usize) -> Option<u8> {
        let bank = self.bank?;
        if !in_canvas(p, self.dims) || p[0] == self.dims[0] || p[1] == self.dims[1] {
            return None;
        }
        let x = (((p[0] - 0.5) * (self.a.proxy_width - 1) as f32 / (self.dims[0] - 1.0) + 0.5)
            .floor() as i64)
            .clamp(0, i64::from(self.a.proxy_width) - 1) as usize;
        let y = (((p[1] - 0.5) * (self.a.proxy_height - 1) as f32 / (self.dims[1] - 1.0) + 0.5)
            .floor() as i64)
            .clamp(0, i64::from(self.a.proxy_height) - 1) as usize;
        Some(
            (0..4)
                .map(|s| bank[(y * self.a.proxy_width as usize + x) * 68 + s * 17 + semantic])
                .max()
                .unwrap_or(0),
        )
    }
    fn class(&self, i: usize, p: P) -> Option<u8> {
        self.masks
            .get(i)
            .copied()
            .flatten()?
            .sample_source_class(p[0], p[1])
            .ok()
            .flatten()
    }
    fn hand(&self, p: P) -> bool {
        (0..self.masks.len()).any(|i| matches!(self.class(i, p), Some(5 | 6)))
    }
    fn owner(&self, p: P) -> Option<usize> {
        if !self.poses_valid {
            return None;
        }
        let mut distances = Vec::new();
        for (i, pose) in self.a.context.poses.iter().enumerate() {
            if !contains(pose.bbox, p) {
                continue;
            }
            let distance = BONES
                .iter()
                .filter_map(|&(a, b)| Some(distance_segment(p, kp(pose, a)?, kp(pose, b)?)))
                .fold(f32::INFINITY, f32::min);
            if !distance.is_finite() {
                // A real overlapping bbox with no reliable skeleton is not empty space.
                return None;
            }
            distances.push((distance, i));
        }
        distances.sort_by(|a, b| a.0.total_cmp(&b.0));
        let &(best, index) = distances.first()?;
        if distances
            .get(1)
            .is_some_and(|&(other, _)| other - best <= (self.step * 2.0).max(best * 0.2))
        {
            return None;
        }
        Some(index)
    }
    fn belongs(&self, owner: ControlOwner, p: P) -> bool {
        if let Some(i) = owner.pose_index {
            return self.owner(p) == Some(i);
        }
        // Face-only head selection still excludes every other face and every pose.
        let Some(fi) = owner.face_index else {
            return false;
        };
        let f = &self.a.context.faces[fi];
        let w = f.bbox[2] - f.bbox[0];
        let h = f.bbox[3] - f.bbox[1];
        let b = [
            f.bbox[0] - w * 0.5,
            f.bbox[1] - h,
            f.bbox[2] + w * 0.5,
            f.bbox[3],
        ];
        contains(b, p)
            && self.owner(p).is_none()
            && !self.a.context.poses.iter().any(|p0| contains(p0.bbox, p))
            && !self
                .a
                .context
                .faces
                .iter()
                .enumerate()
                .any(|(j, f)| j != fi && contains(f.bbox, p))
    }
    fn scene_sample(&self, owner: ControlOwner, p: P, semantic: usize) -> Sample {
        let Some(person) = self.semantic(p, 0) else {
            return Sample::Unknown;
        };
        if person < 128 {
            return Sample::Outside;
        }
        if !self.belongs(owner, p) {
            return Sample::Unknown;
        }
        match self.semantic(p, semantic) {
            Some(v) if v >= 128 => Sample::Inside,
            Some(_) => Sample::Outside,
            None => Sample::Unknown,
        }
    }
    fn protected_head(&self, p: P) -> bool {
        self.a.context.faces.iter().any(|f| contains(f.bbox, p))
            || self.semantic(p, 5).is_some_and(|v| v >= 128)
            || self.semantic(p, 12).is_some_and(|v| v >= 128)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Sample {
    Inside,
    Outside,
    Unknown,
}
#[derive(Clone, Copy)]
struct Section {
    c: P,
    ends: [P; 2],
    width: f32,
}

/// Nearest closed interval to the anatomical axis; Unknown never closes a mask.
fn section(
    c: P,
    n: P,
    extent: f32,
    step: f32,
    sample: impl Fn(P) -> Sample,
) -> Result<Section, &'static str> {
    if !extent.is_finite() || extent <= 2.0 {
        return Err("degenerate anatomical cross-section");
    }
    let count = ((2.0 * extent / step.max(0.25)).ceil() as usize).clamp(8, 2048);
    let dt = 2.0 * extent / count as f32;
    let at = |t| add(c, mul(n, t));
    let boundary = |mut a: f32, mut b: f32, inside_a: bool| {
        for _ in 0..10 {
            let m = (a + b) * 0.5;
            match sample(at(m)) {
                Sample::Unknown => return None,
                s if (s == Sample::Inside) == inside_a => a = m,
                _ => b = m,
            }
        }
        Some((a + b) * 0.5)
    };
    let mut previous = sample(at(-extent));
    let mut start = None;
    let mut best: Option<(f32, f32, f32)> = None;
    for i in 1..=count {
        let t = -extent + i as f32 * dt;
        let current = sample(at(t));
        if current == Sample::Inside && previous != Sample::Inside {
            start = if previous == Sample::Outside {
                boundary(t - dt, t, false)
            } else {
                None
            };
        }
        if previous == Sample::Inside && current != Sample::Inside {
            if let (Some(a), Sample::Outside, Some(b)) = (start, current, boundary(t - dt, t, true))
            {
                let distance = if a > 0.0 {
                    a
                } else if b < 0.0 {
                    -b
                } else {
                    0.0
                };
                if best.is_none_or(|old| distance < old.0) {
                    best = Some((distance, a, b));
                }
            }
            start = None;
        }
        previous = current;
    }
    let (distance, a, b) = best.ok_or("no closed, unambiguous mask cross-section")?;
    if distance > (step * 2.0).max(2.0) || b - a < step.max(2.0) {
        return Err("mask cross-section misses the anatomical axis");
    }
    Ok(Section {
        c,
        ends: [at(a), at(b)],
        width: b - a,
    })
}
fn extent(m: &Materials<'_>, owner: ControlOwner) -> f32 {
    owner
        .pose_index
        .map(|i| {
            let b = m.a.context.poses[i].bbox;
            (b[2] - b[0]).hypot(b[3] - b[1])
        })
        .unwrap_or_else(|| len(m.dims))
}
fn pose_for<'a>(
    m: &'a Materials<'_>,
    owner: ControlOwner,
) -> Result<&'a PoseInstance, &'static str> {
    if !m.poses_valid {
        return Err("invalid pose bbox, scores, points or face association");
    }
    owner
        .pose_index
        .and_then(|i| m.a.context.poses.get(i))
        .ok_or("requires an associated reliable pose")
}
fn torso_axis(m: &Materials<'_>, owner: ControlOwner) -> Result<(P, P, P), &'static str> {
    let p = pose_for(m, owner)?;
    let s = mix(
        kp(p, 5).ok_or("missing reliable shoulders")?,
        kp(p, 6).ok_or("missing reliable shoulders")?,
        0.5,
    );
    let h = mix(
        kp(p, 11).ok_or("missing reliable hips")?,
        kp(p, 12).ok_or("missing reliable hips")?,
        0.5,
    );
    let down = unit(sub(h, s)).ok_or("degenerate shoulder-to-hip axis")?;
    Ok((s, h, down))
}
fn torso_section(
    m: &Materials<'_>,
    owner: ControlOwner,
    c: P,
    n: P,
    shoulder: bool,
) -> Result<Section, &'static str> {
    if m.bank.is_none() {
        return Err("requires valid scene WholePerson bank");
    }
    let sec = section(c, n, extent(m, owner), m.step, |p| {
        m.scene_sample(owner, p, 0)
    })?;
    let pose = pose_for(m, owner)?;
    for end in sec.ends {
        if m.hand(end) || m.protected_head(end) {
            return Err("torso contour intersects a protected hand/head");
        }
        // A bisected boundary may round to the outside cell; inspect its interior.
        let inset = owner
            .pose_index
            .and_then(|i| m.masks[i])
            .map(|mask| mask.source_from_mask[0].max(mask.source_from_mask[1]))
            .unwrap_or(m.step)
            .max(m.step);
        let inside = add(end, mul(unit(sub(c, end)).unwrap_or(n), inset * 0.75));
        if matches!(
            owner.pose_index.and_then(|i| m.class(i, inside)),
            Some(1..=10)
        ) {
            return Err("torso contour includes a limb protrusion");
        }
        for (a, b) in [(5, 7), (7, 9), (6, 8), (8, 10)] {
            if let (Some(a), Some(b)) = (kp(pose, a), kp(pose, b)) {
                let clearance = if shoulder {
                    m.step * 2.0
                } else {
                    (m.step * 2.0).max(len(sub(a, b)) * 0.12)
                };
                if distance_segment(end, a, b) < clearance {
                    return Err("torso silhouette is too close to an arm");
                }
            }
        }
    }
    Ok(sec)
}
fn rails(points: &mut Vec<MeshPoint>, s: Section) {
    points.push(fixed(s.ends[0]));
    points.push(fixed(s.c));
    points.push(fixed(s.ends[1]));
}
fn width_points(points: &mut Vec<MeshPoint>, s: Section, expand: bool, fraction: f32) {
    for p in s.ends {
        let direction = unit(sub(s.c, p)).unwrap_or([0.0, 0.0]);
        points.push(variable(
            p,
            mul(
                direction,
                s.width * fraction * if expand { -1.0 } else { 1.0 },
            ),
        ));
    }
    points.push(fixed(s.c));
}

fn limb_points(m: &Materials<'_>, owner: ControlOwner, feature: FeatureKey) -> BuildResult {
    let pose = pose_for(m, owner)?;
    let i = owner.pose_index.unwrap();
    let mask =
        m.masks[i].ok_or("requires valid per-pose local limb mask; no proportional fallback")?;
    let bones: &[(usize, usize, [u8; 2])] = match feature {
        FeatureKey::SlimArm => &[
            (5, 7, [1, 3]),
            (7, 9, [2, 4]),
            (6, 8, [1, 3]),
            (8, 10, [2, 4]),
        ],
        FeatureKey::Thigh => &[(11, 13, [7, 9]), (12, 14, [7, 9])],
        _ => &[(13, 15, [8, 10]), (14, 16, [8, 10])],
    };
    let step = mask.source_from_mask[0].max(mask.source_from_mask[1]);
    let mut points = Vec::new();
    let mut successes = 0;
    for &(a, b, pair) in bones {
        let (Some(start), Some(end)) = (kp(pose, a), kp(pose, b)) else {
            continue;
        };
        let Some(down) = unit(sub(end, start)) else {
            continue;
        };
        let n = normal(down);
        let sections =
            ((len(sub(end, start)) / (step * 12.0).max(16.0)).ceil() as usize).clamp(3, 7);
        let mut local = Vec::new();
        for j in 1..=sections {
            let t = 0.15 + 0.70 * j as f32 / (sections + 1) as f32;
            let c = mix(start, end, t);
            let sec = section(c, n, extent(m, owner), step, |p| {
                let Some(label) = m.class(i, p) else {
                    return Sample::Unknown;
                };
                if !pair.contains(&label) {
                    return Sample::Outside;
                }
                if m.owner(p) != Some(i) {
                    return Sample::Unknown;
                }
                // Compare the two actual bones sharing a label pair, including bent limbs.
                let own = distance_segment(p, start, end);
                if bones
                    .iter()
                    .filter(|&&(aa, bb, pp)| pp == pair && (aa, bb) != (a, b))
                    .any(|&(aa, bb, _)| {
                        if let (Some(aa), Some(bb)) = (kp(pose, aa), kp(pose, bb)) {
                            distance_segment(p, aa, bb) <= own + step
                        } else {
                            false
                        }
                    })
                {
                    return Sample::Unknown;
                }
                Sample::Inside
            });
            if let Ok(sec) = sec {
                if sec.ends.iter().any(|&p| m.hand(p) || m.protected_head(p)) {
                    continue;
                }
                width_points(&mut local, sec, false, 0.15);
                for p in sec.ends {
                    let outward = unit(sub(p, sec.c)).unwrap_or(n);
                    let g = add(p, mul(outward, sec.width * 0.65));
                    if in_canvas(g, m.dims) {
                        local.push(fixed(g));
                    }
                }
            }
        }
        if local
            .iter()
            .filter(|p| p.point_kind == PointKind::Variable)
            .count()
            >= 4
        {
            points.extend(local);
            points.push(fixed(start));
            points.push(fixed(end));
            successes += 1;
        }
    }
    if successes == 0 {
        Err("no reliable bone with two closed local-mask sections")
    } else {
        Ok(points)
    }
}

fn smoothstep_unit(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom.abs() < 1e-6 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn shoulder_width_points(
    m: &Materials<'_>,
    owner: ControlOwner,
    s: P,
    h: P,
    n: P,
    length: f32,
) -> BuildResult {
    // Keep ShoulderWidth strictly horizontal (along `n`) and off the `t = 0.0` fixed top rail
    // with smooth ramp-in and inter-slice monotonic/shear guards so slices never cross.
    let top_rail = torso_section(m, owner, s, n, true)?;
    let bot_rail = torso_section(m, owner, h, n, true)?;

    // Primary shoulder/deltoid slices `[0.06, 0.10, 0.14]` stay above typical arm separation,
    // while optional upper-ribcage transition slices `[0.20, 0.27]` smooth the taper when arm-free.
    let mut sections: Vec<(f32, Section)> = Vec::new();
    let mut last_err = "insufficient unobstructed shoulder slices";
    for (idx, &t) in [0.06_f32, 0.10, 0.14, 0.20, 0.27].iter().enumerate() {
        match torso_section(m, owner, mix(s, h, t), n, true) {
            Ok(sec) => {
                if sections.last().is_some_and(|(_, prev)| {
                    (prev.width / sec.width).max(sec.width / prev.width) > 1.65
                }) {
                    last_err = "torso contour changes too abruptly; possible limb/occlusion";
                    if idx >= 3 {
                        break;
                    }
                    continue;
                }
                sections.push((t, sec));
            }
            Err(err) => {
                last_err = err;
                if idx >= 3 {
                    break;
                }
            }
        }
    }
    if sections.len() < 2 {
        return Err(last_err);
    }

    let k = sections.len();
    let mut points = Vec::new();
    let mut side_deltas = [vec![0.0_f32; k], vec![0.0_f32; k]];
    let mut peak_idx = 0usize;
    let mut peak_w = -1.0_f32;

    for (j, &(t, sec)) in sections.iter().enumerate() {
        let ramp_in = smoothstep_unit(0.0, 0.12, t);
        let ramp_out = smoothstep_unit(0.36, 0.14, t);
        let weight = ramp_in * ramp_out;
        if weight > peak_w {
            peak_w = weight;
            peak_idx = j;
        }
        for side in 0..2 {
            let p = sec.ends[side];
            let outward = unit(sub(p, sec.c)).unwrap_or(n);
            let half_w = dot(sub(p, sec.c), outward).max(0.0);
            let raw = (sec.width * 0.15 * weight).min(0.42 * half_w);
            side_deltas[side][j] = raw;
        }
    }

    // Inter-slice Lipschitz/monotonic guard against `t = 0.0` top rail and `t = 1.0` bottom rail.
    for side in 0..2 {
        let d = &mut side_deltas[side];
        let mut prev_t = 0.0_f32;
        let mut prev_d = 0.0_f32;
        for j in 0..k {
            let dy = ((sections[j].0 - prev_t) * length).max(0.0);
            let max_step = 0.85 * dy;
            d[j] = d[j].min(prev_d + max_step).max(0.0);
            if j <= peak_idx {
                d[j] = d[j].max(prev_d);
            }
            prev_t = sections[j].0;
            prev_d = d[j];
        }
        let mut next_t = 1.0_f32;
        let mut next_d = 0.0_f32;
        for j in (0..k).rev() {
            let dy = ((next_t - sections[j].0) * length).max(0.0);
            let max_step = 0.85 * dy;
            d[j] = d[j].min(next_d + max_step).max(0.0);
            if j >= peak_idx {
                d[j] = d[j].max(next_d);
            }
            next_t = sections[j].0;
            next_d = d[j];
        }
    }

    for (j, &(_, sec)) in sections.iter().enumerate() {
        for side in 0..2 {
            let p = sec.ends[side];
            let outward = unit(sub(p, sec.c)).unwrap_or(n);
            points.push(variable(p, mul(outward, side_deltas[side][j])));
        }
        points.push(fixed(sec.c));
    }
    rails(&mut points, top_rail);
    rails(&mut points, bot_rail);
    Ok(points)
}

fn torso_points(m: &Materials<'_>, owner: ControlOwner, feature: FeatureKey) -> BuildResult {
    let (s, h, down) = torso_axis(m, owner)?;
    let n = normal(down);
    let length = len(sub(h, s));
    if feature == FeatureKey::ShoulderWidth {
        return shoulder_width_points(m, owner, s, h, n, length);
    }
    let mut points = Vec::new();
    let ts: &[f32] = match feature {
        FeatureKey::SlimWaist => &[0.52, 0.64, 0.76],
        FeatureKey::Hips => &[0.86, 0.94],
        FeatureKey::ChestEnlarge | FeatureKey::ChestLift => &[0.22, 0.32, 0.42],
        FeatureKey::RightShoulder => &[0.06, 0.13],
        FeatureKey::BodyFluency => &[0.24, 0.38, 0.52, 0.66, 0.80, 0.94],
        FeatureKey::WaistLen => &[0.38, 0.50, 0.64, 0.78, 0.88],
        _ => &[0.12, 0.28, 0.44, 0.60, 0.78, 0.88],
    };
    let shoulder = feature == FeatureKey::RightShoulder;
    let mut sections = Vec::new();
    for &t in ts {
        sections.push((t, torso_section(m, owner, mix(s, h, t), n, shoulder)?));
    }
    if sections
        .windows(2)
        .any(|w| (w[0].1.width / w[1].1.width).max(w[1].1.width / w[0].1.width) > 1.65)
    {
        return Err("torso contour changes too abruptly; possible limb/occlusion");
    }
    let is_length = matches!(feature, FeatureKey::WaistLen | FeatureKey::UpperBodyLen);
    let mut prev_right_shoulder_lift = 0.0_f32;
    let mut prev_right_shoulder_t = 0.0_f32;
    for (j, &(t, sec)) in sections.iter().enumerate() {
        match feature {
            FeatureKey::ChestLift => {
                for p in sec.ends {
                    points.push(variable(p, mul(down, -sec.width * 0.12)));
                }
                points.push(fixed(sec.c));
            }
            FeatureKey::RightShoulder => {
                let ramp = smoothstep_unit(0.0, 0.12, t);
                let dy = ((t - prev_right_shoulder_t) * length).max(0.0);
                // Keep lifted shoulder slices strictly below the fixed t=0.0 rail and previous slice.
                let lift = (sec.width * 0.12 * ramp)
                    .min(prev_right_shoulder_lift + 0.55 * dy)
                    .max(0.0);
                prev_right_shoulder_lift = lift;
                prev_right_shoulder_t = t;
                for p in sec.ends {
                    points.push(variable(p, mul(down, -lift)));
                }
                points.push(fixed(sec.c));
            }
            FeatureKey::BodyFluency => {
                // Smooth only measured contour deviations, bounded by measured width.
                if j == 0 || j + 1 == sections.len() {
                    rails(&mut points, sec);
                    continue;
                }
                for side in 0..2 {
                    let guide = mix(
                        sections[j - 1].1.ends[side],
                        sections[j + 1].1.ends[side],
                        0.5,
                    );
                    let offset = dot(sub(guide, sec.ends[side]), n)
                        .clamp(-sec.width * 0.15, sec.width * 0.15);
                    points.push(variable(sec.ends[side], mul(n, offset)));
                }
                points.push(fixed(sec.c));
            }
            _ if is_length => {
                let (top, peak) = if feature == FeatureKey::WaistLen {
                    (0.28, 0.64)
                } else {
                    (0.0, 0.44)
                };
                let weight = if t <= peak {
                    (t - top) / (peak - top)
                } else {
                    (1.0 - t) / (1.0 - peak)
                };
                let sign = if feature == FeatureKey::WaistLen {
                    1.0
                } else {
                    -1.0
                };
                let delta = mul(down, sign * length * 0.15 * weight.max(0.0));
                for p in [sec.ends[0], sec.c, sec.ends[1]] {
                    points.push(variable(p, delta));
                }
            }
            _ => width_points(
                &mut points,
                sec,
                feature == FeatureKey::ChestEnlarge,
                0.15,
            ),
        }
    }
    // Local transverse rails close the support before pelvis/legs and neck/head.
    for t in if feature == FeatureKey::WaistLen {
        [0.28, 1.0]
    } else {
        [0.0, 1.0]
    } {
        rails(&mut points, torso_section(m, owner, mix(s, h, t), n, true)?);
    }
    Ok(points)
}

struct HeadFrame {
    c: P,
    down: P,
    n: P,
    top: f32,
    chin: f32,
    width: f32,
}
fn head_frame(m: &Materials<'_>, owner: ControlOwner) -> Result<HeadFrame, &'static str> {
    let face = owner
        .face_index
        .and_then(|i| m.a.context.faces.get(i))
        .ok_or("requires Face106/194 material")?;
    let pts =
        face_points(face, m.dims).ok_or("invalid or missing reliable Face106/194 landmarks")?;
    let n =
        unit(sub(center(face.kps[1]), center(face.kps[0]))).ok_or("degenerate face eye axis")?;
    let mut down = normal(n);
    if down[1] < 0.0 {
        down = mul(down, -1.0);
    }
    let c = center([
        (face.bbox[0] + face.bbox[2]) * 0.5,
        (face.bbox[1] + face.bbox[3]) * 0.5,
    ]);
    let mut top = f32::INFINITY;
    let mut chin = f32::NEG_INFINITY;
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for p in pts {
        let p = sub(center(*p), c);
        top = top.min(dot(p, down));
        chin = chin.max(dot(p, down));
        lo = lo.min(dot(p, n));
        hi = hi.max(dot(p, n));
    }
    if hi - lo < 4.0 || chin - top < 4.0 {
        return Err("degenerate face landmarks");
    }
    Ok(HeadFrame {
        c,
        down,
        n,
        top,
        chin,
        width: hi - lo,
    })
}
fn head_sections(
    m: &Materials<'_>,
    owner: ControlOwner,
    f: &HeadFrame,
) -> Result<(Vec<Section>, P), &'static str> {
    if m.bank.is_none() {
        return Err("requires valid visible WholePerson/Hair semantics");
    }
    // Search upward for a confirmed foreground->background transition; the
    // vertical head slice itself joins the torso and need not close below.
    let mut top = None;
    let mut previous = f.c;
    for j in 1..=256 {
        let p = add(f.c, mul(f.down, -j as f32 * (f.width / 64.0).max(m.step)));
        match m.scene_sample(owner, p, 0) {
            Sample::Inside => previous = p,
            Sample::Outside => {
                if m.scene_sample(owner, previous, 0) != Sample::Inside {
                    return Err("face center is outside the visible head");
                }
                let mut inside = previous;
                let mut outside = p;
                for _ in 0..10 {
                    let mid = mix(inside, outside, 0.5);
                    match m.scene_sample(owner, mid, 0) {
                        Sample::Inside => inside = mid,
                        Sample::Outside => outside = mid,
                        Sample::Unknown => return Err("ambiguous crown boundary"),
                    }
                }
                top = Some(dot(sub(mix(inside, outside, 0.5), f.c), f.down));
                break;
            }
            Sample::Unknown => return Err("head crown is cropped or has ambiguous ownership"),
        }
    }
    let top = top.ok_or("no visible closed crown")?;
    if top > f.top + m.step {
        return Err("face landmarks extend beyond the visible head");
    }
    let mut sections = Vec::new();
    for t in [0.18, 0.36, 0.54, 0.72, 0.90] {
        let c = add(f.c, mul(f.down, top + (f.chin - top) * t));
        sections.push(section(c, f.n, extent(m, owner), m.step, |p| {
            m.scene_sample(owner, p, 0)
        })?);
    }
    Ok((sections, add(f.c, mul(f.down, top))))
}
fn head_neck_points(m: &Materials<'_>, owner: ControlOwner, feature: FeatureKey) -> BuildResult {
    let f = head_frame(m, owner)?;
    if feature == FeatureKey::LittleHead {
        let (sections, crown) = head_sections(m, owner, &f)?;
        let mut points = vec![variable(crown, mul(sub(f.c, crown), 0.25))];
        for sec in &sections {
            for p in sec.ends {
                points.push(variable(p, mul(sub(f.c, p), 0.25)));
            }
        }
        // Real internal face guides make the head move coherently with its contour.
        let face = &m.a.context.faces[owner.face_index.unwrap()];
        for &p in face_points(face, m.dims).unwrap().iter().step_by(6) {
            let p = center(p);
            points.push(variable(p, mul(sub(f.c, p), 0.25)));
        }
        let base = add(f.c, mul(f.down, f.chin + m.step * 2.0));
        for offset in [-f.width, 0.0, f.width] {
            points.push(fixed(add(base, mul(f.n, offset))));
        }
        return Ok(points);
    }
    let pose = pose_for(m, owner)?;
    let shoulder = mix(
        kp(pose, 5).ok_or("neck requires visible shoulders")?,
        kp(pose, 6).ok_or("neck requires visible shoulders")?,
        0.5,
    );
    let chin = add(f.c, mul(f.down, f.chin));
    let down = unit(sub(shoulder, chin)).ok_or("no reliable chin-to-shoulder neck axis")?;
    if dot(down, f.down) < 0.5 {
        return Err("chin and shoulders do not define a visible neck");
    }
    let n = normal(down);
    if m.bank.is_none() {
        return Err("requires visible NeckSkin semantics");
    }
    let mut sections = Vec::new();
    for t in [0.20, 0.40, 0.60, 0.80] {
        let c = mix(chin, shoulder, t);
        sections.push(section(c, n, extent(m, owner), m.step, |p| {
            m.scene_sample(owner, p, 13)
        })?);
    }
    let mut points = Vec::new();
    for (j, sec) in sections.iter().enumerate() {
        let t = (j + 1) as f32 / 5.0;
        if feature == FeatureKey::NeckLen {
            for p in [sec.ends[0], sec.c, sec.ends[1]] {
                points.push(variable(
                    p,
                    mul(
                        down,
                        -len(sub(shoulder, chin)) * 0.15 * (1.0 - (2.0 * t - 1.0).abs()),
                    ),
                ));
            }
        } else {
            width_points(&mut points, *sec, false, 0.15);
            if feature == FeatureKey::SwanNeck {
                for point in points
                    .iter_mut()
                    .rev()
                    .take(3)
                    .filter(|p| p.point_kind == PointKind::Variable)
                {
                    let delta = mul(
                        down,
                        -len(sub(shoulder, chin)) * 0.10 * (1.0 - (2.0 * t - 1.0).abs()),
                    );
                    point.move_to = add(point.move_to, delta);
                    point.move_back = sub(point.move_back, delta);
                }
            }
        }
    }
    for c in [chin, shoulder] {
        for offset in [-f.width * 0.6, 0.0, f.width * 0.6] {
            points.push(fixed(add(c, mul(n, offset))));
        }
    }
    Ok(points)
}

fn hand_guards(mask: &LocalBodyShapingMask) -> Vec<MeshPoint> {
    let w = mask.width as usize;
    let h = mask.height as usize;
    let mut guards = Vec::new();
    for label in [50, 60] {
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
        let count = edges.len().min(106);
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

fn protection(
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
        }
    }
    for (i, pose) in m.a.context.poses.iter().enumerate() {
        let unselected = active.is_some_and(|face| pose.face_index != Some(face));
        for k in 0..17 {
            if let Some(p) = kp(pose, k) {
                if unselected || (owner.pose_index == Some(i) && k >= 11) {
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
                    if m.owner(p) == Some(i) && m.semantic(p, 0).is_some_and(|v| v >= 128) {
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
                if let Ok(sec) = torso_section(m, owner, mix(s, h, t), normal(down), true) {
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

/// Pure material -> descriptors and UI support, without mutating input parameters.
/// None selects all detected owners, Some(face_index) selects exactly that face's
/// associated pose(s) and its head. Faceless poses remain usable with None.
/// Applicability describes geometry, independently of zero parameter values.
pub fn build_local_controls(
    a: &PhotoAnalysis,
    p: &LiquifyParams,
    active_face: Option<usize>,
) -> LocalControls {
    let mut result = LocalControls::default();
    let m = Materials::new(a);
    let valid_canvas = a.source_width > 1
        && a.source_height > 1
        && a.source_width <= 16_777_216
        && a.source_height <= 16_777_216;
    let selection_valid = active_face.is_none_or(|i| i < a.context.faces.len())
        && a.context.faces.len() <= 64
        && a.context.poses.len() <= 64;
    let mut owners = Vec::new();
    if selection_valid {
        for (i, pose) in a.context.poses.iter().enumerate() {
            if active_face.is_none_or(|fi| pose.face_index == Some(fi)) {
                owners.push(ControlOwner {
                    pose_index: Some(i),
                    face_index: pose.face_index,
                });
            }
        }
        for fi in 0..a.context.faces.len() {
            if active_face.is_none_or(|i| i == fi)
                && !owners.iter().any(|o| o.face_index == Some(fi))
            {
                owners.push(ControlOwner {
                    pose_index: None,
                    face_index: Some(fi),
                });
            }
        }
    }
    let hands: Vec<_> = m
        .masks
        .iter()
        .flatten()
        .flat_map(|mask| hand_guards(mask))
        .collect();
    for feature in FeatureKey::ALL {
        let raw = feature.raw(p);
        let mut reason = if !valid_canvas {
            "invalid source dimensions"
        } else if !selection_valid {
            "invalid active face or excessive owner count"
        } else if !raw.is_finite() || !p.pregnant_protect.is_finite() {
            "non-finite local parameter"
        } else if owners.is_empty() {
            "no selected face or pose material"
        } else {
            "no applicable selected owner"
        };
        let allowed =
            valid_canvas && selection_valid && raw.is_finite() && p.pregnant_protect.is_finite();
        let suppressed = p.pregnant_protect > 0.0 && feature == FeatureKey::SlimWaist;
        let mut successes = 0;
        let mut failures = 0;
        if suppressed {
            reason = "waist disabled by requested pregnant protection";
        }
        if allowed && !suppressed {
            for &owner in &owners {
                let built = match feature {
                    FeatureKey::LittleHead
                    | FeatureKey::NeckLen
                    | FeatureKey::SlimNeck
                    | FeatureKey::SwanNeck => head_neck_points(&m, owner, feature),
                    FeatureKey::SlimArm | FeatureKey::Thigh | FeatureKey::Calf => {
                        limb_points(&m, owner, feature)
                    }
                    _ => torso_points(&m, owner, feature),
                };
                match built {
                    Err(why) => {
                        reason = why;
                        failures += 1;
                    }
                    Ok(mut points) => {
                        let head = feature == FeatureKey::LittleHead;
                        points.retain(|pt| {
                            in_canvas(pt.position, m.dims)
                                && (pt.point_kind == PointKind::Fixed
                                    || [pt.position, pt.move_to, pt.move_back].into_iter().all(
                                        |q| {
                                            !m.hand(q)
                                                && (head || !m.protected_head(q))
                                                && !a.context.faces.iter().enumerate().any(
                                                    |(i, f)| {
                                                        Some(i) != owner.face_index
                                                            && contains(f.bbox, q)
                                                    },
                                                )
                                                && !m
                                                    .owner(q)
                                                    .is_some_and(|i| Some(i) != owner.pose_index)
                                        },
                                    ))
                        });
                        if !points.iter().any(|pt| pt.point_kind == PointKind::Variable) {
                            reason = "all variable guides intersect protected material";
                            failures += 1;
                            continue;
                        }
                        if points.iter().any(|pt| pt.validate().is_err()) {
                            reason = "non-finite generated geometry";
                            failures += 1;
                            continue;
                        }
                        successes += 1;
                        let intensity = feature.intensity(raw);
                        let zone = result.zones.len();
                        let (mut guards, canvas_anchors) =
                            protection(&m, owner, feature, &points, &hands, active_face);
                        // Fixed points have final precedence in the recovered integer-key map.
                        points.retain(|pt| {
                            pt.point_kind == PointKind::Fixed
                                || !guards.iter().any(|g| {
                                    g.position[0] as i32 == pt.position[0] as i32
                                        && g.position[1] as i32 == pt.position[1] as i32
                                })
                        });
                        if !points.iter().any(|pt| pt.point_kind == PointKind::Variable) {
                            successes -= 1;
                            failures += 1;
                            reason = "all guides collide with fixed protection";
                            continue;
                        }
                        if intensity == 0.0 {
                            continue;
                        }
                        for pt in points.iter_mut().chain(&mut guards) {
                            pt.zone = zone;
                        }
                        result.zones.push(ZoneDescriptor {
                            feature_key: feature,
                            owner,
                            points,
                            guards,
                            canvas_anchors,
                            intensity,
                        });
                    }
                }
            }
        }
        if successes > 0 {
            reason = if failures > 0 {
                "available on some selected owners; unsupported owners skipped"
            } else {
                "available from measured mask/landmark guides"
            };
        }
        result.support.push(FeatureSupport {
            feature_key: feature,
            requested_value: raw,
            applicable: successes > 0,
            reason,
        });
    }
    result
}
