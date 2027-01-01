//! Original CPU height-item geometry, with a PixelMaster final affine sampler.
//!
//! Sources: height-items-v1/{calcOnePersonStretchItem,calcPartAngle,
//! calcStretchItems,rotateKeypointCoordinate,rotateBoundary,getAllPersonBoundary,
//! getPersonLength,calcPointLength,judgeAngleFit,runInner}.asm + data_receipt.json.
//! No claim of original photographic/shader parity: original rotate filtering and
//! 13-fetch shader sampling are not reproduced. HeightPlan supplies our one final
//! sample from the recovered integer rectangles, with no precision-gate changes.
//!
//! Parent supplies CURRENT, already-forwarded top-left BOUNDARY pose coordinates
//! [x,y,score]. Pose pixel-center indices must gain .5 before prior forwarding.
//! PG rows are [H-yTop,x,score], never [yTop,x,score]. After original row rotation,
//! HeightPlan's rectangle coordinate [x,y] is [canonical row1,canonical row0];
//! row0 remains a GPU boundary coordinate, NOT an assumed top-left/yDown axis.
//! Inverse rotates it back algebraically and only then applies yTop=H-yUp.

use super::body_shaping_geometry::{
    height_margin_allows, height_ratio, person_length_if_available, select_multi_stretch_item,
    GeometryError, PersonBounds, PersonLength, StretchItem,
};
use super::body_shaping_height::{
    calc_angle, eval_monotonic_11, HeightCase, HeightDisposition, HeightInput, HeightPlan,
    HeightWarpKernel,
};
use crate::pose::PoseInstance;
use std::fmt;

pub type HeightPose = [[f32; 3]; 17];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum HeightOrientation {
    Right = 0,
    Bottom = 1,
    Left = 2,
    Top = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrientedHeightStatus {
    Identity,
    Applicable(HeightCase),
    NotApplicable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeightPrepareErrorKind {
    InvalidInput,
    Unavailable,
}

#[derive(Debug, Clone, Copy)]
struct HeightItemError(GeometryError, HeightPrepareErrorKind);
impl From<GeometryError> for HeightItemError {
    fn from(error: GeometryError) -> Self {
        Self(error, HeightPrepareErrorKind::InvalidInput)
    }
}
fn unavailable(reason: &'static str) -> HeightItemError {
    HeightItemError(GeometryError(reason), HeightPrepareErrorKind::Unavailable)
}

/// Invalid input and unavailable geometry retain the original caller strength.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeightPrepareError {
    pub kind: HeightPrepareErrorKind,
    pub strength: f32,
    pub person_index: Option<usize>,
    pub reason: &'static str,
}
impl fmt::Display for HeightPrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.reason)
    }
}
impl std::error::Error for HeightPrepareError {}

#[derive(Debug, Clone)]
pub struct PreparedOrientedHeight {
    pub strength: f32,
    pub status: OrientedHeightStatus,
    pub reason: &'static str,
    pub orientation: HeightOrientation,
    /// Complete integer-source items, retained before selecting max start.
    pub items: Vec<StretchItem>,
    pub selected: StretchItem,
    pub plan: HeightPlan,
    canvas: [i32; 2],
}

/// No inference or pose mutation. Parent registers and consumes this module.
pub fn prepare_height(
    poses: &[PoseInstance],
    strength: f32,
    canvas: [u32; 2],
) -> Result<PreparedOrientedHeight, HeightPrepareError> {
    let points: Vec<_> = poses.iter().map(|pose| pose.keypoints).collect();
    NewHeightAdapter::prepare_top_left(&points, strength, canvas)
}

pub struct NewHeightAdapter;
impl NewHeightAdapter {
    /// Pure equivalent of prepare_height for CPU fixtures / already-forwarded rows.
    pub fn prepare_top_left(
        poses: &[HeightPose],
        strength: f32,
        canvas: [u32; 2],
    ) -> Result<PreparedOrientedHeight, HeightPrepareError> {
        let fail = |person_index, error: HeightItemError| HeightPrepareError {
            strength,
            person_index,
            reason: error.0 .0,
            kind: error.1,
        };
        // Float-backed shared pixel fields must represent every integer exactly.
        if canvas.iter().any(|&v| v == 0 || v > (1 << 24)) {
            return Err(fail(
                None,
                GeometryError("height canvas must fit exact positive f32 pixels").into(),
            ));
        }
        let canvas = canvas.map(|v| v as i32);
        let ratio = height_ratio(strength, poses.len()).map_err(|e| fail(None, e.into()))?;
        if poses.is_empty() {
            return Err(fail(
                None,
                unavailable("height needs at least one real pose"),
            ));
        }
        let mut pg = Vec::with_capacity(poses.len());
        for (i, pose) in poses.iter().enumerate() {
            if pose
                .iter()
                .any(|p| !p.iter().all(|v| v.is_finite()) || !(0.0..=1.0).contains(&p[2]))
            {
                return Err(fail(
                    Some(i),
                    GeometryError(
                        "height pose coordinates/scores must be finite with scores in [0,1]",
                    )
                    .into(),
                ));
            }
            pg.push(pose.map(|[x, y, score]| [canvas[1] as f32 - y, x, score]));
        }
        Self::prepare_pg(poses, &pg, strength, canvas, ratio).map_err(|(i, e)| fail(i, e))
    }

    fn prepare_pg(
        top_left_poses: &[HeightPose],
        poses: &[HeightPose],
        strength: f32,
        canvas: [i32; 2],
        ratio: f32,
    ) -> Result<PreparedOrientedHeight, (Option<usize>, HeightItemError)> {
        let mut max_length = 0.0_f32;
        let mut qualifying_points = 0;
        let mut items = Vec::with_capacity(poses.len());
        for (i, pose) in poses.iter().enumerate() {
            let length = person_length_if_available(canvas[0] as f32, canvas[1] as f32, pose)
                .map_err(|e| (Some(i), e.into()))?
                .ok_or((
                    Some(i),
                    unavailable(
                        "person length requires at least two nondegenerate qualifying points",
                    ),
                ))?;
            // Standing-pose gate (checked after integer/overflow validation above so malformed
            // numeric inputs still report InvalidInput rather than Unavailable).
            if !pose_eligible_for_height(&top_left_poses[i]) {
                return Err((
                    Some(i),
                    unavailable("height requires a standing full-body pose"),
                ));
            }
            max_length = max_length.max(length.length);
            qualifying_points += length.qualifying_points;
        }
        let original_boundary = all_person_boundary(poses, canvas).map_err(|e| (None, e.into()))?;
        if !height_margin_allows(
            canvas[0] as f32,
            canvas[1] as f32,
            original_boundary.bounds,
            max_length,
            original_boundary.bottom_out_edge,
        )
        .map_err(|e| (None, e.into()))?
        {
            return Err((None, unavailable("height original margins unavailable")));
        }
        for (i, pose) in poses.iter().enumerate() {
            items.push(
                calc_one_person_stretch_item_checked(canvas, pose, i).map_err(|e| (Some(i), e))?,
            );
        }
        if items
            .iter()
            .any(|item| item.orientation != items[0].orientation)
        {
            return Err((None, unavailable("multi-stretch orientations differ")));
        }
        let selected =
            *select_multi_stretch_item(poses.len(), &items).map_err(|e| (None, e.into()))?;
        let orientation = orientation(selected.orientation).map_err(|e| (None, e.into()))?;
        let boundary = rotate_boundary(original_boundary, orientation, canvas);
        let canonical_canvas = orientation.canonical_canvas(canvas);
        let plan = HeightPlan::new_bottom(HeightInput {
            canvas: canonical_canvas,
            selected,
            person: PersonLength {
                length: max_length,
                bounds: boundary.bounds,
                qualifying_points,
            },
            ratio,
            bottom_out_edge: boundary.bottom_out_edge,
        })
        .map_err(|e| (None, e.into()))?;
        let (status, reason) = match plan.disposition() {
            HeightDisposition::Identity => (
                OrientedHeightStatus::Identity,
                "zero effective height displacement",
            ),
            HeightDisposition::Applicable(case) => (
                OrientedHeightStatus::Applicable(case),
                "original height geometry; project final affine sampling",
            ),
            HeightDisposition::NotApplicable(reason) => (
                OrientedHeightStatus::NotApplicable,
                match reason {
                    super::body_shaping_height::HeightNotApplicable::MarginUnavailable => {
                        "height rotated margins unavailable"
                    }
                    super::body_shaping_height::HeightNotApplicable::FlatMarginUnavailable => {
                        "height flat margins unavailable"
                    }
                    super::body_shaping_height::HeightNotApplicable::InvalidRectangle {
                        ..
                    } => "height original rectangle is invalid",
                    super::body_shaping_height::HeightNotApplicable::EmptyIntermediate {
                        ..
                    } => "height original intermediate has no area",
                },
            ),
        };
        Ok(PreparedOrientedHeight {
            strength,
            status,
            reason,
            orientation,
            items,
            selected,
            plan,
            canvas,
        })
    }
}

fn orientation(code: i32) -> Result<HeightOrientation, GeometryError> {
    match code {
        0 => Ok(HeightOrientation::Right),
        1 => Ok(HeightOrientation::Bottom),
        2 => Ok(HeightOrientation::Left),
        3 => Ok(HeightOrientation::Top),
        _ => Err(GeometryError("height direction is outside original enum")),
    }
}

impl HeightOrientation {
    pub fn canonical_canvas(self, [w, h]: [i32; 2]) -> [i32; 2] {
        match self {
            Self::Right | Self::Left => [h, w],
            _ => [w, h],
        }
    }

    /// Original rotateKeypointCoordinate, operating on PG [yUp,x] rows.
    pub fn rotate_row(self, [y, x]: [f32; 2], [w, h]: [i32; 2]) -> [f32; 2] {
        match self {
            Self::Right => [x, h as f32 - y],
            Self::Bottom => [y, x],
            Self::Left => [w as f32 - x, y],
            Self::Top => [h as f32 - y, w as f32 - x],
        }
    }

    /// Continuous source top-left boundary -> original GPU rectangle coordinates.
    fn to_rectangle(self, [x, y]: [f64; 2], [w, h]: [i32; 2]) -> [f64; 2] {
        let (w, h) = (f64::from(w), f64::from(h));
        let y_up = h - y;
        match self {
            Self::Right => [h - y_up, x],
            Self::Bottom => [x, y_up],
            Self::Left => [y_up, w - x],
            Self::Top => [w - x, h - y_up],
        }
    }
    fn source_top_left(self, [x, y]: [f64; 2], [w, h]: [i32; 2]) -> [f64; 2] {
        let (w, h) = (f64::from(w), f64::from(h));
        match self {
            Self::Right => [y, x],
            Self::Bottom => [x, h - y],
            Self::Left => [w - y, h - x],
            Self::Top => [w - x, y],
        }
    }
}

impl PreparedOrientedHeight {
    pub fn reason(&self) -> &'static str {
        self.reason
    }

    /// Original GPU-rectangle inverse followed by algebraic source TL restoration.
    /// None means KEEP ORIGINAL, including unavailable / cropped-out regions.
    pub fn inverse_source_top_left(&self, point: [f64; 2]) -> Option<[f64; 2]> {
        let canonical = self.orientation.to_rectangle(point, self.canvas);
        let source = self.plan.inverse_boundary(canonical)?;
        Some(self.orientation.source_top_left(source, self.canvas))
    }
    pub fn inverse_top_left(&self, point: [f32; 2]) -> Option<[f32; 2]> {
        self.inverse_source_top_left(point.map(f64::from))
            .map(|p| p.map(|v| v as f32))
    }
    /// Integer pixel-center indices explicitly gain/lose .5 on BOTH ends.
    pub fn inverse_pixel_center(&self, [x, y]: [f64; 2]) -> Option<[f64; 2]> {
        self.inverse_source_top_left([x + 0.5, y + 0.5])
            .map(|[x, y]| [x - 0.5, y - 0.5])
    }
    pub fn forward_top_left(&self, point: [f32; 2]) -> Option<[f32; 2]> {
        self.forward_source_top_left(point.map(f64::from))
            .map(|p| p.map(|v| v as f32))
    }
    /// Algebraic inverse of the SAME HeightPlan affine unit, with no resampling.
    pub fn forward_source_top_left(&self, point: [f64; 2]) -> Option<[f64; 2]> {
        let source = self.orientation.to_rectangle(point, self.canvas);
        let [x, y] = source;
        let [w, h] = self.plan.input().canvas.map(f64::from);
        let m = self.plan.metrics();
        let out = match self.plan.warp_kernel() {
            HeightWarpKernel::VerticalStrip(s) => {
                let d1 = s.head_band - s.delta;
                let d2 = s.stretch_start - s.delta;
                let d3 = s.ankle_y;
                let dst_y = if y <= s.head_band {
                    if s.head_band <= 1e-6 {
                        y
                    } else {
                        y * d1 / s.head_band
                    }
                } else if y <= s.stretch_start {
                    y - s.delta
                } else if y <= s.ankle_y {
                    let src_span = (s.ankle_y - s.stretch_start).max(1e-6);
                    d2 + (y - s.stretch_start) * (d3 - d2) / src_span
                } else {
                    y
                };
                [x, dst_y]
            }
            HeightWarpKernel::Lattice11(lat) => [
                eval_monotonic_11(&lat.x_dst, (x / w).clamp(0.0, 1.0)) * w,
                eval_monotonic_11(&lat.y_dst, (y / h).clamp(0.0, 1.0)) * h,
            ],
            HeightWarpKernel::Legacy => match self.plan.disposition() {
                HeightDisposition::Identity => source,
                HeightDisposition::NotApplicable(_) => return None,
                HeightDisposition::Applicable(HeightCase::TopMargin) => [
                    x,
                    if y < f64::from(m.start) {
                        y - f64::from(m.resized_length - m.length)
                    } else {
                        h - f64::from(m.resized_length)
                            + (y - f64::from(m.start)) * f64::from(m.resized_length)
                                / f64::from(m.length)
                    },
                ],
                HeightDisposition::Applicable(HeightCase::CombinedMargins) => [
                    x,
                    if y < f64::from(m.start) {
                        y - f64::from(m.top)
                    } else {
                        h - f64::from(m.length + m.top)
                            + (y - f64::from(m.start)) * f64::from(m.length + m.top)
                                / f64::from(m.length)
                    },
                ],
                HeightDisposition::Applicable(HeightCase::ScaleAndRestore) => {
                    let f = m.flat?;
                    let sx = x * f64::from(f.width) / w;
                    let sy = y * f64::from(f.height) / h;
                    let x = if sx < f64::from(f.left) {
                        sx * f64::from(f.out_left) / f64::from(f.left)
                    } else if sx < f64::from(f.width - f.right) {
                        f64::from(f.out_left) + sx - f64::from(f.left)
                    } else if f.right > 0 {
                        w - f64::from(f.out_right)
                            + (sx - f64::from(f.width - f.right)) * f64::from(f.out_right)
                                / f64::from(f.right)
                    } else {
                        w
                    };
                    let y = if sy < f64::from(f.a) {
                        sy
                    } else {
                        f64::from(f.f)
                            + (sy - f64::from(f.a)) * (h - f64::from(f.f)) / f64::from(f.b)
                    };
                    [x, y]
                }
            },
        };
        let check = self.plan.inverse_boundary(out)?;
        if check
            .iter()
            .zip(source.iter())
            .any(|(a, b)| !b.is_finite() || (a - b).abs() > 1e-7)
        {
            return None;
        }
        Some(self.orientation.source_top_left(out, self.canvas))
    }
}

const HEIGHT_BOUNDARY_CONF: f32 = 0.5;

fn has_boundary_ankle(pose: &HeightPose) -> bool {
    pose[15][2] >= HEIGHT_BOUNDARY_CONF || pose[16][2] >= HEIGHT_BOUNDARY_CONF
}

fn pose_eligible_for_height(pose: &HeightPose) -> bool {
    const CONF: f32 = 0.35;
    // At least one ankle must survive all_person_boundary. Otherwise a low wrist
    // or hip can become the floor of the stretch on a cropped portrait.
    if !has_boundary_ankle(pose) {
        return false;
    }
    // Check skeleton bounding box aspect ratio (reject wide seated/reclining clumps).
    let mut min_x = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for k in pose {
        if k[2] >= CONF {
            min_x = min_x.min(k[0]);
            max_x = max_x.max(k[0]);
            min_y = min_y.min(k[1]);
            max_y = max_y.max(k[1]);
        }
    }
    let bw = (max_x - min_x).max(1.0);
    let bh = (max_y - min_y).max(1.0);
    // Reject only when nearly upright AND aspect ratio is wider than tall by 1.4x.
    let angle_deg = |u: [f32; 2], v: [f32; 2]| -> f32 {
        let nu = u[0].hypot(u[1]);
        let nv = v[0].hypot(v[1]);
        if nu < 1e-4 || nv < 1e-4 {
            return 180.0;
        }
        ((u[0] * v[0] + u[1] * v[1]) / (nu * nv))
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    };
    let sub = |a: [f32; 2], b: [f32; 2]| [a[0] - b[0], a[1] - b[1]];
    let dist = |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]).hypot(a[1] - b[1]);
    if [5, 6, 11, 12].iter().all(|&i| pose[i][2] >= CONF) {
        let msh = [
            0.5 * (pose[5][0] + pose[6][0]),
            0.5 * (pose[5][1] + pose[6][1]),
        ];
        let mhp = [
            0.5 * (pose[11][0] + pose[12][0]),
            0.5 * (pose[11][1] + pose[12][1]),
        ];
        let torso_vec = sub(mhp, msh);
        let torso_len = torso_vec[0].hypot(torso_vec[1]);
        if torso_len < 1e-3 {
            return false;
        }
        let upright = torso_vec[1].abs() >= torso_vec[0].abs();
        if upright && bw / bh >= 1.40 {
            return false;
        }
        if [13, 14, 15, 16].iter().all(|&i| pose[i][2] >= CONF) {
            let lh = [pose[11][0], pose[11][1]];
            let rh = [pose[12][0], pose[12][1]];
            let lk = [pose[13][0], pose[13][1]];
            let rk = [pose[14][0], pose[14][1]];
            let la = [pose[15][0], pose[15][1]];
            let ra = [pose[16][0], pose[16][1]];
            let lk_ang = angle_deg(sub(lh, lk), sub(la, lk));
            let rk_ang = angle_deg(sub(rh, rk), sub(ra, rk));
            let inter_thigh = angle_deg(sub(lk, lh), sub(rk, rh));
            // Bilateral bent knees or deeply crouched knee => seated/squatting.
            // Allow one-knee-bent standing fashion poses when one leg is straight weight-bearing
            // (max >= 155° and min >= 75°).
            if lk_ang < 142.0 && rk_ang < 142.0 {
                return false;
            }
            let max_k = lk_ang.max(rk_ang);
            let min_k = lk_ang.min(rk_ang);
            if min_k < 95.0 && !(max_k >= 155.0 && min_k >= 75.0) {
                return false;
            }
            if inter_thigh > 60.0 && lk_ang < 125.0 && rk_ang < 125.0 {
                return false;
            }
            // Foreshortened-thigh seated gate (frontal seated poses collapse femur projection).
            let u_axis = [torso_vec[0] / torso_len, torso_vec[1] / torso_len];
            let avg_thigh = 0.5 * (dist(lh, lk) + dist(rh, rk));
            let avg_calf = 0.5 * (dist(lk, la) + dist(rk, ra));
            let proj = |a: [f32; 2], b: [f32; 2]| (b[0] - a[0]) * u_axis[0] + (b[1] - a[1]) * u_axis[1];
            let avg_thigh_along = 0.5 * (proj(lh, lk) + proj(rh, rk));
            let avg_calf_along = 0.5 * (proj(lk, la) + proj(rk, ra));
            if avg_thigh_along <= 0.0 || avg_calf_along <= 0.0 {
                return false;
            }
            if avg_calf > 1e-3
                && (avg_thigh / avg_calf) < 0.72
                && (avg_thigh_along / torso_len) < 0.65
            {
                return false;
            }
        }
    }
    true
}

fn integer(value: f32) -> Result<i32, GeometryError> {
    let v = f64::from(value).trunc();
    if !v.is_finite() || v < f64::from(i32::MIN) || v > f64::from(i32::MAX) {
        Err(GeometryError("height source int32 conversion overflow"))
    } else {
        Ok(v as i32)
    }
}

/// calcPointLength@1a9090e..975: f32 differences/squares/sum, double sqrt, int.
fn point_length(p: &HeightPose, a: usize, b: usize, threshold: f32) -> Result<i32, GeometryError> {
    if p[a][2] < threshold || p[b][2] < threshold {
        return Ok(-1);
    }
    let dy = (p[a][0] - p[b][0]).abs();
    let dx = (p[a][1] - p[b][1]).abs();
    if dx == 0.0 && dy == 0.0 {
        return Ok(-1);
    }
    let square = dy * dy + dx * dx;
    let value = f64::from(square).sqrt().trunc();
    if !value.is_finite() || value > f64::from(i32::MAX) {
        return Err(GeometryError("height point length overflow"));
    }
    Ok(value as i32)
}

/// Strict score >.5 is used ONLY by the complete-calf direction branch.
fn angle_direction(angle: f32) -> Result<HeightOrientation, HeightItemError> {
    if !angle.is_finite() {
        return Err(GeometryError("height direction angle must be finite").into());
    }
    if angle < 0.0 {
        return Err(unavailable("height direction angle is degenerate"));
    }
    let remainder = integer(angle)? % 90;
    if remainder > 38 && 90 - remainder > 38 {
        return Err(unavailable(
            "height direction angle is in rejected 39..51 sector",
        ));
    }
    orientation(integer((angle + 38.0_f32) / 90.0_f32)? % 4).map_err(Into::into)
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct Part {
    from: usize,
    angle: f32,
    boundaries: [i32; 4],
}
fn part(p: &HeightPose, from: usize, to: usize) -> Result<Option<Part>, GeometryError> {
    if p[from][2] < 0.5 || p[to][2] < 0.5 {
        return Ok(None);
    }
    let a = p[from];
    let b = p[to];
    let angle = calc_angle([a[1], a[0]], [b[1], b[0]])?;
    if angle < 0.0 {
        return Ok(None);
    }
    Ok(Some(Part {
        from,
        angle,
        boundaries: [
            integer(a[1].max(b[1]))?,
            integer(a[0].max(b[0]))?,
            integer(a[1].min(b[1]))?,
            integer(a[0].min(b[0]))?,
        ],
    }))
}

/// Native StretchItem is int orientation@10/start@14/end@18/person_index@1c.
/// Shared StretchItem holds these exactly representable integer pixel values.
pub fn calc_one_person_stretch_item(
    canvas: [i32; 2],
    pose: &HeightPose,
    person_index: usize,
) -> Result<StretchItem, GeometryError> {
    calc_one_person_stretch_item_checked(canvas, pose, person_index).map_err(|error| error.0)
}

fn calc_one_person_stretch_item_checked(
    canvas: [i32; 2],
    pose: &HeightPose,
    person_index: usize,
) -> Result<StretchItem, HeightItemError> {
    if !pose.iter().flatten().all(|v| v.is_finite()) {
        return Err(GeometryError("height PG pose must be finite").into());
    }
    if pose[11][2] < 0.5 && pose[12][2] < 0.5 {
        return Err(unavailable("height needs at least one hip score >=.5"));
    }
    let length = person_length_if_available(canvas[0] as f32, canvas[1] as f32, pose)?
        .ok_or_else(|| {
            unavailable("person length requires at least two nondegenerate qualifying points")
        })?
        .length;
    let direction = if (13..=16).all(|i| pose[i][2] > 0.5) {
        let knee_angle = |hip: usize, knee: usize, ankle: usize| -> Option<f32> {
            if pose[hip][2] < 0.5 {
                return None;
            }
            let u = [pose[hip][1] - pose[knee][1], pose[hip][0] - pose[knee][0]];
            let v = [
                pose[ankle][1] - pose[knee][1],
                pose[ankle][0] - pose[knee][0],
            ];
            let nu = u[0].hypot(u[1]);
            let nv = v[0].hypot(v[1]);
            if nu < 1e-4 || nv < 1e-4 {
                return None;
            }
            Some(
                ((u[0] * v[0] + u[1] * v[1]) / (nu * nv))
                    .clamp(-1.0, 1.0)
                    .acos()
                    .to_degrees(),
            )
        };
        let lk_ang = knee_angle(11, 13, 15);
        let rk_ang = knee_angle(12, 14, 16);
        let left_res = angle_direction(calc_angle(
            [pose[13][1], pose[13][0]],
            [pose[15][1], pose[15][0]],
        )?);
        let right_res = angle_direction(calc_angle(
            [pose[14][1], pose[14][0]],
            [pose[16][1], pose[16][0]],
        )?);
        let (direction, selected_left) = match (left_res, right_res) {
            (Ok(left), Ok(right)) => {
                if left == right {
                    (right, false)
                } else if (left as i32 - right as i32).abs() == 2 {
                    match (lk_ang, rk_ang) {
                        (Some(lk), Some(rk)) if lk >= 155.0 && (75.0..130.0).contains(&rk) => {
                            (left, true)
                        }
                        (Some(lk), Some(rk)) if rk >= 155.0 && (75.0..130.0).contains(&lk) => {
                            (right, false)
                        }
                        _ => return Err(unavailable("height calf directions are opposite")),
                    }
                } else {
                    let ll = point_length(pose, 11, 15, 0.5)?;
                    let rl = point_length(pose, 12, 16, 0.5)?;
                    if ll <= 0 && rl <= 0 {
                        return Err(unavailable("height neither hip-ankle length is valid"));
                    }
                    if ll > 0 && (rl <= 0 || ll > rl) {
                        (left, true)
                    } else {
                        (right, false)
                    }
                }
            }
            // One-knee-bent standing fashion pose: if the bent leg's calf falls into the
            // diagonal 39..=51 sector, fall back to the straight weight-bearing leg's calf.
            (Ok(left), Err(err)) => match (lk_ang, rk_ang) {
                (Some(lk), Some(rk)) if lk >= 155.0 && (75.0..130.0).contains(&rk) => (left, true),
                _ => return Err(err),
            },
            (Err(err), Ok(right)) => match (lk_ang, rk_ang) {
                (Some(lk), Some(rk)) if rk >= 155.0 && (75.0..130.0).contains(&lk) => (right, false),
                _ => return Err(err),
            },
            (Err(err), Err(_)) => return Err(err),
        };
        let (hip, ankle) = if selected_left { (11, 15) } else { (12, 16) };
        let axis = if matches!(
            direction,
            HeightOrientation::Right | HeightOrientation::Left
        ) {
            1
        } else {
            0
        };
        let leg_height = integer((pose[ankle][axis] - pose[hip][axis]).abs())? as f32;
        if leg_height / length < 0.20_f32 {
            return Err(unavailable(
                "height selected leg height is below .20 person length",
            ));
        }
        direction
    } else {
        // Native fallback uses real nose->BOTH hips at threshold .0001, followed
        // by shoulder/hip midpoints; no substitute knee/ankle or fixed hip ratio.
        let left = point_length(pose, 0, 11, 0.0001_f32)?;
        let right = point_length(pose, 0, 12, 0.0001_f32)?;
        if left < 0 || right < 0 || (left as f32 / length) < 0.20 || (right as f32 / length) < 0.20
        {
            return Err(unavailable(
                "height missing-calf fallback needs real nose-to-both-hip distances >=.20 length",
            ));
        }
        let midpoint = |a: usize, b: usize| {
            [
                (pose[a][1] + pose[b][1]) * 0.5_f32,
                (pose[a][0] + pose[b][0]) * 0.5_f32,
            ]
        };
        angle_direction(calc_angle(midpoint(5, 6), midpoint(11, 12))?)?
    };
    let mut rotated = *pose;
    for p in &mut rotated {
        let row = direction.rotate_row([p[0], p[1]], canvas);
        p[0] = row[0];
        p[1] = row[1];
    }
    let mut fit = Vec::new();
    let mut unfit = Vec::new();
    let (mut left_calf, mut right_calf) = (false, false);
    for from in [5, 6, 7, 8, 11, 12, 13, 14] {
        if let Some(p) = part(&rotated, from, from + 2)? {
            left_calf |= from == 13;
            right_calf |= from == 14;
            if integer((p.angle - 90.0_f32).abs())? <= 38 {
                fit.push(p);
            } else {
                unfit.push(p);
            }
        }
    }
    if left_calf && right_calf && (rotated[15][0] - rotated[16][0]).abs() / length > 0.15_f32 {
        // 1a8fe4e..91 appends the knee bridge regardless of calcPartAngle's bool.
        unfit.push(part(&rotated, 14, 13)?.unwrap_or(Part {
            from: 0,
            angle: 0.0,
            boundaries: [0; 4],
        }));
    }
    if fit.is_empty() && unfit.is_empty() {
        return Err(unavailable("height has no real usable segments"));
    }
    let raw_start = if unfit.is_empty() {
        part(&rotated, 5, 6)?
            .ok_or_else(|| unavailable("height shoulder boundary is unavailable"))?
            .boundaries[1]
    } else {
        let bad = unfit.iter().map(|p| p.boundaries[1]).max().unwrap();
        if !fit.is_empty() {
            if unfit.iter().any(|p| p.from == 13) && unfit.iter().any(|p| p.from == 14) {
                return Err(unavailable("height both calves are unfit"));
            }
            let good = fit.iter().map(|p| p.boundaries[1]).max().unwrap();
            if left_calf || right_calf {
                if bad > good
                    || (good as f32 - bad as f32)
                        < direction.canonical_canvas(canvas)[1] as f32 * 0.07_f32
                {
                    return Err(unavailable(
                        "height calf boundary separation is below .07 extent",
                    ));
                }
            }
        }
        bad
    };
    let end = direction.canonical_canvas(canvas)[1];
    let minimum = integer(end as f32 * 0.05_f32)?;
    if i64::from(end) - i64::from(raw_start) <= i64::from(minimum) {
        return Err(unavailable(
            "height remaining stretch interval is not >trunc(.05 extent)",
        ));
    }
    let start = raw_start
        .checked_sub(integer(end as f32 * -0.05_f32)?)
        .ok_or(GeometryError("height start bias overflow"))?;
    Ok(StretchItem {
        start: start as f32,
        end: end as f32,
        orientation: direction as i32,
        index: person_index,
    })
}

#[derive(Debug, Clone, Copy)]
struct Boundary {
    bounds: PersonBounds,
    bottom_out_edge: bool,
}
fn all_person_boundary(poses: &[HeightPose], canvas: [i32; 2]) -> Result<Boundary, GeometryError> {
    let mut bounds = PersonBounds {
        min_x: canvas[0] as f32,
        max_x: 0.0,
        min_y: canvas[1] as f32,
        max_y: 0.0,
    };
    let mut bottom_out_edge = false;
    for pose in poses {
        // getAllPersonBoundary@1a91bf2..c41 overwrites; it does NOT OR people.
        bottom_out_edge = !has_boundary_ankle(pose);
        for &[y, x, score] in pose {
            if score < HEIGHT_BOUNDARY_CONF {
                continue;
            }
            let (x, y) = (integer(x)? as f32, integer(y)? as f32);
            // Unlike getPersonLength, this max has NO canvas upper bound.
            bounds.max_x = bounds.max_x.max(x);
            bounds.max_y = bounds.max_y.max(y);
            if x > 0.0 {
                bounds.min_x = bounds.min_x.min(x);
            }
            if y > 0.0 {
                bounds.min_y = bounds.min_y.min(y);
            }
        }
    }
    Ok(Boundary {
        bounds,
        bottom_out_edge,
    })
}
fn rotate_boundary(source: Boundary, direction: HeightOrientation, canvas: [i32; 2]) -> Boundary {
    let b = source.bounds;
    let [w, h] = canvas.map(|v| v as f32);
    // Literal original anomalous fields, never a generic four-corner bbox rotate.
    let bounds = match direction {
        HeightOrientation::Right => PersonBounds {
            min_x: h - b.max_y,
            max_x: h - b.min_y,
            min_y: b.min_x,
            max_y: b.max_y,
        },
        HeightOrientation::Bottom => return source,
        HeightOrientation::Left => PersonBounds {
            min_x: b.min_y,
            max_x: b.max_y,
            min_y: w - b.max_x,
            max_y: w - b.min_x,
        },
        HeightOrientation::Top => PersonBounds {
            min_x: b.min_x,
            max_x: b.max_x,
            min_y: h - b.max_y,
            max_y: h - b.min_y,
        },
    };
    Boundary {
        bounds,
        bottom_out_edge: false,
    }
}

#[cfg(test)]
mod tests {
    use super::super::body_shaping_geometry::person_length;
    use super::*;

    fn bottom_pose() -> HeightPose {
        let mut p = [[0.0; 3]; 17];
        for (i, [y, x]) in [
            (0, [100.0, 500.0]),
            (5, [200.0, 400.0]),
            (6, [200.0, 600.0]),
            (7, [300.0, 350.0]),
            (8, [300.0, 650.0]),
            (9, [400.0, 300.0]),
            (10, [400.0, 700.0]),
            (11, [500.0, 450.0]),
            (12, [500.0, 550.0]),
            (13, [650.0, 450.0]),
            (14, [650.0, 550.0]),
            (15, [850.0, 460.0]),
            (16, [850.0, 560.0]),
        ] {
            p[i] = [y, x, 1.0];
        }
        p
    }
    fn top_left(p: HeightPose, h: f32) -> HeightPose {
        p.map(|[y, x, s]| [x, h - y, s])
    }
    fn oriented(p: HeightPose, d: HeightOrientation, [w, h]: [i32; 2]) -> HeightPose {
        p.map(|[y, x, s]| match d {
            HeightOrientation::Right => [h as f32 - x, y, s],
            HeightOrientation::Bottom => [y, x, s],
            HeightOrientation::Left => [x, w as f32 - y, s],
            HeightOrientation::Top => [h as f32 - y, w as f32 - x, s],
        })
    }
    fn prepare(p: HeightPose, strength: f32) -> PreparedOrientedHeight {
        NewHeightAdapter::prepare_top_left(&[top_left(p, 1000.0)], strength, [1000, 1000]).unwrap()
    }
    fn close(a: [f64; 2], b: [f64; 2]) {
        for (a, b) in a.into_iter().zip(b) {
            assert!((a - b).abs() < 1e-7, "{a} != {b}");
        }
    }

    #[test]
    fn complete_pose_all_four_directions_use_the_same_recovered_unit() {
        for d in [
            HeightOrientation::Right,
            HeightOrientation::Bottom,
            HeightOrientation::Left,
            HeightOrientation::Top,
        ] {
            let pg = oriented(bottom_pose(), d, [1000, 1000]);
            let prepared = prepare(pg, 100.0);
            assert_eq!(prepared.orientation, d);
            assert_eq!(
                (prepared.selected.start, prepared.selected.end),
                (250.0, 1000.0)
            );
            assert!(matches!(
                prepared.status,
                OrientedHeightStatus::Applicable(_)
            ));
            // Explicit chain through PG row rotation, GPU rectangle, and inverse.
            for point in [[200.5, 300.5], [500.0, 500.0], [800.0, 800.0]] {
                let rectangle = d.to_rectangle(point, [1000, 1000]);
                let direct = prepared.plan.inverse_boundary(rectangle).unwrap();
                let mapped = prepared.inverse_source_top_left(point).unwrap();
                close(mapped, d.source_top_left(direct, [1000, 1000]));
                close(prepared.forward_source_top_left(mapped).unwrap(), point);
            }
        }
        // A real upright top-left pose maps to TOP for these non-axis calves.
        let upright = top_left(
            oriented(bottom_pose(), HeightOrientation::Top, [1000, 1000]),
            1000.0,
        );
        assert!(upright[0][1] < upright[15][1]);
        assert_eq!(
            NewHeightAdapter::prepare_top_left(&[upright], 100.0, [1000, 1000])
                .unwrap()
                .orientation,
            HeightOrientation::Top
        );
    }

    #[test]
    fn non_square_row_rotations_have_explicit_canvas_and_algebraic_inverse() {
        let dims = [1200, 900];
        let row = [250.0, 410.0];
        for (d, expected, size) in [
            (HeightOrientation::Right, [410.0, 650.0], [900, 1200]),
            (HeightOrientation::Bottom, [250.0, 410.0], [1200, 900]),
            (HeightOrientation::Left, [790.0, 250.0], [900, 1200]),
            (HeightOrientation::Top, [650.0, 790.0], [1200, 900]),
        ] {
            assert_eq!(d.rotate_row(row, dims), expected);
            assert_eq!(d.canonical_canvas(dims), size);
            let rectangle = d.to_rectangle([410.0, 650.0], dims);
            close(rectangle, [f64::from(expected[1]), f64::from(expected[0])]);
            close(d.source_top_left(rectangle, dims), [410.0, 650.0]);
        }
    }

    #[test]
    fn angle_rejection_and_fit_keep_truncation_strict_boundaries() {
        for quadrant in 0..4 {
            for offset in 0..90 {
                let a = (quadrant * 90 + offset) as f32;
                let d = angle_direction(a);
                assert_eq!(d.is_err(), (39..=51).contains(&offset), "angle={a}");
                if let Ok(d) = d {
                    assert_eq!(d as i32, (((a + 38.0) / 90.0).trunc() as i32) % 4);
                }
            }
        }
        assert!(angle_direction(38.999).is_ok());
        assert!(angle_direction(51.999).is_err());
        assert!(angle_direction(52.0).is_ok());
        assert!(angle_direction(-1.0).is_err());
        // calcAngle takes [row1,row0], preserving its original axis anomaly.
        let mut p = bottom_pose();
        p[15] = [850.0, 450.0, 1.0];
        assert_eq!(part(&p, 13, 15).unwrap().unwrap().angle, 90.0);
        p[15] = [850.0, 650.0, 1.0];
        assert_eq!(part(&p, 13, 15).unwrap().unwrap().angle, 45.0);
        assert!(calc_one_person_stretch_item([1000, 1000], &p, 0).is_err());
    }

    #[test]
    fn missing_calf_uses_real_nose_hips_and_midpoints() {
        let mut p = bottom_pose();
        for row in &mut p[13..=16] {
            row[2] = 0.0;
        }
        let item = calc_one_person_stretch_item([1000, 1000], &p, 0).unwrap();
        assert_eq!((item.orientation, item.start), (1, 250.0));
        let saved = p;
        p[0][2] = 0.0;
        assert!(calc_one_person_stretch_item([1000, 1000], &p, 0)
            .unwrap_err()
            .0
            .contains("nose"));
        p = saved;
        p[12][2] = 0.00009;
        assert!(calc_one_person_stretch_item([1000, 1000], &p, 0).is_err());
        p[12][2] = 0.0001;
        assert!(calc_one_person_stretch_item([1000, 1000], &p, 0).is_ok());
        p = saved;
        p[0] = [499.0, 500.0, 1.0];
        assert!(calc_one_person_stretch_item([1000, 1000], &p, 0).is_err());
        p = saved;
        // Torso midpoint points along RIGHT, unlike the original upright hips.
        p[5] = [500.0, 200.0, 1.0];
        p[6] = [500.0, 300.0, 1.0];
        let result = calc_one_person_stretch_item([1000, 1000], &p, 0).unwrap();
        assert_eq!(result.orientation, HeightOrientation::Right as i32);
    }

    #[test]
    fn calf_direction_ties_choose_right_and_opposites_are_rejected() {
        let mut p = bottom_pose();
        // Same direction skips hip->ankle comparison and always checks right.
        p[12][0] = 800.0;
        assert!(calc_one_person_stretch_item([1000, 1000], &p, 0)
            .unwrap_err()
            .0
            .contains(".20"));
        p = bottom_pose();
        // Left BOTTOM vs right TOP, with a non-axis negative-dy calf.
        p[16] = [450.0, 560.0, 1.0];
        assert_eq!(
            calc_one_person_stretch_item([1000, 1000], &p, 0)
                .unwrap_err()
                .0,
            "height calf directions are opposite"
        );
        // Adjacent directions: equal truncated hip->ankle lengths choose right.
        // Keep shoulders/arms unavailable: this isolates direction/leg selection
        // and leaves only right-oriented real hip/knee/ankle segments.
        let mut p = [[0.0; 3]; 17];
        p[0] = [100.0, 100.0, 1.0];
        p[11] = [500.0, 700.0, 1.0];
        p[13] = [650.0, 700.0, 1.0];
        p[15] = [800.0, 700.0, 1.0];
        p[12] = [500.0, 500.0, 1.0];
        p[14] = [500.0, 650.0, 1.0];
        p[16] = [500.0, 800.0, 1.0];
        // No shoulders: native selection still runs, then rejects no shoulder if
        // all fit. Here both real left parts are unfit so a raw boundary exists.
        let item = calc_one_person_stretch_item([1000, 1000], &p, 0).unwrap();
        assert_eq!(item.orientation, HeightOrientation::Right as i32);
        p[15][0] = 801.0;
        let item = calc_one_person_stretch_item([1000, 1000], &p, 0).unwrap();
        assert_eq!(item.orientation, HeightOrientation::Bottom as i32);
    }

    #[test]
    fn source_score_half_and_zero_coordinate_rules_are_distinct() {
        let mut p = bottom_pose();
        p[15][2] = 0.5;
        p[0][2] = 0.0;
        // Half-score is enough for a Part, but NOT complete-calf direction.
        assert!(part(&p, 13, 15).unwrap().is_some());
        assert!(calc_one_person_stretch_item([1000, 1000], &p, 0).is_err());
        p[15][2] = f32::from_bits(0x3f000001);
        assert!(calc_one_person_stretch_item([1000, 1000], &p, 0).is_ok());
        let raw = person_length(
            1000.0,
            1000.0,
            &[[0.0, 0.0, 0.5], [20.9, 10.9, 0.5], [180.9, 90.9, 0.5]],
        )
        .unwrap();
        assert_eq!(raw.length, 178.0);
        assert_eq!(raw.bounds.min_x, 10.0);
        assert_eq!(raw.bounds.min_y, 20.0);
        // These integer extrema distinguish double sqrt from f32 hypot.
        assert_eq!(
            person_length(10_000.0, 5000.0, &[[1.0, 1.0, 0.5], [4318.0, 8636.0, 0.5]])
                .unwrap()
                .length,
            9653.0
        );
    }

    #[test]
    fn two_calves_bridge_and_separation_follow_native_max_not_min() {
        let mut p = bottom_pose();
        // Horizontal forearm is unfit: its MAX row0=300 becomes raw start.
        p[9] = [300.0, 300.0, 1.0];
        let item = calc_one_person_stretch_item([1000, 1000], &p, 0).unwrap();
        assert_eq!(item.start, 350.0);
        // Another unfit boundary is higher: MAX wins.
        p[10] = [400.0, 800.0, 1.0];
        p[8] = [400.0, 650.0, 1.0];
        assert_eq!(
            calc_one_person_stretch_item([1000, 1000], &p, 0)
                .unwrap()
                .start,
            450.0
        );
        // .15 ankle difference appends the 14->13 knee bridge to unfit.
        p = bottom_pose();
        p[15][0] = 800.0;
        p[16][0] = 990.0;
        let bridge = calc_one_person_stretch_item([1000, 1000], &p, 0).unwrap();
        assert_eq!(bridge.start, 700.0);
        // Only 50px from max unfit to max fit: native .07*1000 rejects.
        p = bottom_pose();
        p[7] = [800.0, 350.0, 1.0];
        p[9] = [800.0, 300.0, 1.0];
        assert!(calc_one_person_stretch_item([1000, 1000], &p, 0).is_err());
        p[7][0] = 780.0;
        p[9][0] = 780.0;
        assert_eq!(
            calc_one_person_stretch_item([1000, 1000], &p, 0)
                .unwrap()
                .start,
            830.0
        );
        // L=800 and ankle difference=120: .15 equality does not add a bridge.
        p = bottom_pose();
        for row in &mut p {
            row[1] = 500.0;
        }
        p[5][1] = 490.0;
        p[6][1] = 510.0;
        p[15][0] = 780.0;
        p[16][0] = 900.0;
        assert_eq!(person_length(1000.0, 1000.0, &p).unwrap().length, 800.0);
        assert_eq!(
            calc_one_person_stretch_item([1000, 1000], &p, 0)
                .unwrap()
                .start,
            250.0
        );
        p[15][0] = 779.99;
        // Native appends the default zero-boundary BodyPart when knees coincide.
        assert_eq!(
            calc_one_person_stretch_item([1000, 1000], &p, 0)
                .unwrap()
                .start,
            50.0
        );
    }

    #[test]
    fn uniform_multi_direction_max_start_and_first_tie() {
        let p = bottom_pose();
        let mut raised = p;
        raised[5][0] += 30.0;
        raised[6][0] += 30.0;
        let poses = [
            top_left(p, 1000.0),
            top_left(raised, 1000.0),
            top_left(raised, 1000.0),
        ];
        let plan = NewHeightAdapter::prepare_top_left(&poses, 1.0, [1000, 1000]).unwrap();
        assert_eq!(plan.items.len(), 3);
        assert_eq!((plan.selected.start, plan.selected.index), (280.0, 1));
        assert_eq!(
            plan.plan.input().ratio.to_bits(),
            height_ratio(1.0, 3).unwrap().to_bits()
        );
        let conflicting = [
            poses[0],
            top_left(oriented(p, HeightOrientation::Right, [1000, 1000]), 1000.0),
        ];
        let error =
            NewHeightAdapter::prepare_top_left(&conflicting, 83.0, [1000, 1000]).unwrap_err();
        assert_eq!(error.reason, "multi-stretch orientations differ");
        assert_eq!(error.strength, 83.0);
    }

    #[test]
    fn native_boundary_oddities_and_last_person_out_edge_are_retained() {
        let b = Boundary {
            bounds: PersonBounds {
                min_x: 100.0,
                max_x: 600.0,
                min_y: 200.0,
                max_y: 700.0,
            },
            bottom_out_edge: true,
        };
        let r = rotate_boundary(b, HeightOrientation::Right, [1200, 900]);
        assert_eq!(
            r.bounds,
            PersonBounds {
                min_x: 200.0,
                max_x: 700.0,
                min_y: 100.0,
                max_y: 700.0
            }
        );
        let t = rotate_boundary(b, HeightOrientation::Top, [1200, 900]);
        assert_eq!((t.bounds.min_x, t.bounds.max_x), (100.0, 600.0));
        assert_eq!((t.bounds.min_y, t.bounds.max_y), (200.0, 700.0));
        assert!(!r.bottom_out_edge && !t.bottom_out_edge);
        assert!(rotate_boundary(b, HeightOrientation::Bottom, [1200, 900]).bottom_out_edge);
        let p = bottom_pose();
        let mut missing = p;
        missing[15][2] = 0.49;
        missing[16][2] = 0.49;
        assert!(
            !all_person_boundary(&[missing, p], [1000, 1000])
                .unwrap()
                .bottom_out_edge
        );
        assert!(
            all_person_boundary(&[p, missing], [1000, 1000])
                .unwrap()
                .bottom_out_edge
        );
    }

    #[test]
    fn negative_point_zero_five_bias_and_interval_gate_are_original() {
        let mut p = bottom_pose();
        let item = calc_one_person_stretch_item([1000, 1000], &p, 9).unwrap();
        assert_eq!(item.start, 200.0 - (1000.0_f32 * -0.05).trunc());
        assert_eq!(item.index, 9);
        p[5][0] = 950.0;
        p[6][0] = 950.0;
        for i in [7, 8, 9, 10, 13, 14, 15, 16] {
            p[i][2] = 0.0;
        }
        assert!(calc_one_person_stretch_item([1000, 1000], &p, 0).is_err());
    }

    #[test]
    fn malformed_height_numbers_are_errors_and_missing_geometry_is_unavailable() {
        let good = top_left(bottom_pose(), 1000.0);
        let missing =
            NewHeightAdapter::prepare_top_left(&[[[0.0; 3]; 17]], 73.0, [1000, 1000]).unwrap_err();
        assert_eq!(missing.kind, HeightPrepareErrorKind::Unavailable);
        assert_eq!(missing.strength, 73.0);
        for strength in [f32::NAN, f32::INFINITY, f32::MAX, -1000.0] {
            let error =
                NewHeightAdapter::prepare_top_left(&[good], strength, [1000, 1000]).unwrap_err();
            assert_eq!(
                error.kind,
                HeightPrepareErrorKind::InvalidInput,
                "{error:?}"
            );
            assert_eq!(error.strength.to_bits(), strength.to_bits());
        }
        for value in [f32::NAN, f32::MAX] {
            let mut bad = good;
            bad[5][0] = value;
            let error = NewHeightAdapter::prepare_top_left(&[bad], 73.0, [1000, 1000]).unwrap_err();
            assert_eq!(
                error.kind,
                HeightPrepareErrorKind::InvalidInput,
                "{error:?}"
            );
            assert_eq!(error.strength, 73.0);
        }
        let mut outside = good;
        outside[5][0] = 50_000.0;
        let error = NewHeightAdapter::prepare_top_left(&[outside], 73.0, [1000, 1000]).unwrap_err();
        assert_eq!(error.kind, HeightPrepareErrorKind::Unavailable);
        let mut overflow = good;
        overflow[5] = [1.0, 1.0, 1.0];
        overflow[6] = [50_000.0, 50_000.0, 1.0];
        let error =
            NewHeightAdapter::prepare_top_left(&[overflow], 73.0, [65_535, 65_535]).unwrap_err();
        assert_eq!(error.kind, HeightPrepareErrorKind::InvalidInput);
        assert!(error.reason.contains("squared-sum overflow"));
    }

    #[test]
    fn combined_height_cases_a_b_c_share_one_unit_and_keep_raw_strength() {
        // Vary actual measured pose scale/position to exercise both active HeightWarpKernel
        // paths: VerticalStrip (`TopMargin`) when headroom exists, and Lattice11
        // (`ScaleAndRestore`) when the head sits right against the top edge.
        let mut seen_top_margin = false;
        let mut seen_scale_restore = false;
        for (scale, y_offset) in [
            (0.5_f32, 100.0_f32),
            (0.7, 200.0),
            (1.0, 0.0),
            (1.0, -92.0),
        ] {
            let p = bottom_pose().map(|[y, x, s]| {
                [
                    (y * scale + y_offset).clamp(1.0, 999.0),
                    (x - 500.0) * scale + 500.0,
                    s,
                ]
            });
            for strength in [10.0, 50.0, 100.0] {
                let Ok(prepared) = NewHeightAdapter::prepare_top_left(
                    &[top_left(p, 1000.0)],
                    strength,
                    [1000, 1000],
                ) else {
                    continue;
                };
                match prepared.status {
                    OrientedHeightStatus::Applicable(HeightCase::TopMargin) => {
                        seen_top_margin = true;
                    }
                    OrientedHeightStatus::Applicable(HeightCase::ScaleAndRestore) => {
                        seen_scale_restore = true;
                    }
                    _ => continue,
                }
                assert_eq!(prepared.strength, strength);
                for dest in [[10.5, 200.5], [500.5, 500.5], [800.5, 800.5]] {
                    let rect = prepared.orientation.to_rectangle(dest, [1000, 1000]);
                    let direct = prepared.plan.inverse_boundary(rect);
                    let actual = prepared.inverse_source_top_left(dest);
                    assert_eq!(actual.is_some(), direct.is_some());
                    if let (Some(actual), Some(direct)) = (actual, direct) {
                        close(
                            actual,
                            prepared.orientation.source_top_left(direct, [1000, 1000]),
                        );
                        close(prepared.forward_source_top_left(actual).unwrap(), dest);
                    }
                }
            }
        }
        assert!(seen_top_margin && seen_scale_restore);
        let prepared = prepare(bottom_pose(), 0.0);
        assert_eq!(prepared.status, OrientedHeightStatus::Identity);
        close(
            prepared.inverse_source_top_left([0.0, 1000.0]).unwrap(),
            [0.0, 1000.0],
        );
        let p = prepare(bottom_pose(), 100.0);
        let center = p.inverse_pixel_center([10.0, 20.0]).unwrap();
        let boundary = p.inverse_source_top_left([10.5, 20.5]).unwrap();
        close(center, [boundary[0] - 0.5, boundary[1] - 0.5]);
        assert!(p.inverse_top_left([f32::NAN, 20.0]).is_none());
        assert!(p.forward_top_left([-1.0, 20.0]).is_none());
        let error = NewHeightAdapter::prepare_top_left(&[], 73.0, [1000, 1000]).unwrap_err();
        assert_eq!(error.strength, 73.0);
        assert!(error.reason.contains("real pose"));
        assert!(
            NewHeightAdapter::prepare_top_left(&[], f32::INFINITY, [1000, 1000])
                .unwrap_err()
                .strength
                .is_infinite()
        );
    }

    #[test]
    fn exact_vertical_upright_shin_resolves_top_orientation_for_multi_person() {
        // Two upright standing poses in top-left coords; person 0 has exact vertical shins
        // (`x_knee == x_ankle`) which previously triggered `calc_angle` returning 90° (Bottom).
        let mut p0 = [[0.0_f32; 3]; 17];
        for (i, [x, y]) in [
            (0, [250.0, 150.0]),
            (5, [200.0, 230.0]),
            (6, [300.0, 230.0]),
            (11, [220.0, 480.0]),
            (12, [280.0, 480.0]),
            (13, [220.0, 680.0]),
            (14, [280.0, 680.0]),
            (15, [220.0, 880.0]), // exact x_knee == x_ankle!
            (16, [280.0, 880.0]),
        ] {
            p0[i] = [x, y, 1.0];
        }
        let mut p1 = p0;
        for kp in &mut p1 {
            if kp[2] > 0.0 {
                kp[0] += 400.0;
            }
        }
        // Slightly non-vertical shins on person 1.
        p1[15][0] += 4.0;
        p1[16][0] -= 4.0;

        let prepared = NewHeightAdapter::prepare_top_left(&[p0, p1], 100.0, [1000, 1000]).unwrap();
        assert_eq!(prepared.orientation, HeightOrientation::Top);
        assert!(matches!(
            prepared.status,
            OrientedHeightStatus::Applicable(_)
        ));
        let shifted = prepared.forward_top_left([250.0, 230.0]).unwrap();
        assert!(
            shifted[1] < 220.0,
            "upright shoulders should lift upward, got {shifted:?}"
        );
    }

    #[test]
    fn one_knee_bent_fashion_pose_uses_straight_weight_bearing_leg() {
        // Standing fashion pose: left leg straight (`lk ≈ 178.8°`), right knee bent (`rk ≈ 91.2°`)
        // with right calf angled at ~45° (inside the rejected 39..=51° sector).
        let mut p = [[0.0_f32; 3]; 17];
        for (i, [x, y]) in [
            (0, [500.0, 150.0]),
            (5, [440.0, 240.0]),
            (6, [560.0, 240.0]),
            (11, [460.0, 480.0]),
            (12, [540.0, 480.0]),
            (13, [462.0, 680.0]),
            (15, [460.0, 880.0]),
            // Right thigh slightly angled forward-right, right calf bent ~91° back-left at 45°:
            (14, [610.0, 620.0]),
            (16, [525.0, 705.0]),
        ] {
            p[i] = [x, y, 1.0];
        }
        let prepared = NewHeightAdapter::prepare_top_left(&[p], 100.0, [1000, 1000]).unwrap();
        assert_eq!(prepared.orientation, HeightOrientation::Top);
        assert!(matches!(
            prepared.status,
            OrientedHeightStatus::Applicable(_)
        ));
    }
}
