//! Shared hair/collar/tilt/closeup-immune neck anchor estimator (`kp[0], kp[1], kp[20], kp[21]`).
//!
//! Decouples neck beauty controls (`slim_neck`, `neck_len`, `swan_neck`) from fragile
//! `SEMANTIC_NECK_SKIN` closed cross-section gating and mandatory visible shoulders:
//! - Primary geometry comes strictly from Face 194 jawline/temple landmarks (`lm[109..141]`)
//!   + optional `COCO Ears` (`kp[3], kp[4]`) for cranial-base pivot
//!   + optional `COCO Shoulders` (`kp[5], kp[6]`) for cervical spine axis
//!   (with graceful face-only fallback along `u_face_down` on tight headshots).
//! - Optional semantic refinement probes ONLY clean `NeckSkin -> Background` edges
//!   (explicitly rejecting hair, clothes, and outer body skin) with bounded blending,
//!   and NEVER rejects or zeroes out under occlusion.
//! - Enforces reference-aligned per-side jawline validity
//!   and multi-person neighbor-face overlap protection.

use crate::anatomy::lm194;
use crate::analyzer::PhotoAnalysis;
use crate::body_parser::LocalToneSemantic;
use pm_render_contract::semantics::Bank;
use crate::pose::PoseInstance;
use crate::warp::uv_mesh::resolve_194_points;
use crate::warp::FaceFrame;
use crate::Face;
use anyhow::Result;

const MIN_RELIABLE_SCORE: f32 = 0.35;
const MAX_OWNERS: usize = 64;
const MAX_SOURCE_SIDE: u32 = 16_777_216;
const MAX_PROXY_SIDE: u32 = 2048;

const KP_LEFT_EAR: usize = 3;
const KP_RIGHT_EAR: usize = 4;
const KP_LEFT_SHOULDER: usize = 5;
const KP_RIGHT_SHOULDER: usize = 6;

const SEM_WHOLE_PERSON: usize = LocalToneSemantic::WholePerson as usize;
const SEM_CLOTHES: usize = LocalToneSemantic::Clothes as usize;
const SEM_BODY_SKIN: usize = LocalToneSemantic::BodySkin as usize;
const SEM_HAIR: usize = LocalToneSemantic::Hair as usize;
const SEM_BACKGROUND: usize = LocalToneSemantic::Background as usize;
const SEM_NECK_SKIN: usize = LocalToneSemantic::NeckSkin as usize;

/// Measured/inferred neck contour geometry in 0-based source pixel-center coordinates.
#[derive(Clone, Debug)]
pub(crate) struct NeckAnchors {
    pub neck_top_c: [f32; 2],
    pub neck_bot_c: [f32; 2],
    /// Unit downward cervical axis (`neck_top_c -> neck_bot_c`).
    pub u_neck: [f32; 2],
    /// Unit viewer-right lateral axis perpendicular to `u_neck`.
    pub u_lat: [f32; 2],
    pub frontal_jaw_w: f32,
    pub neck_len: f32,
    pub half_w_top: f32,
    pub half_w_bot: f32,
    /// Viewer-left upper neck contour (`ContoursV2 kp[0]`).
    pub kp0: [f32; 2],
    /// Viewer-left lower neck contour (`ContoursV2 kp[1]`).
    pub kp1: [f32; 2],
    /// Viewer-right lower neck contour (`ContoursV2 kp[20]`).
    pub kp20: [f32; 2],
    /// Viewer-right upper neck contour (`ContoursV2 kp[21]`).
    pub kp21: [f32; 2],
    /// Viewer-left neck midpoint `0.5 * (kp0 + kp1)`.
    pub m_l: [f32; 2],
    /// Viewer-right neck midpoint `0.5 * (kp20 + kp21)`.
    pub m_r: [f32; 2],
    /// Mid-neck axis center `0.5 * (m_l + m_r)`.
    pub center: [f32; 2],
    /// Mean anatomical neck half-width `0.5 * ||m_r - m_l||`.
    pub half_neck_w: f32,
    /// Viewer-left shoulder (`-u_lat` side of `kp1`) if reliably detected (`score >= 0.35`).
    pub shoulder_left: Option<[f32; 2]>,
    /// Viewer-right shoulder (`+u_lat` side of `kp20`) if reliably detected (`score >= 0.35`).
    pub shoulder_right: Option<[f32; 2]>,
    pub face_width: f32,
    pub left_valid: bool,
    pub right_valid: bool,
    pub overlap_blocked: bool,
}

#[inline]
fn add(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
fn mul(a: [f32; 2], s: f32) -> [f32; 2] {
    [a[0] * s, a[1] * s]
}

#[inline]
fn mix(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

#[inline]
fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
fn dist(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[inline]
fn unit(v: [f32; 2]) -> Option<[f32; 2]> {
    let l = v[0].hypot(v[1]);
    (l.is_finite() && l >= 1e-4).then(|| [v[0] / l, v[1] / l])
}

#[inline]
fn valid_confidence(v: f32) -> bool {
    v.is_finite() && (0.0..=1.0).contains(&v)
}

#[inline]
fn valid_face_bbox(b: [f32; 4], sw: f32, sh: f32) -> bool {
    b.iter().all(|v| v.is_finite())
        && b[2] > b[0]
        && b[3] > b[1]
        && b[0] < sw
        && b[1] < sh
        && b[2] > 0.0
        && b[3] > 0.0
        && b.iter().all(|v| v.abs() <= sw.max(sh) * 4.0)
}

pub(crate) fn canvas_and_selection_valid(
    analysis: &PhotoAnalysis,
    active_face: Option<usize>,
) -> (bool, bool) {
    let valid_canvas = analysis.source_width > 1
        && analysis.source_height > 1
        && analysis.source_width <= MAX_SOURCE_SIDE
        && analysis.source_height <= MAX_SOURCE_SIDE;
    let selection_valid = active_face.is_none_or(|i| i < analysis.context.faces.len())
        && analysis.context.faces.len() <= MAX_OWNERS
        && analysis.context.poses.len() <= MAX_OWNERS;
    (valid_canvas, selection_valid)
}

/// Resolve finite 194-point landmarks for a face (native `landmarks_194`, or synthesized from 106).
pub(crate) fn resolve_valid_lm194(
    face: &Face,
    sw: f32,
    sh: f32,
) -> Option<[[f32; 2]; lm194::TOTAL]> {
    if !valid_confidence(face.score)
        || face.score < MIN_RELIABLE_SCORE
        || !valid_face_bbox(face.bbox, sw, sh)
        || !face.kps.iter().flatten().all(|v| v.is_finite())
    {
        return None;
    }
    let frame = FaceFrame::from_face(face);
    let pts = resolve_194_points(face, frame.as_ref())?;
    let max_ext = sw.max(sh);
    if !pts
        .iter()
        .flatten()
        .all(|v| v.is_finite() && v.abs() <= max_ext * 4.0)
    {
        return None;
    }
    Some(pts)
}

/// Pick the highest-reliability pose associated with `face_index`, ignoring unrelated junk poses.
pub(crate) fn select_best_pose_for_face(
    analysis: &PhotoAnalysis,
    face_index: usize,
) -> Option<(usize, &PoseInstance)> {
    analysis
        .context
        .poses
        .iter()
        .enumerate()
        .filter(|(_, p)| {
            p.face_index == Some(face_index)
                && valid_confidence(p.score)
                && valid_confidence(p.reliability)
                && p.score >= MIN_RELIABLE_SCORE
                && p.reliability >= MIN_RELIABLE_SCORE
        })
        .max_by(|(_, a), (_, b)| (a.score * a.reliability).total_cmp(&(b.score * b.reliability)))
}

#[inline]
fn reliable_pose_kp(pose: &PoseInstance, idx: usize, sw: f32, sh: f32) -> Option<[f32; 2]> {
    let k = pose.keypoints[idx];
    let pad = sw.max(sh) * 0.25;
    (valid_confidence(k[2])
        && k[2] >= MIN_RELIABLE_SCORE
        && k[0].is_finite()
        && k[1].is_finite()
        && k[0] >= -pad
        && k[0] <= sw + pad
        && k[1] >= -pad
        && k[1] <= sh + pad)
        .then_some([k[0], k[1]])
}

/// Furthest `t >= 0` where ray `origin + t * dir` exits polyline `poly`.
fn ray_polyline_max_exit(origin: [f32; 2], dir: [f32; 2], poly: &[[f32; 2]]) -> Option<f32> {
    let mut best_t: Option<f32> = None;
    for seg in poly.windows(2) {
        let a = seg[0];
        let b = seg[1];
        let ex = b[0] - a[0];
        let ey = b[1] - a[1];
        let denom = dir[0] * ey - dir[1] * ex;
        if denom.abs() < 1e-6 {
            continue;
        }
        let rx = a[0] - origin[0];
        let ry = a[1] - origin[1];
        let t = (rx * ey - ry * ex) / denom;
        let u = (rx * dir[1] - ry * dir[0]) / denom;
        if t >= 0.0 && (-1e-4..=1.0 + 1e-4).contains(&u) {
            best_t = Some(best_t.map_or(t, |cur| cur.max(t)));
        }
    }
    best_t
}

struct SemanticBankView<'a> {
    bank: Bank<'a>,
    slot: usize,
    pw: usize,
    ph: usize,
    sw: f32,
    sh: f32,
    step: f32,
}

impl<'a> SemanticBankView<'a> {
    fn from_analysis(a: &'a PhotoAnalysis, face_index: usize) -> Option<Self> {
        let bank = a.bank()?;
        let slot = a.slot_faces().iter().take(bank.slots())
            .position(|&fi| fi >= 0 && fi as usize == face_index)?;
        let (pw, ph) = (a.proxy_width, a.proxy_height);
        if pw <= 1 || ph <= 1 || pw > MAX_PROXY_SIDE || ph > MAX_PROXY_SIDE {
            return None;
        }
        let sw = a.source_width as f32;
        let sh = a.source_height as f32;
        let step = ((sw - 1.0) / (pw - 1) as f32)
            .max((sh - 1.0) / (ph - 1) as f32)
            .max(1.0);
        Some(Self {
            bank,
            slot,
            pw: pw as usize,
            ph: ph as usize,
            sw,
            sh,
            step,
        })
    }

    #[inline]
    fn sample_max(&self, pt: [f32; 2], semantic: usize) -> u8 {
        if pt[0] < 0.0 || pt[1] < 0.0 || pt[0] >= self.sw || pt[1] >= self.sh {
            return 0;
        }
        let px = (((pt[0] - 0.5) * (self.pw - 1) as f32 / (self.sw - 1.0) + 0.5).floor() as isize)
            .clamp(0, self.pw as isize - 1) as usize;
        let py = (((pt[1] - 0.5) * (self.ph - 1) as f32 / (self.sh - 1.0) + 0.5).floor() as isize)
            .clamp(0, self.ph as isize - 1) as usize;
        let pixel = py * self.pw + px;
        match semantic {
            SEM_NECK_SKIN => self.bank.slot(pixel, self.slot)[semantic],
            SEM_BACKGROUND => self.bank.background(pixel),
            _ => (0..self.bank.slots())
                .map(|s| self.bank.slot(pixel, s)[semantic]).max().unwrap_or(0),
        }
    }

    /// Probe outward from `origin` along `dir` for a clean, UNOCCLUDED `NeckSkin -> Background` edge.
    /// Explicitly rejects transitions hitting hair, clothes, or outer body skin.
    fn probe_clean_bg_edge(
        &self,
        origin: [f32; 2],
        dir: [f32; 2],
        d_max: f32,
        inner_limit: f32,
    ) -> Option<f32> {
        let steps = ((d_max / self.step).ceil() as usize).clamp(8, 256);
        let dt = d_max / steps as f32;
        let mut saw_neck = false;
        for i in 0..=steps {
            let d = i as f32 * dt;
            let pt = add(origin, mul(dir, d));
            let nk = self.sample_max(pt, SEM_NECK_SKIN);
            if nk >= 128 {
                if d <= inner_limit {
                    saw_neck = true;
                }
            } else if saw_neck {
                let pt1 = add(origin, mul(dir, d + self.step));
                let pt2 = add(origin, mul(dir, d + 2.0 * self.step));
                let bg2 = self.sample_max(pt2, SEM_BACKGROUND);
                let pers2 = self.sample_max(pt2, SEM_WHOLE_PERSON);
                let hair_out = self
                    .sample_max(pt, SEM_HAIR)
                    .max(self.sample_max(pt1, SEM_HAIR))
                    .max(self.sample_max(pt2, SEM_HAIR));
                let cloth_out = self
                    .sample_max(pt, SEM_CLOTHES)
                    .max(self.sample_max(pt1, SEM_CLOTHES))
                    .max(self.sample_max(pt2, SEM_CLOTHES));
                let body_out = self.sample_max(pt2, SEM_BODY_SKIN);
                if (bg2 >= 128 || pers2 < 128) && hair_out < 64 && cloth_out < 64 && body_out < 64 {
                    return Some((d - 0.5 * dt).max(0.0));
                }
                return None;
            }
        }
        None
    }
}

fn median_f32(vals: &mut [f32]) -> f32 {
    vals.sort_by(f32::total_cmp);
    let mid = vals.len() / 2;
    if vals.len().is_multiple_of(2) {
        0.5 * (vals[mid - 1] + vals[mid])
    } else {
        vals[mid]
    }
}

fn sort_viewer_shoulders(
    raw_a: Option<[f32; 2]>,
    raw_b: Option<[f32; 2]>,
    neck_bot_c: [f32; 2],
    u_lat: [f32; 2],
    min_side_offset: f32,
) -> (Option<[f32; 2]>, Option<[f32; 2]>) {
    match (raw_a, raw_b) {
        (Some(a), Some(b)) => {
            let pa = dot(sub(a, neck_bot_c), u_lat);
            let pb = dot(sub(b, neck_bot_c), u_lat);
            let (cand_l, proj_l, cand_r, proj_r) = if pa <= pb {
                (a, pa, b, pb)
            } else {
                (b, pb, a, pa)
            };
            (
                (proj_l < -min_side_offset).then_some(cand_l),
                (proj_r > min_side_offset).then_some(cand_r),
            )
        }
        (Some(s), None) | (None, Some(s)) => {
            let p = dot(sub(s, neck_bot_c), u_lat);
            if p < -min_side_offset {
                (Some(s), None)
            } else if p > min_side_offset {
                (None, Some(s))
            } else {
                (None, None)
            }
        }
        (None, None) => (None, None),
    }
}

/// Estimate hair/collar/tilt/closeup-immune neck geometry for one face.
pub(crate) fn estimate_neck_anchors_for_face(
    analysis: &PhotoAnalysis,
    face_index: usize,
) -> Result<NeckAnchors, &'static str> {
    let sw = analysis.source_width as f32;
    let sh = analysis.source_height as f32;
    let face = analysis
        .context
        .faces
        .get(face_index)
        .ok_or("requires Face106/194 material")?;
    let lm = resolve_valid_lm194(face, sw, sh)
        .ok_or("invalid or missing reliable Face106/194 landmarks")?;

    let temple_l = lm[lm194::LEFT_TEMPLE];
    let temple_r = lm[lm194::RIGHT_TEMPLE];
    let jaw_l = lm[115];
    let jaw_r = lm[135];
    let chin = lm[lm194::CHIN_TIP];
    let nose_root = lm[54];

    let jaw_w = dist(jaw_l, jaw_r);
    let temple_w = dist(temple_l, temple_r);
    if jaw_w.max(temple_w) < 8.0 {
        return Err("degenerate face landmarks");
    }

    let skull_mid = mix(temple_l, temple_r, 0.5);
    let mut u_right = unit(sub(jaw_r, jaw_l))
        .or_else(|| unit(sub(temple_r, temple_l)))
        .ok_or("degenerate face horizontal axis")?;
    let mut u_face_down = [-u_right[1], u_right[0]];
    if dot(sub(chin, skull_mid), u_face_down) < 0.0 {
        u_face_down = mul(u_face_down, -1.0);
    }
    if u_right[0] * u_face_down[1] - u_right[1] * u_face_down[0] < 0.0 {
        u_right = mul(u_right, -1.0);
    }

    let yaw_deg = match face.pose_euler {
        Some(euler) if euler[1].is_finite() => euler[1].clamp(-60.0, 60.0),
        _ => {
            let dl = dot(sub(nose_root, temple_l), u_right).max(1.0);
            let dr = dot(sub(temple_r, nose_root), u_right).max(1.0);
            ((dl - dr) / (dl + dr) * 55.0).clamp(-45.0, 45.0)
        }
    };
    let cos_yaw = yaw_deg.abs().min(40.0).to_radians().cos().max(0.78);
    let frontal_jaw_w = jaw_w.max(temple_w * 0.90) / cos_yaw;

    let pose = select_best_pose_for_face(analysis, face_index).map(|(_, p)| p);

    // Atlanto-occipital cranial pivot: blend COCO Ears (when reliable) with temple midpoint so
    // strong head roll/yaw never drags the cervical spine center off toward the protruding chin.
    let mut cranial_c = skull_mid;
    if let Some(p) = pose {
        if let (Some(el), Some(er)) = (
            reliable_pose_kp(p, KP_LEFT_EAR, sw, sh),
            reliable_pose_kp(p, KP_RIGHT_EAR, sw, sh),
        ) {
            let ear_mid = mix(el, er, 0.5);
            if dist(ear_mid, skull_mid) < 0.75 * frontal_jaw_w {
                cranial_c = mix(skull_mid, ear_mid, 0.70);
            }
        }
    }

    let raw_sh_l = pose.and_then(|p| reliable_pose_kp(p, KP_LEFT_SHOULDER, sw, sh));
    let raw_sh_r = pose.and_then(|p| reliable_pose_kp(p, KP_RIGHT_SHOULDER, sw, sh));

    let jaw33 = &lm[lm194::JAW];
    let (u_neck, mut neck_top_c, mut neck_bot_c, neck_len, mut half_w_top, mut half_w_bot) =
        if let (Some(sh_l), Some(sh_r)) = (raw_sh_l, raw_sh_r) {
            let sh_mid = mix(sh_l, sh_r, 0.5);
            let sh_dist = dist(sh_l, sh_r);
            let axis = sub(sh_mid, cranial_c);
            let axis_len = axis[0].hypot(axis[1]);
            let valid_axis = sh_dist >= 0.65 * frontal_jaw_w
                && axis_len >= 0.45 * frontal_jaw_w
                && unit(axis).is_some_and(|u| dot(u, u_face_down) >= 0.35);
            if valid_axis {
                let u_neck = mul(axis, 1.0 / axis_len);
                let t_exit = ray_polyline_max_exit(cranial_c, u_neck, jaw33)
                    .unwrap_or(0.52 * frontal_jaw_w)
                    .clamp(0.30 * frontal_jaw_w, 0.90 * frontal_jaw_w);
                let t_top = 1.14 * t_exit;
                let neck_top_c = add(cranial_c, mul(u_neck, t_top));
                let rem = (axis_len - t_top).max(0.0);
                let neck_len = (rem * 0.68).clamp(0.34 * frontal_jaw_w, 0.72 * frontal_jaw_w);
                let neck_bot_c = add(neck_top_c, mul(u_neck, neck_len));
                let hw_top = (0.255 * frontal_jaw_w)
                    .max(0.11 * sh_dist)
                    .min(0.31 * frontal_jaw_w);
                let hw_bot = (0.295 * frontal_jaw_w)
                    .max(0.13 * sh_dist)
                    .min(0.36 * frontal_jaw_w);
                (u_neck, neck_top_c, neck_bot_c, neck_len, hw_top, hw_bot)
            } else {
                closeup_neck_geometry(cranial_c, u_face_down, jaw33, frontal_jaw_w)
            }
        } else {
            // Close-up portrait without both shoulders visible: gracefully infer along face down.
            closeup_neck_geometry(cranial_c, u_face_down, jaw33, frontal_jaw_w)
        };

    let mut u_lat = [u_neck[1], -u_neck[0]];
    if dot(u_lat, u_right) < 0.0 {
        u_lat = mul(u_lat, -1.0);
    }

    // Optional soft refinement from strictly unobstructed `NeckSkin -> Background` edges.
    // Hair, clothes, and outer body-skin boundaries are explicitly ignored; never rejects.
    if let Some(bank) = SemanticBankView::from_analysis(analysis, face_index) {
        let d_max = 0.55 * frontal_jaw_w;
        let inner_limit = 0.35 * frontal_jaw_w;
        let mut l_hits = Vec::with_capacity(4);
        let mut r_hits = Vec::with_capacity(4);
        for tf in [0.15_f32, 0.30, 0.45, 0.60] {
            let ct = add(neck_top_c, mul(u_neck, neck_len * tf));
            if let Some(dl) = bank.probe_clean_bg_edge(ct, mul(u_lat, -1.0), d_max, inner_limit) {
                if (0.18 * frontal_jaw_w..=0.38 * frontal_jaw_w).contains(&dl) {
                    l_hits.push(dl);
                }
            }
            if let Some(dr) = bank.probe_clean_bg_edge(ct, u_lat, d_max, inner_limit) {
                if (0.18 * frontal_jaw_w..=0.38 * frontal_jaw_w).contains(&dr) {
                    r_hits.push(dr);
                }
            }
        }
        let hw_prior = 0.5 * (half_w_top + half_w_bot);
        if !l_hits.is_empty() && !r_hits.is_empty() {
            let dl = median_f32(&mut l_hits);
            let dr = median_f32(&mut r_hits);
            let total = dl + dr;
            let raw_shift = 0.5 * (dr - dl);
            if (0.38 * frontal_jaw_w..=0.70 * frontal_jaw_w).contains(&total)
                && raw_shift.abs() <= 0.14 * frontal_jaw_w
            {
                let shift_vec = mul(u_lat, 0.50 * raw_shift);
                neck_top_c = add(neck_top_c, shift_vec);
                neck_bot_c = add(neck_bot_c, shift_vec);
                let target_hw = (0.5 * total).clamp(0.22 * frontal_jaw_w, 0.34 * frontal_jaw_w);
                let scale = (0.55 * hw_prior + 0.45 * target_hw) / hw_prior.max(1e-3);
                half_w_top *= scale;
                half_w_bot *= scale;
            }
        } else if !l_hits.is_empty() || !r_hits.is_empty() {
            let d_one = if !l_hits.is_empty() {
                median_f32(&mut l_hits)
            } else {
                median_f32(&mut r_hits)
            };
            if (0.22 * frontal_jaw_w..=0.34 * frontal_jaw_w).contains(&d_one) {
                let scale = (0.65 * hw_prior + 0.35 * d_one) / hw_prior.max(1e-3);
                half_w_top *= scale;
                half_w_bot *= scale;
            }
        }
    }

    let kp0 = sub(neck_top_c, mul(u_lat, half_w_top));
    let kp1 = sub(neck_bot_c, mul(u_lat, half_w_bot));
    let kp21 = add(neck_top_c, mul(u_lat, half_w_top));
    let kp20 = add(neck_bot_c, mul(u_lat, half_w_bot));
    let (shoulder_left, shoulder_right) =
        sort_viewer_shoulders(raw_sh_l, raw_sh_r, neck_bot_c, u_lat, half_w_bot);
    let m_l = mix(kp0, kp1, 0.5);
    let m_r = mix(kp20, kp21, 0.5);
    let center = mix(m_l, m_r, 0.5);
    let half_neck_w = 0.5 * dist(m_l, m_r);

    // Ensure the neck actually intersects the visible image canvas (reject chin-cropped faces).
    let in_frame = |p: [f32; 2]| p[0] >= 0.0 && p[0] <= sw && p[1] >= 0.0 && p[1] <= sh;
    if !in_frame(m_l) && !in_frame(m_r) && !in_frame(neck_top_c) {
        return Err("neck lies outside image frame");
    }

    // Reference per-side neck validity.
    let less_dis_l = jaw33
        .iter()
        .map(|&p| dist(p, m_l).floor())
        .fold(f32::INFINITY, f32::min);
    let less_dis_r = jaw33
        .iter()
        .map(|&p| dist(p, m_r).floor())
        .fold(f32::INFINITY, f32::min);
    let limit_dis_l = dist(chin, mix(lm[113], lm[137], 0.5));
    let limit_dis_r = dist(chin, nose_root);
    let left_valid = less_dis_l <= limit_dis_l && half_neck_w >= 2.0;
    let right_valid = less_dis_r <= limit_dis_r && half_neck_w >= 2.0;
    if !left_valid && !right_valid {
        return Err("neck anchors outside anatomical jawline range");
    }

    // Reference multi-person overlap guard.
    let my_w = (face.bbox[2] - face.bbox[0]).max(1.0);
    let my_h = (face.bbox[3] - face.bbox[1]).max(1.0);
    let mut overlap_blocked = false;
    for (j, other) in analysis.context.faces.iter().enumerate() {
        if j == face_index
            || !valid_confidence(other.score)
            || other.score < MIN_RELIABLE_SCORE
            || !valid_face_bbox(other.bbox, sw, sh)
        {
            continue;
        }
        let ow = (other.bbox[2] - other.bbox[0]).max(1.0);
        let oh = (other.bbox[3] - other.bbox[1]).max(1.0);
        let oc = [
            0.5 * (other.bbox[0] + other.bbox[2]),
            0.5 * (other.bbox[1] + other.bbox[3]),
        ];
        let denom = ((ow.max(oh) + (0.5 * my_w).max(0.5 * my_h)) / 2.4).max(1.0);
        if dist(kp20, oc) / denom < 1.0 || dist(kp1, oc) / denom < 1.0 {
            overlap_blocked = true;
            break;
        }
    }

    Ok(NeckAnchors {
        neck_top_c,
        neck_bot_c,
        u_neck,
        u_lat,
        frontal_jaw_w,
        neck_len,
        half_w_top,
        half_w_bot,
        kp0,
        kp1,
        kp20,
        kp21,
        m_l,
        m_r,
        center,
        half_neck_w,
        shoulder_left,
        shoulder_right,
        face_width: my_w,
        left_valid,
        right_valid,
        overlap_blocked,
    })
}

fn closeup_neck_geometry(
    cranial_c: [f32; 2],
    u_face_down: [f32; 2],
    jaw33: &[[f32; 2]],
    frontal_jaw_w: f32,
) -> ([f32; 2], [f32; 2], [f32; 2], f32, f32, f32) {
    let t_exit = ray_polyline_max_exit(cranial_c, u_face_down, jaw33)
        .unwrap_or(0.52 * frontal_jaw_w)
        .clamp(0.30 * frontal_jaw_w, 0.85 * frontal_jaw_w);
    let neck_top_c = add(cranial_c, mul(u_face_down, 1.14 * t_exit));
    let neck_len = 0.50 * frontal_jaw_w;
    let neck_bot_c = add(neck_top_c, mul(u_face_down, neck_len));
    (
        u_face_down,
        neck_top_c,
        neck_bot_c,
        neck_len,
        0.255 * frontal_jaw_w,
        0.295 * frontal_jaw_w,
    )
}

/// Evaluate all selected faces and return non-overlap-blocked `NeckAnchors` plus support metadata.
pub(crate) fn estimate_all_selected_necks(
    analysis: &PhotoAnalysis,
    active_face: Option<usize>,
) -> (Vec<NeckAnchors>, bool, &'static str) {
    let (valid_canvas, selection_valid) = canvas_and_selection_valid(analysis, active_face);
    if !valid_canvas {
        return (Vec::new(), false, "invalid source dimensions");
    }
    if !selection_valid {
        return (
            Vec::new(),
            false,
            "invalid active face or excessive owner count",
        );
    }
    if analysis.context.faces.is_empty() {
        return (Vec::new(), false, "requires Face106/194 material");
    }

    let mut anchors = Vec::new();
    let mut last_err = "no applicable selected owner";
    let mut failures = 0usize;
    for fi in 0..analysis.context.faces.len() {
        if active_face.is_some_and(|sel| sel != fi) {
            continue;
        }
        match estimate_neck_anchors_for_face(analysis, fi) {
            Ok(a) if a.overlap_blocked => {
                last_err = "neck blocked by neighboring face overlap guard";
                failures += 1;
            }
            Ok(a) => anchors.push(a),
            Err(why) => {
                last_err = why;
                failures += 1;
            }
        }
    }
    if anchors.is_empty() {
        (anchors, false, last_err)
    } else if failures > 0 {
        (
            anchors,
            true,
            "available on some selected owners; unsupported owners skipped",
        )
    } else {
        (
            anchors,
            true,
            "available from Face194/Pose geometric neck anchors",
        )
    }
}

/// Forward neck contour points through upstream AI body stages (`stage1`/`stage2`/`locals`).
pub(crate) fn forward_anchors_with(
    src: &NeckAnchors,
    mut forward_center: impl FnMut([f32; 2]) -> Result<Option<[f32; 2]>>,
) -> Result<Option<NeckAnchors>> {
    let Some(kp0) = forward_center(src.kp0)? else {
        return Ok(None);
    };
    let Some(kp1) = forward_center(src.kp1)? else {
        return Ok(None);
    };
    let Some(kp20) = forward_center(src.kp20)? else {
        return Ok(None);
    };
    let Some(kp21) = forward_center(src.kp21)? else {
        return Ok(None);
    };
    let Some(neck_top_c) = forward_center(src.neck_top_c)? else {
        return Ok(None);
    };
    let Some(neck_bot_c) = forward_center(src.neck_bot_c)? else {
        return Ok(None);
    };
    let fwd_sh_l = match src.shoulder_left {
        Some(sh) => forward_center(sh)?,
        None => None,
    };
    let fwd_sh_r = match src.shoulder_right {
        Some(sh) => forward_center(sh)?,
        None => None,
    };
    let m_l = mix(kp0, kp1, 0.5);
    let m_r = mix(kp20, kp21, 0.5);
    let center = mix(m_l, m_r, 0.5);
    let half_neck_w = 0.5 * dist(m_l, m_r);
    if !half_neck_w.is_finite() || half_neck_w < 2.0 {
        return Ok(None);
    }
    let u_neck = unit(sub(neck_bot_c, neck_top_c)).unwrap_or(src.u_neck);
    let mut u_lat = [u_neck[1], -u_neck[0]];
    if dot(u_lat, sub(m_r, m_l)) < 0.0 {
        u_lat = mul(u_lat, -1.0);
    }
    let half_w_bot = 0.5 * dist(kp1, kp20);
    let (shoulder_left, shoulder_right) =
        sort_viewer_shoulders(fwd_sh_l, fwd_sh_r, neck_bot_c, u_lat, half_w_bot);
    let mut out = src.clone();
    out.neck_top_c = neck_top_c;
    out.neck_bot_c = neck_bot_c;
    out.u_neck = u_neck;
    out.u_lat = u_lat;
    out.neck_len = dist(neck_top_c, neck_bot_c);
    out.kp0 = kp0;
    out.kp1 = kp1;
    out.kp20 = kp20;
    out.kp21 = kp21;
    out.m_l = m_l;
    out.m_r = m_r;
    out.center = center;
    out.half_neck_w = half_neck_w;
    out.half_w_top = 0.5 * dist(kp0, kp21);
    out.half_w_bot = half_w_bot;
    out.shoulder_left = shoulder_left;
    out.shoulder_right = shoulder_right;
    Ok(Some(out))
}
