//! Forwarded poses and shared silhouette queries for local body reshaping.
//!
//! Each feature builds its own controls. `PreparedAnalyticBody::prepare`
//! determines the order in which they affect the image.

mod arms;
mod chest;
mod legs;
mod neck;
mod shoulders;
mod torso;
mod waist;

pub(crate) use arms::build_slim_arm;
pub(crate) use chest::{build_chest_enlarge, build_chest_lift};
pub(crate) use legs::build_slim_legs;
pub(crate) use neck::build_swan_neck;
pub(crate) use shoulders::build_shoulders;
pub(crate) use torso::{build_body_fluency, build_hips, build_vertical_torso};
pub(crate) use waist::build_slim_waist;

use anyhow::Result;

use super::kernels::{normalize_cosine_overlaps, AnalyticOp, CosineControl, ProtectFlags};
use super::masks::{BodyProtectMasks, ForegroundBand, LimbProtection};
use crate::anatomy::lm194;
use crate::analyzer::PhotoAnalysis;
use crate::body_parser::LocalToneSemantic;
use crate::body_shaping_local_v1::LocalBodyShapingMask;
use crate::geometry::lerp2 as mix;
use crate::warp::kernel::{add2 as add, dot, len, mul, normal, sub};
use crate::warp::neck_anchors::estimate_neck_anchors_for_face;
use pm_render_contract::semantics::Bank;

type P = [f32; 2];

// The lower radius is a sampling preference. A tiny person or a narrow
// image can provide less room, so the geometric upper bound takes precedence.
#[inline]
fn bounded_radius(preferred: f32, minimum: f32, available: f32) -> f32 {
    preferred.max(minimum).min(available.max(0.))
}

const KP_CONF: f32 = 0.30;
const KP_NOSE: usize = 0;
const KP_L_SH: usize = 5;
const KP_R_SH: usize = 6;
const KP_L_ELB: usize = 7;
const KP_R_ELB: usize = 8;
const KP_L_WRI: usize = 9;
const KP_R_WRI: usize = 10;
const KP_L_HIP: usize = 11;
const KP_R_HIP: usize = 12;
const KP_L_KNEE: usize = 13;
const KP_R_KNEE: usize = 14;
const KP_L_ANK: usize = 15;
const KP_R_ANK: usize = 16;

#[inline]
fn unit(a: P) -> Option<P> {
    let l = len(a);
    (l.is_finite() && l >= 1.5).then(|| [a[0] / l, a[1] / l])
}
#[inline]
fn in_canvas(p: P, sw: f32, sh: f32) -> bool {
    p[0].is_finite() && p[1].is_finite() && p[0] >= 0.0 && p[0] < sw && p[1] >= 0.0 && p[1] < sh
}

/// Forwarded per-pose keypoints and material handle.
pub(crate) struct ScenePose<'a> {
    pub(crate) pose_index: usize,
    pub(crate) face_index: Option<usize>,
    pub(crate) kps: [Option<P>; 17],
    pub(crate) kps_any: [Option<P>; 17],
    pub(crate) bbox: [f32; 4],
    pub(crate) mask: Option<&'a LocalBodyShapingMask>,
    pub(crate) slot: Option<usize>,
}

pub(crate) struct SceneContext<'a> {
    pub(crate) analysis: &'a PhotoAnalysis,
    pub(crate) sw: f32,
    pub(crate) sh: f32,
    pub(crate) bank: Option<Bank<'a>>,
    pub(crate) step: f32,
    pub(crate) poses: Vec<ScenePose<'a>>,
}

impl<'a> SceneContext<'a> {
    pub(crate) fn build(
        analysis: &'a PhotoAnalysis,
        active_face: Option<usize>,
        mut forward: impl FnMut(P) -> Result<Option<P>>,
    ) -> Result<Self> {
        let sw = analysis.source_width.max(1) as f32;
        let sh = analysis.source_height.max(1) as f32;
        let bank = analysis.bank().filter(|_| analysis.proxy_width > 1 && analysis.proxy_height > 1);
        let step = if bank.is_some() {
            ((sw - 1.0) / (analysis.proxy_width - 1) as f32)
                .max((sh - 1.0) / (analysis.proxy_height - 1) as f32)
                .max(1.0)
        } else {
            2.0
        };

        let mut poses = Vec::new();
        for (i, pose) in analysis.context.poses.iter().enumerate() {
            if active_face.is_some_and(|fi| pose.face_index != Some(fi)) {
                continue;
            }
            if !pose.score.is_finite() || pose.score < KP_CONF {
                continue;
            }
            let mut kps = [None; 17];
            let mut kps_any = [None; 17];
            for k in 0..17 {
                let raw = pose.keypoints[k];
                if raw[0].is_finite() && raw[1].is_finite() && raw[2].is_finite() && raw[2] >= KP_CONF {
                    if let Some(mapped) = forward([raw[0], raw[1]])? {
                        if mapped[0].is_finite() && mapped[1].is_finite() {
                            kps_any[k] = Some(mapped);
                            if in_canvas(mapped, sw, sh) {
                                kps[k] = Some(mapped);
                            }
                        }
                    }
                }
            }
            let mask = analysis
                .body_shaping_materials
                .iter()
                .find(|m| m.pose_index == i)
                .and_then(|m| m.local_mask.as_ref())
                .filter(|m| m.validate().is_ok());
            poses.push(ScenePose {
                pose_index: i,
                face_index: pose.face_index,
                kps,
                kps_any,
                bbox: pose.bbox,
                mask,
                slot: analysis.owner_for_pose(i),
            });
        }
        Ok(Self {
            analysis,
            sw,
            sh,
            bank,
            step,
            poses,
        })
    }

    /// Derived (upper-neck midpoint, crown) in the same source pixels as the
    /// limb mask. The 106-point fallback has no measured crown.
    fn head_axis(&self, pose: &ScenePose<'_>) -> Option<(P, P)> {
        let face_index = pose.face_index?;
        let face = self.analysis.context.faces.get(face_index)?;
        let points = face.landmarks_194.as_deref()?;
        if points.len() != lm194::TOTAL || !points.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let arch = &points[lm194::CROWN_ARCH];
        if arch.first() == arch.last() {
            return None;
        }
        let crown = arch[arch.len() / 2];
        let neck = estimate_neck_anchors_for_face(self.analysis, face_index).ok()?;
        let base = mix(neck.kp0, neck.kp21, 0.5);
        (dot(sub(base, crown), neck.u_neck) > 0.0).then_some((base, crown))
    }

    fn is_person(&self, pose: &ScenePose<'_>, p: P) -> bool {
        let Some(bank) = self.bank else {
            return false;
        };
        if !in_canvas(p, self.sw, self.sh) {
            return false;
        }
        let pw = self.analysis.proxy_width as usize;
        let ph = self.analysis.proxy_height as usize;
        let x = ((p[0] * (pw - 1) as f32 / (self.sw - 1.0).max(1.0)).round() as isize)
            .clamp(0, pw as isize - 1) as usize;
        let y = ((p[1] * (ph - 1) as f32 / (self.sh - 1.0).max(1.0)).round() as isize)
            .clamp(0, ph as isize - 1) as usize;
        let cell = y * pw + x;
        let wp = LocalToneSemantic::WholePerson as usize;
        if let Some(slot) = pose.slot {
            if slot < bank.slots() {
                return bank.slot(cell, slot)[wp] >= 128;
            }
        }
        (0..bank.slots()).any(|s| bank.slot(cell, s)[wp] >= 128)
    }

    fn is_any_person(&self, p: P) -> bool {
        let Some(bank) = self.bank else {
            return false;
        };
        if !in_canvas(p, self.sw, self.sh) {
            return false;
        }
        let pw = self.analysis.proxy_width as usize;
        let ph = self.analysis.proxy_height as usize;
        let x = ((p[0] * (pw - 1) as f32 / (self.sw - 1.0).max(1.0)).round() as isize)
            .clamp(0, pw as isize - 1) as usize;
        let y = ((p[1] * (ph - 1) as f32 / (self.sh - 1.0).max(1.0)).round() as isize)
            .clamp(0, ph as isize - 1) as usize;
        let cell = y * pw + x;
        let wp = LocalToneSemantic::WholePerson as usize;
        (0..bank.slots()).any(|s| bank.slot(cell, s)[wp] >= 128)
    }

    fn local_class(&self, pose: &ScenePose<'_>, p: P) -> Option<u8> {
        pose.mask?.sample_source_class(p[0], p[1]).ok().flatten()
    }

    fn is_hand(&self, pose: &ScenePose<'_>, p: P) -> bool {
        matches!(self.local_class(pose, p), Some(5 | 6))
    }

    fn is_arm_or_hand(&self, pose: &ScenePose<'_>, p: P) -> bool {
        matches!(self.local_class(pose, p), Some(1..=6))
    }

    fn is_any_arm_or_hand(&self, p: P) -> bool {
        self.analysis.body_shaping_materials.iter().any(|m| {
            m.local_mask
                .as_ref()
                .and_then(|mask| mask.sample_source_class(p[0], p[1]).ok().flatten())
                .is_some_and(|c| matches!(c, 1..=6))
        })
    }

    /// Verify that a silhouette edge returned by `march_edge` terminates on true open background
    /// rather than an interior torso-arm/hand contact seam (`local_class in 1..=6`) or another
    /// person's silhouette.
    fn is_unoccluded_bg_edge(
        &self,
        pose: &ScenePose<'_>,
        edge: P,
        out_dir: P,
        step: f32,
    ) -> bool {
        let step = step.max(1.0);
        if self.is_arm_or_hand(pose, edge) || self.is_any_arm_or_hand(edge) {
            return false;
        }
        for mult in [1.5_f32, 3.0, 5.0] {
            let q = add(edge, mul(out_dir, mult * step));
            if !in_canvas(q, self.sw, self.sh) {
                continue;
            }
            if self.is_person(pose, q)
                || self.is_any_person(q)
                || self.is_arm_or_hand(pose, q)
                || self.is_any_arm_or_hand(q)
            {
                return false;
            }
        }
        true
    }

    /// Scan outward along `+dir` from `origin` while `inside(q)` is true, returning the
    /// boundary point where `inside` turns false.
    fn march_edge(
        &self,
        origin: P,
        dir: P,
        max_dist: f32,
        step: f32,
        inside: impl Fn(P) -> bool,
    ) -> Option<P> {
        let step = step.max(1.0);
        let n_steps = (max_dist / step).ceil().clamp(4.0, 512.0) as usize;
        // Find a starting inside point near origin (handles minor keypoint offset from silhouette center).
        let mut start_t = None;
        for j in 0..=4 {
            let t = j as f32 * step;
            if inside(add(origin, mul(dir, t))) {
                start_t = Some(t);
                break;
            }
        }
        let last_in = start_t?;
        for j in 1..=n_steps {
            let t = last_in + j as f32 * step;
            if t > max_dist {
                return None;
            }
            let q = add(origin, mul(dir, t));
            if !in_canvas(q, self.sw, self.sh) {
                return None;
            }
            if !inside(q) {
                // Binary refine edge
                let mut a = last_in + (j - 1) as f32 * step;
                let mut b = t;
                for _ in 0..6 {
                    let m = 0.5 * (a + b);
                    if inside(add(origin, mul(dir, m))) {
                        a = m;
                    } else {
                        b = m;
                    }
                }
                return Some(add(origin, mul(dir, 0.5 * (a + b))));
            }
        }
        None
    }

    /// Return a keypoint inside the canvas, or gently clamped if it sits within `margin_frac`
    /// of the frame border (so close-up portraits whose shoulder joint sits near the bottom/side
    /// edge still support shoulder controls).
    fn kp_near_canvas(&self, pose: &ScenePose<'_>, idx: usize, margin_frac: f32) -> Option<P> {
        if let Some(p) = pose.kps[idx] {
            return Some(p);
        }
        let p = pose.kps_any[idx]?;
        let mx = self.sw * margin_frac;
        let my = self.sh * margin_frac;
        if p[0] >= -mx && p[0] <= self.sw + mx && p[1] >= -my && p[1] <= self.sh + my {
            Some([
                p[0].clamp(1.0, (self.sw - 2.0).max(1.0)),
                p[1].clamp(1.0, (self.sh - 2.0).max(1.0)),
            ])
        } else {
            None
        }
    }

    /// Torso frame `(shoulder_mid, hip_mid, down_unit, lat_unit, torso_len, sh_w)`.
    /// `require_hips`: if false, projects a virtual torso length from shoulder width when hips are cropped.
    fn torso_frame(&self, pose: &ScenePose<'_>, require_hips: bool) -> Option<(P, P, P, P, f32, f32)> {
        let l_sh = if require_hips {
            pose.kps[KP_L_SH]?
        } else {
            self.kp_near_canvas(pose, KP_L_SH, 0.12)?
        };
        let r_sh = if require_hips {
            pose.kps[KP_R_SH]?
        } else {
            self.kp_near_canvas(pose, KP_R_SH, 0.12)?
        };
        let s = mix(l_sh, r_sh, 0.5);
        let sh_vec = sub(r_sh, l_sh);
        let sh_w = len(sh_vec);
        if sh_w < 8.0 {
            return None;
        }
        let mut lat = [sh_vec[0] / sh_w, sh_vec[1] / sh_w];
        if lat[0] < 0.0 {
            lat = [-lat[0], -lat[1]];
        }
        let mut down = normal(lat);
        if down[1] < 0.0 {
            down = [-down[0], -down[1]];
        }
        let h = match (pose.kps[KP_L_HIP], pose.kps[KP_R_HIP]) {
            (Some(lh), Some(rh)) => mix(lh, rh, 0.5),
            (Some(vis), None) | (None, Some(vis)) => {
                let tlen = dot(sub(vis, s), down).max(sh_w * 0.90);
                add(s, mul(down, tlen))
            }
            (None, None) => {
                if require_hips {
                    return None;
                }
                add(s, mul(down, 1.55 * sh_w))
            }
        };
        let t_vec = sub(h, s);
        let t_len = len(t_vec);
        if t_len < 10.0 {
            return None;
        }
        let down = [t_vec[0] / t_len, t_vec[1] / t_len];
        let mut lat = normal(down);
        if lat[0] < 0.0 {
            lat = [-lat[0], -lat[1]];
        }
        Some((s, h, down, lat, t_len, sh_w))
    }
}

/// Resolve which local mask class ID (`pair[0]` or `pair[1]`) belongs to a limb bone `(a -> b)`.
fn resolve_limb_class(
    mask: &LocalBodyShapingMask,
    a: P,
    b: P,
    pair: [u8; 2],
    other_bone: Option<(P, P)>,
) -> Option<u8> {
    let mut votes = [0u32; 2];
    for step in 1..=7 {
        let t = step as f32 / 8.0;
        let q = mix(a, b, t);
        if let Ok(Some(cls)) = mask.sample_source_class(q[0], q[1]) {
            if cls == pair[0] {
                votes[0] += 1;
            } else if cls == pair[1] {
                votes[1] += 1;
            }
        }
    }
    if votes[0] > votes[1] {
        return Some(pair[0]);
    }
    if votes[1] > votes[0] {
        return Some(pair[1]);
    }
    if votes[0] > 0 {
        return Some(pair[0]);
    }
    // Check slightly offset samples around midpoint when bone sits near edge (foreshortened seated leg).
    if let Some(d) = unit(sub(b, a)) {
        let n = normal(d);
        let mid = mix(a, b, 0.55);
        let span = (len(sub(b, a)) * 0.18).max(8.0);
        for off in [-1.0_f32, -0.5, 0.5, 1.0] {
            let q = add(mid, mul(n, off * span));
            if let Ok(Some(cls)) = mask.sample_source_class(q[0], q[1]) {
                if cls == pair[0] {
                    votes[0] += 1;
                } else if cls == pair[1] {
                    votes[1] += 1;
                }
            }
        }
        if votes[0] > votes[1] {
            return Some(pair[0]);
        }
        if votes[1] > votes[0] {
            return Some(pair[1]);
        }
    }
    // Fall back to disambiguating against the other leg/arm's dominant vote.
    if let Some((oa, ob)) = other_bone {
        let mut ov = [0u32; 2];
        for step in 2..=6 {
            let q = mix(oa, ob, step as f32 / 8.0);
            if let Ok(Some(cls)) = mask.sample_source_class(q[0], q[1]) {
                if cls == pair[0] {
                    ov[0] += 1;
                } else if cls == pair[1] {
                    ov[1] += 1;
                }
            }
        }
        if ov[0] > ov[1] {
            return Some(pair[1]);
        }
        if ov[1] > ov[0] {
            return Some(pair[0]);
        }
    }
    None
}

/// Scan a limb contour point along `+dir` from `center` for `own_cls`, treating any other leg/arm
/// class and background as clean `Outside` (never aborting with `Unknown`!).
fn scan_limb_half_edge(
    mask: &LocalBodyShapingMask,
    center: P,
    dir: P,
    own_cls: u8,
    max_dist: f32,
    sw: f32,
    sh: f32,
) -> Option<P> {
    let step = mask.source_from_mask[0].max(mask.source_from_mask[1]).max(1.0);
    let inside = |q: P| -> bool {
        if !in_canvas(q, sw, sh) {
            return false;
        }
        mask.sample_source_class(q[0], q[1]).ok().flatten() == Some(own_cls)
    };
    // Search slightly along +/-dir if bone centerline sits off-center of a bent/seated limb.
    let mut seed_t = None;
    for k in 0..=8 {
        let off = k as f32 * step * 1.5;
        if off > max_dist * 0.45 {
            break;
        }
        if inside(add(center, mul(dir, off))) {
            seed_t = Some(off);
            break;
        }
        if k > 0 && inside(add(center, mul(dir, -off))) {
            seed_t = Some(-off);
            break;
        }
    }
    let start_t = seed_t?;
    let n_steps = ((max_dist - start_t).max(step * 4.0) / step).ceil().clamp(4.0, 256.0) as usize;
    for j in 1..=n_steps {
        let t = start_t + j as f32 * step;
        if t > max_dist {
            return None;
        }
        let q = add(center, mul(dir, t));
        if !in_canvas(q, sw, sh) {
            return None;
        }
        if !inside(q) {
            // Skip if directly touching a hand pixel on this side (independent per-side gate!).
            if matches!(mask.sample_source_class(q[0], q[1]).ok().flatten(), Some(5 | 6)) {
                return None;
            }
            let mut a = start_t + (j - 1) as f32 * step;
            let mut b = t;
            for _ in 0..5 {
                let m = 0.5 * (a + b);
                if inside(add(center, mul(dir, m))) {
                    a = m;
                } else {
                    b = m;
                }
            }
            return Some(add(center, mul(dir, 0.5 * (a + b))));
        }
    }
    None
}
