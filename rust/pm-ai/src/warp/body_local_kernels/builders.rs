//! Per-feature analytic geometry builders for local body reshaping.
//!
//! Each builder reads forwarded pose keypoints, per-pose 11-class limb masks, and/or
//! `WholePerson` semantic masks to place smooth analytic kernels with zero Delaunay spikes,
//! zero `Sample::Unknown` cross-leg aborts, and soft hand/face/background protection.

use anyhow::Result;

use super::kernels::{
    normalize_cosine_overlaps, AnalyticOp, CosineControl, ProtectFlags, RadialCircle,
    VerticalTorsoStretch,
};
use super::masks::{BodyProtectMasks, LimbProtection};
use crate::analyzer::PhotoAnalysis;
use crate::body_parser::LocalToneSemantic;
use crate::body_shaping_local_v1::LocalBodyShapingMask;
use crate::warp::neck_anchors::{estimate_neck_anchors_for_face, forward_anchors_with};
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
fn add(a: P, b: P) -> P {
    [a[0] + b[0], a[1] + b[1]]
}
#[inline]
fn sub(a: P, b: P) -> P {
    [a[0] - b[0], a[1] - b[1]]
}
#[inline]
fn mul(a: P, k: f32) -> P {
    [a[0] * k, a[1] * k]
}
#[inline]
fn mix(a: P, b: P, t: f32) -> P {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}
#[inline]
fn dot(a: P, b: P) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}
#[inline]
fn len(a: P) -> f32 {
    a[0].hypot(a[1])
}
#[inline]
fn unit(a: P) -> Option<P> {
    let l = len(a);
    (l.is_finite() && l >= 1.5).then(|| [a[0] / l, a[1] / l])
}
#[inline]
fn normal(a: P) -> P {
    [-a[1], a[0]]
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

/// Find the farthest pixel of `cls` from `origin` inside the mask (used for cropped seated calves
/// whose ankles sit below the bottom frame border while upper calves are clearly visible).
fn infer_visible_limb_end(mask: &LocalBodyShapingMask, origin: P, cls: u8) -> Option<P> {
    let target_lbl = cls.saturating_mul(10);
    let mw = mask.width as usize;
    let mh = mask.height as usize;
    let mut count = 0usize;
    let mut best_d2 = 0.0_f32;
    let mut best_p = origin;
    let mut sum_x = 0.0_f32;
    let mut sum_y = 0.0_f32;
    for y in (0..mh).step_by(2) {
        let row = y * mw;
        let py = mask.roi_origin[1] + (y as f32 + 0.5) * mask.source_from_mask[1];
        for x in (0..mw).step_by(2) {
            if mask.encoded_labels[row + x] != target_lbl {
                continue;
            }
            let px = mask.roi_origin[0] + (x as f32 + 0.5) * mask.source_from_mask[0];
            count += 1;
            sum_x += px;
            sum_y += py;
            let d2 = (px - origin[0]).powi(2) + (py - origin[1]).powi(2);
            if d2 > best_d2 {
                best_d2 = d2;
                best_p = [px, py];
            }
        }
    }
    if count < 45 || best_d2 < 900.0 {
        return None;
    }
    let centroid = [sum_x / count as f32, sum_y / count as f32];
    let dir = unit(sub(centroid, origin))?;
    let proj = dot(sub(best_p, origin), dir).max(len(sub(centroid, origin)) * 1.4);
    Some(add(origin, mul(dir, proj)))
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

// ============================================================================
// 1. Unified Slim Legs (`thigh` + `calf`, bidirectional `[-100, +100]`)
// ============================================================================

pub(crate) fn build_slim_legs(
    ctx: &SceneContext<'_>,
    raw_thigh: f32,
    raw_calf: f32,
) -> (Option<AnalyticOp>, bool, bool, &'static str, &'static str) {
    let t_s = (raw_thigh / 100.0).clamp(-1.0, 1.0);
    let c_s = (raw_calf / 100.0).clamp(-1.0, 1.0);
    let mut thigh_avail = false;
    let mut calf_avail = false;
    let mut controls = Vec::new();

    for pose in &ctx.poses {
        let Some(mask) = pose.mask else {
            continue;
        };
        let l_thigh_bone = pose.kps[KP_L_HIP].zip(pose.kps[KP_L_KNEE]);
        let r_thigh_bone = pose.kps[KP_R_HIP].zip(pose.kps[KP_R_KNEE]);
        let l_calf_bone_raw = pose.kps[KP_L_KNEE].zip(pose.kps[KP_L_ANK]);
        let r_calf_bone_raw = pose.kps[KP_R_KNEE].zip(pose.kps[KP_R_ANK]);

        let l_t_cls = l_thigh_bone.and_then(|(a, b)| resolve_limb_class(mask, a, b, [7, 9], r_thigh_bone));
        let r_t_cls = r_thigh_bone.and_then(|(a, b)| resolve_limb_class(mask, a, b, [7, 9], l_thigh_bone));
        // If both sides voted the same class due to overlap, resolve by side preference.
        let (l_t_cls, r_t_cls) = match (l_t_cls, r_t_cls) {
            (Some(a), Some(b)) if a == b => (Some(7), Some(9)),
            other => other,
        };

        let mut l_c_cls = l_calf_bone_raw
            .and_then(|(a, b)| resolve_limb_class(mask, a, b, [8, 10], r_calf_bone_raw));
        let mut r_c_cls = r_calf_bone_raw
            .and_then(|(a, b)| resolve_limb_class(mask, a, b, [8, 10], l_calf_bone_raw));
        // If ankles are off-frame (seated portrait) but knees + calf classes 8/10 are visible:
        let l_calf_bone = l_calf_bone_raw.or_else(|| {
            let knee = pose.kps[KP_L_KNEE]?;
            let cls = l_c_cls.unwrap_or(8);
            let end = infer_visible_limb_end(mask, knee, cls)?;
            l_c_cls = Some(cls);
            Some((knee, end))
        });
        let r_calf_bone = r_calf_bone_raw.or_else(|| {
            let knee = pose.kps[KP_R_KNEE]?;
            let cls = r_c_cls.unwrap_or(10);
            let end = infer_visible_limb_end(mask, knee, cls)?;
            r_c_cls = Some(cls);
            Some((knee, end))
        });
        let (l_c_cls, r_c_cls) = match (l_c_cls, r_c_cls) {
            (Some(a), Some(b)) if a == b => (Some(8), Some(10)),
            other => other,
        };

        // Process each leg independently.
        for (thigh_bone, thigh_cls, calf_bone, calf_cls) in [
            (l_thigh_bone, l_t_cls, l_calf_bone, l_c_cls),
            (r_thigh_bone, r_t_cls, r_calf_bone, r_c_cls),
        ] {
            let mut leg_controls = Vec::new();
            let knee_s = 0.5 * (t_s + c_s);

            // Thigh: 4 slices along hip -> knee (works cleanly on seated and standing poses).
            if let (Some((hip, knee)), Some(cls)) = (thigh_bone, thigh_cls) {
                if let Some(down) = unit(sub(knee, hip)) {
                    let bone_len = len(sub(knee, hip));
                    let n = normal(down);
                    let max_scan = bounded_radius(bone_len * 0.95, 24.0, ctx.sw.min(ctx.sh) * 0.30);
                    let mut hits = 0usize;
                    for (idx, &t) in [0.18_f32, 0.40, 0.62, 0.84].iter().enumerate() {
                        let c = mix(hip, knee, t);
                        let e_pos = scan_limb_half_edge(mask, c, n, cls, max_scan, ctx.sw, ctx.sh);
                        let e_neg = scan_limb_half_edge(mask, c, mul(n, -1.0), cls, max_scan, ctx.sw, ctx.sh);
                        let slice_c = match (e_pos, e_neg) {
                            (Some(a), Some(b)) => mix(a, b, 0.5),
                            _ => c,
                        };
                        let w_taper = [0.78_f32, 1.00, 1.00, 0.88][idx];
                        for edge_opt in [e_pos, e_neg] {
                            let Some(edge) = edge_opt else { continue };
                            let half_w = len(sub(edge, slice_c)).max(4.0);
                            hits += 1;
                            if t_s.abs() < 1e-4 {
                                continue;
                            }
                            let Some(in_dir) = unit(sub(slice_c, edge)) else { continue };
                            let radius = bounded_radius(half_w * 1.45, 14.0, ctx.sw.min(ctx.sh) * 0.16);
                            let shift = half_w * 0.175 * w_taper * t_s;
                            let bg_mode = if t_s > 0.0 { 1 } else { 2 };
                            if let Some(ctrl) = CosineControl::new(
                                edge,
                                in_dir,
                                radius,
                                shift,
                                ProtectFlags {
                                    face: true,
                                    limbs: LimbProtection::Hands,
                                    bg_mode,
                                },
                            ) {
                                leg_controls.push(ctrl);
                            }
                        }
                    }
                    if hits >= 2 {
                        thigh_avail = true;
                    }
                }
            }

            // Calf: 5 slices starting at the shared knee `(T + C) / 2` -> ankle.
            if let (Some((knee, ankle)), Some(cls)) = (calf_bone, calf_cls) {
                if let Some(down) = unit(sub(ankle, knee)) {
                    let bone_len = len(sub(ankle, knee));
                    let n = normal(down);
                    let max_scan = bounded_radius(bone_len * 0.75, 18.0, ctx.sw.min(ctx.sh) * 0.22);
                    let mut hits = 0usize;
                    for (idx, &t) in [0.02_f32, 0.24, 0.46, 0.68, 0.88].iter().enumerate() {
                        let c = mix(knee, ankle, t);
                        // At the knee junction (idx == 0), accept calf or thigh class seamlessly.
                        let scan_cls = cls;
                        let e_pos = scan_limb_half_edge(mask, c, n, scan_cls, max_scan, ctx.sw, ctx.sh);
                        let e_neg = scan_limb_half_edge(mask, c, mul(n, -1.0), scan_cls, max_scan, ctx.sw, ctx.sh);
                        let slice_c = match (e_pos, e_neg) {
                            (Some(a), Some(b)) => mix(a, b, 0.5),
                            _ => c,
                        };
                        let s_eff = if idx == 0 { knee_s } else { c_s };
                        let w_taper = [0.70_f32, 0.96, 1.00, 0.90, 0.72][idx];
                        for edge_opt in [e_pos, e_neg] {
                            let Some(edge) = edge_opt else { continue };
                            let half_w = len(sub(edge, slice_c)).max(3.5);
                            hits += 1;
                            if s_eff.abs() < 1e-4 {
                                continue;
                            }
                            let Some(in_dir) = unit(sub(slice_c, edge)) else { continue };
                            let radius = bounded_radius(half_w * 1.50, 12.0, ctx.sw.min(ctx.sh) * 0.14);
                            let shift = half_w * 0.18 * w_taper * s_eff;
                            let bg_mode = if s_eff > 0.0 { 1 } else { 2 };
                            if let Some(ctrl) = CosineControl::new(
                                edge,
                                in_dir,
                                radius,
                                shift,
                                ProtectFlags {
                                    face: true,
                                    limbs: LimbProtection::Hands,
                                    bg_mode,
                                },
                            ) {
                                leg_controls.push(ctrl);
                            }
                        }
                    }
                    if hits >= 2 {
                        calf_avail = true;
                    }
                }
            }

            normalize_cosine_overlaps(&mut leg_controls);
            controls.extend(leg_controls);
        }
    }

    let op = AnalyticOp::cosine_additive(controls);
    let t_reason = if thigh_avail {
        "smooth meshless cosine thigh warp"
    } else {
        "no visible thigh mask/keypoints"
    };
    let c_reason = if calf_avail {
        "smooth meshless cosine calf warp"
    } else {
        "no visible calf mask/keypoints"
    };
    (op, thigh_avail, calf_avail, t_reason, c_reason)
}

// ============================================================================
// 2. Shoulder Width (`shoulder_width`, bidirectional `[-100, +100]`, hip-free)
// ============================================================================

pub(crate) fn build_shoulder_width(
    ctx: &SceneContext<'_>,
    raw: f32,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    let s = (raw / 100.0).clamp(-1.0, 1.0);
    let mut avail = false;
    let mut controls = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, _, down, lat, _, sh_w)) = ctx.torso_frame(pose, false) else {
            continue;
        };
        let (Some(l_sh), Some(r_sh)) = (
            ctx.kp_near_canvas(pose, KP_L_SH, 0.12),
            ctx.kp_near_canvas(pose, KP_R_SH, 0.12),
        ) else {
            continue;
        };
        // Ensure side_l is toward -lat and side_r is toward +lat.
        let (left_pt, right_pt) = if dot(sub(r_sh, l_sh), lat) >= 0.0 {
            (l_sh, r_sh)
        } else {
            (r_sh, l_sh)
        };
        let mut person_controls = Vec::new();
        for (sh_pt, out_dir) in [(left_pt, mul(lat, -1.0)), (right_pt, lat)] {
            let max_scan = sh_w * 0.65;
            let raw_edge = ctx
                .march_edge(sh_pt, out_dir, max_scan, ctx.step, |q| ctx.is_person(pose, q))
                .unwrap_or_else(|| add(sh_pt, mul(out_dir, 0.20 * sh_w)));
            let edge = [
                raw_edge[0].clamp(2.0, (ctx.sw - 3.0).max(2.0)),
                raw_edge[1].clamp(2.0, (ctx.sh - 3.0).max(2.0)),
            ];
            avail = true;
            if s.abs() < 1e-4 {
                continue;
            }
            // Three vertically staggered wide-radius deltoid anchors (zero sharp shoulder horns!).
            let offsets = [-0.04_f32, 0.14, 0.32];
            let weights = if s >= 0.0 {
                [0.65_f32, 1.00, 0.72]
            } else {
                [0.95_f32, 0.88, 0.75]
            };
            let radius = bounded_radius(0.44 * sh_w, 18.0, ctx.sw.min(ctx.sh) * 0.24);
            let base_shift = 0.095 * sh_w * s;
            let bg_mode = if s > 0.0 { 2 } else { 1 };
            for j in 0..3 {
                let anchor = add(edge, mul(down, offsets[j] * sh_w));
                if !in_canvas(anchor, ctx.sw, ctx.sh) {
                    continue;
                }
                // Keep outer anchor cleanly away from spine center.
                if len(sub(anchor, sh_mid)) < 0.25 * sh_w {
                    continue;
                }
                if let Some(ctrl) = CosineControl::new(
                    anchor,
                    out_dir,
                    radius,
                    base_shift * weights[j],
                    ProtectFlags {
                        face: true,
                        limbs: LimbProtection::Hands,
                        bg_mode,
                    },
                ) {
                    person_controls.push(ctrl);
                }
            }
        }
        normalize_cosine_overlaps(&mut person_controls);
        controls.extend(person_controls);
    }

    let op = AnalyticOp::cosine_additive(controls);
    let reason = if avail {
        "smooth meshless cosine shoulder-width warp"
    } else {
        "missing visible shoulders"
    };
    (op, avail, reason)
}

// ============================================================================
// 3. Right-Angle Shoulder (`right_shoulder`, `[0, 100]`, hip-free)
// ============================================================================

pub(crate) fn build_right_shoulder(
    ctx: &SceneContext<'_>,
    raw: f32,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    let s = (raw / 100.0).clamp(0.0, 1.0);
    let mut avail = false;
    let mut controls = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, _, down, lat, _, sh_w)) = ctx.torso_frame(pose, false) else {
            continue;
        };
        let (Some(l_sh), Some(r_sh)) = (
            ctx.kp_near_canvas(pose, KP_L_SH, 0.12),
            ctx.kp_near_canvas(pose, KP_R_SH, 0.12),
        ) else {
            continue;
        };
        let (left_pt, right_pt) = if dot(sub(r_sh, l_sh), lat) >= 0.0 {
            (l_sh, r_sh)
        } else {
            (r_sh, l_sh)
        };
        // Sternal notch reference anchor sits below shoulder midpoint along torso axis.
        let k8 = add(sh_mid, mul(down, 0.22 * sh_w));
        let mut person_controls = Vec::new();

        for (sh_pt, out_dir) in [(left_pt, mul(lat, -1.0)), (right_pt, lat)] {
            let max_scan = sh_w * 0.65;
            let raw_edge = ctx
                .march_edge(sh_pt, out_dir, max_scan, ctx.step, |q| ctx.is_person(pose, q))
                .unwrap_or_else(|| add(sh_pt, mul(out_dir, 0.20 * sh_w)));
            let s_edge = [
                raw_edge[0].clamp(2.0, (ctx.sw - 3.0).max(2.0)),
                raw_edge[1].clamp(2.0, (ctx.sh - 3.0).max(2.0)),
            ];
            avail = true;
            if s < 1e-4 {
                continue;
            }
            // Outward & gently upward direction away from sternal notch K8: squares sloped
            // shoulders cleanly without shrugging them vertically into the neck/ears.
            let Some(push_dir) = unit(sub(s_edge, k8)) else {
                continue;
            };
            let b_anchor = add(s_edge, mul(down, 0.18 * sh_w));
            let r_s = bounded_radius(0.36 * sh_w, 16.0, ctx.sw.min(ctx.sh) * 0.20);
            let r_b = bounded_radius(0.30 * sh_w, 14.0, ctx.sw.min(ctx.sh) * 0.17);
            for (anchor, radius, weight) in [(s_edge, r_s, 1.0_f32), (b_anchor, r_b, 0.67_f32)] {
                if !in_canvas(anchor, ctx.sw, ctx.sh) {
                    continue;
                }
                if let Some(ctrl) = CosineControl::new(
                    anchor,
                    push_dir,
                    radius,
                    0.075 * sh_w * weight * s,
                    ProtectFlags {
                        face: true,
                        limbs: LimbProtection::Hands,
                        bg_mode: 2,
                    },
                ) {
                    person_controls.push(ctrl);
                }
            }
        }
        normalize_cosine_overlaps(&mut person_controls);
        controls.extend(person_controls);
    }

    let op = AnalyticOp::cosine_additive(controls);
    let reason = if avail {
        "smooth meshless outward-square right-shoulder warp"
    } else {
        "missing visible shoulders"
    };
    (op, avail, reason)
}

// ============================================================================
// 4. Swan Neck (`swan_neck`, `[0, 100]`)
// ============================================================================

pub(crate) fn build_swan_neck(
    ctx: &SceneContext<'_>,
    raw: f32,
    active_face: Option<usize>,
    mut forward: impl FnMut(P) -> Result<Option<P>>,
) -> Result<(Option<AnalyticOp>, bool, &'static str)> {
    let s = (raw / 100.0).clamp(0.0, 1.0);
    let mut avail = false;
    let mut controls = Vec::new();

    for fi in 0..ctx.analysis.context.faces.len() {
        if active_face.is_some_and(|af| af != fi) {
            continue;
        }
        let Ok(raw_anc) = estimate_neck_anchors_for_face(ctx.analysis, fi) else {
            continue;
        };
        if raw_anc.overlap_blocked {
            continue;
        }
        let Some(anc) = forward_anchors_with(&raw_anc, &mut forward)? else {
            continue;
        };
        // Tight face-only headshots have no visible shoulder/trapezius slope to sculpt.
        if anc.frontal_jaw_w > 0.45 * ctx.sh {
            continue;
        }

        let down = anc.u_neck;
        let up_dir = mul(down, -1.0);
        let lat = anc.u_lat;
        let neck_w = (anc.half_w_top + anc.half_w_bot).max(12.0);
        if anc.neck_len < 0.10 * neck_w {
            continue;
        }

        let scene_pose = ctx
            .poses
            .iter()
            .filter(|p| p.face_index == Some(fi))
            .max_by_key(|p| {
                usize::from(p.kps_any[KP_L_SH].is_some())
                    + usize::from(p.kps_any[KP_R_SH].is_some())
                    + usize::from(p.mask.is_some())
            });

        // Pair each shoulder with its anatomical elbow BEFORE sorting into viewer-left (-lat)
        // and viewer-right (+lat) so mirrored or back-facing poses never cross shoulders or arms.
        let mut raw_pairs: [Option<(P, Option<P>)>; 2] = [None, None];
        if let Some(pose) = scene_pose {
            raw_pairs[0] = ctx
                .kp_near_canvas(pose, KP_L_SH, 0.12)
                .map(|sh| (sh, pose.kps_any[KP_L_ELB]));
            raw_pairs[1] = ctx
                .kp_near_canvas(pose, KP_R_SH, 0.12)
                .map(|sh| (sh, pose.kps_any[KP_R_ELB]));
        }
        if raw_pairs[0].is_none() && raw_pairs[1].is_none() {
            raw_pairs[0] = anc.shoulder_left.map(|sh| (sh, None));
            raw_pairs[1] = anc.shoulder_right.map(|sh| (sh, None));
        }

        let mut left_side: Option<(P, Option<P>)> = None;
        let mut right_side: Option<(P, Option<P>)> = None;
        let min_sh_offset = anc.half_w_bot + 0.25 * neck_w;
        match (raw_pairs[0], raw_pairs[1]) {
            (Some(a), Some(b)) => {
                let pa = dot(sub(a.0, anc.neck_bot_c), lat);
                let pb = dot(sub(b.0, anc.neck_bot_c), lat);
                let (cand_l, proj_l, cand_r, proj_r) = if pa <= pb {
                    (a, pa, b, pb)
                } else {
                    (b, pb, a, pa)
                };
                if proj_l < -min_sh_offset {
                    left_side = Some(cand_l);
                }
                if proj_r > min_sh_offset {
                    right_side = Some(cand_r);
                }
            }
            (Some(one), None) | (None, Some(one)) => {
                let p = dot(sub(one.0, anc.neck_bot_c), lat);
                if p < -min_sh_offset {
                    left_side = Some(one);
                } else if p > min_sh_offset {
                    right_side = Some(one);
                }
            }
            (None, None) => {}
        }

        if left_side.is_none() && right_side.is_none() {
            continue;
        }

        // Side-profile separation gate: when both shoulders and upper-arm masks are visible,
        // require shoulder span S >= M and |M/S - 1| >= 0.35 (rejects collapsed side profiles).
        let sh_span_both = left_side.zip(right_side).map(|(l, r)| len(sub(r.0, l.0)));
        if let Some(s_span) = sh_span_both {
            if s_span < 1.15 * neck_w {
                continue;
            }
            if let Some(pose) = scene_pose {
                if let Some(mask) = pose.mask {
                    let l_bone = pose.kps[KP_L_SH].zip(pose.kps[KP_L_ELB]);
                    let r_bone = pose.kps[KP_R_SH].zip(pose.kps[KP_R_ELB]);
                    let mut max_arm_w = 0.0_f32;
                    for (bone, other) in [(l_bone, r_bone), (r_bone, l_bone)] {
                        if let Some((a, b)) = bone {
                            if let (Some(cls), Some(u_b)) = (
                                resolve_limb_class(mask, a, b, [1, 3], other),
                                unit(sub(b, a)),
                            ) {
                                let mid = mix(a, b, 0.35);
                                let n = normal(u_b);
                                let scan_lim = bounded_radius(len(sub(b, a)) * 0.75, 16.0, s_span * 0.85);
                                if let (Some(ep), Some(en)) = (
                                    scan_limb_half_edge(mask, mid, n, cls, scan_lim, ctx.sw, ctx.sh),
                                    scan_limb_half_edge(
                                        mask,
                                        mid,
                                        mul(n, -1.0),
                                        cls,
                                        scan_lim,
                                        ctx.sw,
                                        ctx.sh,
                                    ),
                                ) {
                                    max_arm_w = max_arm_w.max(len(sub(ep, en)));
                                }
                            }
                        }
                    }
                    if max_arm_w > 0.0
                        && (s_span < max_arm_w || (max_arm_w / s_span - 1.0).abs() < 0.35)
                    {
                        continue;
                    }
                }
            }
        }

        // Torso axis for the 120-degree raised-arm ceiling gate and sternal-notch anchor K8.
        let (sh_mid, torso_down, sh_w_est) = match (left_side, right_side) {
            (Some(l), Some(r)) => {
                let sm = mix(l.0, r.0, 0.5);
                let sw_est = len(sub(r.0, l.0)).max(neck_w * 1.8);
                let td = scene_pose
                    .and_then(|p| p.kps[KP_L_HIP].zip(p.kps[KP_R_HIP]))
                    .and_then(|(lh, rh)| unit(sub(mix(lh, rh, 0.5), sm)))
                    .filter(|&u| dot(u, down) > 0.5)
                    .unwrap_or(down);
                (sm, td, sw_est)
            }
            (Some(one), None) | (None, Some(one)) => {
                let half_est = dot(sub(one.0, anc.neck_bot_c), lat).abs().max(neck_w * 0.9);
                (
                    add(anc.neck_bot_c, mul(down, anc.neck_len * 0.45)),
                    down,
                    2.0 * half_est,
                )
            }
            (None, None) => continue,
        };
        // Sternal chest reference K8 sits below shoulder midpoint along torso axis so u(K8 - P2)
        // pulls the bulky upper trapezius ridge cleanly down-and-inward (~57-62 deg below horizontal).
        let k8 = add(sh_mid, mul(torso_down, 0.32 * sh_w_est));

        // Semantic bank lookup scoped to this person's slot for clean upper-trapezius ridge marching.
        let owner_slot = scene_pose.and_then(|p| p.slot).or_else(|| {
            ctx.bank.and_then(|bank| {
                ctx.analysis
                    .slot_faces()
                    .iter()
                    .take(bank.slots())
                    .position(|&sfi| sfi >= 0 && sfi as usize == fi)
            })
        });
        let pw = ctx.analysis.proxy_width as usize;
        let ph = ctx.analysis.proxy_height as usize;
        let sample_slot_sem = |q: P, sem: usize, own_only: bool| -> u8 {
            let Some(bank) = ctx.bank else {
                return 0;
            };
            if !in_canvas(q, ctx.sw, ctx.sh) || pw <= 1 || ph <= 1 {
                return 0;
            }
            let x = ((q[0] * (pw - 1) as f32 / (ctx.sw - 1.0).max(1.0)).round() as isize)
                .clamp(0, pw as isize - 1) as usize;
            let y = ((q[1] * (ph - 1) as f32 / (ctx.sh - 1.0).max(1.0)).round() as isize)
                .clamp(0, ph as isize - 1) as usize;
            let cell = y * pw + x;
            if own_only {
                if let Some(slot) = owner_slot {
                    if slot < bank.slots() {
                        return bank.slot(cell, slot)[sem];
                    }
                }
            }
            (0..bank.slots())
                .map(|sl| bank.slot(cell, sl)[sem])
                .max()
                .unwrap_or(0)
        };
        let is_shoulder_body = |q: P| -> bool {
            in_canvas(q, ctx.sw, ctx.sh)
                && sample_slot_sem(q, LocalToneSemantic::WholePerson as usize, true) >= 128
                && sample_slot_sem(q, LocalToneSemantic::Hair as usize, false) < 128
                && sample_slot_sem(q, LocalToneSemantic::AllFace as usize, false) < 128
        };
        let is_clean_bg = |q: P| -> bool {
            in_canvas(q, ctx.sw, ctx.sh)
                && sample_slot_sem(q, LocalToneSemantic::WholePerson as usize, true) < 96
                && sample_slot_sem(q, LocalToneSemantic::Hair as usize, false) < 64
                && sample_slot_sem(q, LocalToneSemantic::AllFace as usize, false) < 64
        };

        // March upward from a seed along the neck-to-shoulder line to locate the true unoccluded
        // upper trapezius / shoulder ridge silhouette (explicitly rejecting hair/face occlusion).
        let min_down_from_top = 0.42 * anc.neck_len;
        let probe_trapezius_ridge = |seed: P, span: f32| -> Option<P> {
            ctx.bank?;
            if !in_canvas(seed, ctx.sw, ctx.sh) {
                return None;
            }
            let step = ctx.step.max(1.0);
            let mut start_pt = None;
            if is_shoulder_body(seed) {
                start_pt = Some(seed);
            } else {
                let max_down = (0.22 * span).max(step * 2.0);
                let n_down = (max_down / step).ceil().clamp(2.0, 64.0) as usize;
                for j in 1..=n_down {
                    let q = add(seed, mul(down, j as f32 * step));
                    if is_shoulder_body(q) {
                        start_pt = Some(q);
                        break;
                    }
                }
            }
            let start = start_pt?;
            let headroom = (dot(sub(start, anc.neck_top_c), down) - min_down_from_top).max(0.0);
            let max_up = headroom.min(0.55 * span);
            if max_up < step {
                return None;
            }
            let edge = ctx.march_edge(start, up_dir, max_up, step, is_shoulder_body)?;
            if dot(sub(edge, anc.neck_top_c), down) < min_down_from_top {
                return None;
            }
            if dot(sub(edge, seed), down) > 0.20 * span {
                return None;
            }
            let above1 = add(edge, mul(up_dir, 1.5 * step));
            let above2 = add(edge, mul(up_dir, 3.0 * step));
            (is_clean_bg(above1) || is_clean_bg(above2)).then_some(edge)
        };

        let mut person_controls = Vec::new();
        let side_specs = [
            (anc.kp1, mul(lat, -1.0), left_side, anc.left_valid),
            (anc.kp20, lat, right_side, anc.right_valid),
        ];

        for (corner, out_dir, side_opt, side_valid) in side_specs {
            if !side_valid {
                continue;
            }
            let Some((sh, elb_opt)) = side_opt else {
                continue;
            };
            let lat_span = dot(sub(sh, corner), out_dir);
            if lat_span < 0.30 * neck_w {
                continue;
            }
            // 120-degree arm/shoulder angle ceiling gate: suppress when arm is raised above 120 deg
            // from the downward torso axis (cos(120 deg) = -0.5).
            if let Some(elb) = elb_opt {
                if len(sub(elb, sh)) >= 0.25 * neck_w {
                    if let Some(u_arm) = unit(sub(elb, sh)) {
                        if dot(u_arm, torso_down) < -0.5 {
                            continue;
                        }
                    }
                }
            }

            let span = len(sub(sh, corner)).max(neck_w * 0.55);
            let t2 = 0.30_f32;
            let t3 = 0.62_f32;
            let seed2 = mix(corner, sh, t2);
            let seed3 = mix(corner, sh, t3);

            let hit2 = probe_trapezius_ridge(seed2, span);
            let hit3 = probe_trapezius_ridge(seed3, span);

            // Anatomical shoulder ridge fallback sits ~0.22*span above humeral joint `sh`,
            // clamped strictly below mid-neck so it never climbs toward the jawline.
            let raw_sh_ridge = add(sh, mul(up_dir, 0.22 * span));
            let sh_ridge_down = dot(sub(raw_sh_ridge, anc.neck_top_c), down).max(0.65 * anc.neck_len);
            let sh_ridge = add(
                anc.neck_top_c,
                add(
                    mul(down, sh_ridge_down),
                    mul(out_dir, dot(sub(raw_sh_ridge, anc.neck_top_c), out_dir)),
                ),
            );

            let (p2, p3) = match (hit2, hit3) {
                (Some(e2), Some(e3)) => (e2, e3),
                (None, Some(e3)) => {
                    // Outer trapezius ridge confirmed, inner slope occluded by hair/collar:
                    // interpolate cleanly along the upper ridge from neck corner to confirmed P3.
                    let interp = mix(corner, e3, t2 / t3);
                    (add(interp, mul(up_dir, 0.03 * span)), e3)
                }
                (Some(e2), None) => {
                    let frac = (t3 - t2) / (1.0 - t2);
                    (e2, mix(e2, sh_ridge, frac))
                }
                (None, None) => (
                    add(mix(corner, sh_ridge, t2), mul(up_dir, 0.03 * span)),
                    mix(corner, sh_ridge, t3),
                ),
            };

            if !in_canvas(p2, ctx.sw, ctx.sh) || p2[1] > ctx.sh * 0.985 {
                continue;
            }
            let l_ab = len(sub(p3, p2));
            if l_ab < 6.0 {
                continue;
            }
            let Some(pull_dir) = unit(sub(k8, p2)) else {
                continue;
            };
            // Pull must have a genuine downward-and-inward trapezius-slimming component.
            if dot(pull_dir, down) < 0.25 || dot(pull_dir, out_dir) > -0.10 {
                continue;
            }

            avail = true;
            if s < 1e-4 {
                continue;
            }

            // Cap inner kernel radius strictly shy of the throat centerline so collar V-neck,
            // necklaces, bows, and center chest straps remain completely undisturbed.
            let lat_from_center = dot(sub(p2, anc.neck_bot_c), out_dir).max(anc.half_w_bot);
            let max_r2_center = (lat_from_center * 0.92).max(12.0);
            let r2 = bounded_radius((1.5 * l_ab).min(max_r2_center), 14.0, ctx.sw.min(ctx.sh) * 0.14);
            let r3 = bounded_radius(l_ab, 12.0, ctx.sw.min(ctx.sh) * 0.10);
            let shift2 = (0.34 * l_ab * s).min(0.32 * r2);
            // Combined with P2's 0.25 cosine overlap at P3 (after overlap normalization), 0.58*shift2
            // delivers ~0.71*shift2 net drop at P3, leveling sloped trapezius cleanly without a scoop.
            let shift3 = (0.58 * shift2).min(0.30 * r3);

            for (anchor, radius, shift) in [(p2, r2, shift2), (p3, r3, shift3)] {
                if !in_canvas(anchor, ctx.sw, ctx.sh) {
                    continue;
                }
                if let Some(ctrl) = CosineControl::new(
                    anchor,
                    pull_dir,
                    radius,
                    shift,
                    ProtectFlags {
                        face: true,
                        limbs: LimbProtection::Hands,
                        bg_mode: 1,
                    },
                ) {
                    person_controls.push(ctrl);
                }
            }
        }

        normalize_cosine_overlaps(&mut person_controls);
        controls.extend(person_controls);
    }

    let op = AnalyticOp::cosine_additive(controls);
    let reason = if avail {
        "smooth meshless trapezius swan-neck warp"
    } else {
        "requires visible shoulder/trapezius anchors"
    };
    Ok((op, avail, reason))
}

// ============================================================================
// 5. Hips / Buttock Enhance (`hips`, `[0, 100]`, 2-round self-refresh cosine)
// ============================================================================

pub(crate) fn build_hips(
    ctx: &SceneContext<'_>,
    raw: f32,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    let s = (raw / 100.0).clamp(0.0, 1.0);
    let mut avail = false;
    let mut round1 = Vec::new();
    let mut round2 = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, hip_mid, down, lat, torso_len, sh_w)) = ctx.torso_frame(pose, true) else {
            continue;
        };
        if !in_canvas(hip_mid, ctx.sw, ctx.sh) {
            continue;
        }
        // Greater trochanter sits slightly below hip joint midpoint.
        let trochanter_c = add(hip_mid, mul(down, 0.08 * torso_len));
        let hip_scan_c = if in_canvas(trochanter_c, ctx.sw, ctx.sh) {
            trochanter_c
        } else {
            hip_mid
        };
        let max_scan = (sh_w * 1.15).max(torso_len * 0.75);
        // Treat arm/hand classes (1..=6) as Outside so hanging wrists beside the hips
        // never create triangular wing artifacts or block the true hip contour.
        let is_torso_or_hip = |q: P| ctx.is_person(pose, q) && !ctx.is_arm_or_hand(pose, q);
        let hip_l = ctx.march_edge(hip_scan_c, mul(lat, -1.0), max_scan, ctx.step, is_torso_or_hip);
        let hip_r = ctx.march_edge(hip_scan_c, lat, max_scan, ctx.step, is_torso_or_hip);
        let (Some(hl), Some(hr)) = (hip_l, hip_r) else {
            continue;
        };
        let hip_span = len(sub(hr, hl));
        if hip_span < 12.0 {
            continue;
        }
        avail = true;
        if s < 1e-4 {
            continue;
        }

        // Round 1: wide, smooth ±25° outward-downward rounding at left & right hip curves.
        let cos25 = (25.0_f32).to_radians().cos();
        let sin25 = (25.0_f32).to_radians().sin();
        let radius_hip = bounded_radius(0.58 * hip_span, 24.0, ctx.sw.min(ctx.sh) * 0.25);
        let shift_hip = 0.095 * hip_span * s;
        for (edge, out_lat) in [(hl, mul(lat, -1.0)), (hr, lat)] {
            let dir = add(mul(out_lat, cos25), mul(down, sin25));
            if let Some(ctrl) = CosineControl::new(
                edge,
                dir,
                radius_hip,
                shift_hip,
                ProtectFlags {
                    face: true,
                    limbs: LimbProtection::ArmsAndHands,
                    bg_mode: 2,
                },
            ) {
                round1.push(ctrl);
            }
        }

        // Round 2: subtle complementary waist tuck to preserve natural hourglass silhouette.
        let waist_c = mix(sh_mid, hip_mid, 0.65);
        if in_canvas(waist_c, ctx.sw, ctx.sh) {
            let wl = ctx.march_edge(waist_c, mul(lat, -1.0), max_scan, ctx.step, is_torso_or_hip);
            let wr = ctx.march_edge(waist_c, lat, max_scan, ctx.step, is_torso_or_hip);
            if let (Some(wl), Some(wr)) = (wl, wr) {
                let waist_span = len(sub(wr, wl)).max(12.0);
                let radius_w = bounded_radius(0.42 * waist_span, 18.0, ctx.sw.min(ctx.sh) * 0.18);
                let shift_w = 0.032 * waist_span * s;
                for (edge, in_lat) in [(wl, lat), (wr, mul(lat, -1.0))] {
                    if let Some(ctrl) = CosineControl::new(
                        edge,
                        in_lat,
                        radius_w,
                        shift_w,
                        ProtectFlags {
                            face: true,
                            limbs: LimbProtection::ArmsAndHands,
                            bg_mode: 1,
                        },
                    ) {
                        round2.push(ctrl);
                    }
                }
            }
        }
    }

    let op = if !round1.is_empty() {
        let rounds = if round2.is_empty() {
            vec![round1]
        } else {
            vec![round1, round2]
        };
        AnalyticOp::cosine_self_refresh(rounds)
    } else {
        None
    };
    let reason = if avail {
        "smooth 2-round self-refresh hip rounding warp"
    } else {
        "requires visible hips and torso mask"
    };
    (op, avail, reason)
}

// ============================================================================
// 6. Chest Enlarge (`chest_enlarge`, bidirectional `[-100, +100]`, dual radial)
// ============================================================================

pub(crate) fn build_chest_enlarge(
    ctx: &SceneContext<'_>,
    raw: f32,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    let s = (raw / 100.0).clamp(-1.0, 1.0);
    let mut avail = false;
    let mut circles = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, hip_mid, down, lat, torso_len, sh_w)) = ctx.torso_frame(pose, true) else {
            continue;
        };
        let chest_c = mix(sh_mid, hip_mid, 0.30);
        if !in_canvas(chest_c, ctx.sw, ctx.sh) {
            continue;
        }
        let is_torso = |q: P| ctx.is_person(pose, q) && !ctx.is_arm_or_hand(pose, q);
        let max_scan = sh_w * 0.90;
        let a_pt = ctx
            .march_edge(chest_c, mul(lat, -1.0), max_scan, ctx.step, is_torso)
            .unwrap_or_else(|| sub(chest_c, mul(lat, 0.44 * sh_w)));
        let b_pt = ctx
            .march_edge(chest_c, lat, max_scan, ctx.step, is_torso)
            .unwrap_or_else(|| add(chest_c, mul(lat, 0.44 * sh_w)));
        let span = len(sub(b_pt, a_pt));
        if span < 12.0 {
            continue;
        }
        avail = true;
        if s.abs() < 1e-4 {
            continue;
        }

        // Dual breast centers at 0.72A+0.28B and 0.28A+0.72B; zero displacement outside radius!
        let c_left = add(mix(a_pt, b_pt, 0.28), mul(down, 0.04 * torso_len));
        let c_right = add(mix(a_pt, b_pt, 0.72), mul(down, 0.04 * torso_len));
        let radius = bounded_radius(0.33 * span, 12.0, ctx.sw.min(ctx.sh) * 0.16);
        let gain = 0.36 * s;
        let protect = ProtectFlags {
            face: true,
            limbs: LimbProtection::ArmsAndHands,
            bg_mode: 0, // Strictly zero outside circle; stays inside torso.
        };
        for center in [c_left, c_right] {
            circles.push(RadialCircle {
                center,
                radius,
                inv_radius_sq: 1.0 / (radius * radius),
                gain,
                protect,
            });
        }
    }

    let op = AnalyticOp::radial_scale(circles);
    let reason = if avail {
        "dual-center spherical radial chest warp"
    } else {
        "requires visible chest and torso mask"
    };
    (op, avail, reason)
}

// ============================================================================
// 7. Chest Lift (`chest_lift`, `[0, 100]`, 30-stroke smooth upward bust sweep)
// ============================================================================

pub(crate) fn build_chest_lift(
    ctx: &SceneContext<'_>,
    raw: f32,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    let s = (raw / 100.0).clamp(0.0, 1.0);
    let mut avail = false;
    let mut strokes = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, hip_mid, down, lat, torso_len, sh_w)) = ctx.torso_frame(pose, true) else {
            continue;
        };
        let chest_bot = mix(sh_mid, hip_mid, 0.40);
        let chest_mid = mix(sh_mid, hip_mid, 0.29);
        if !in_canvas(chest_bot, ctx.sw, ctx.sh) {
            continue;
        }
        let is_torso = |q: P| ctx.is_person(pose, q) && !ctx.is_arm_or_hand(pose, q);
        let max_scan = sh_w * 0.90;
        let a_pt = ctx
            .march_edge(chest_mid, mul(lat, -1.0), max_scan, ctx.step, is_torso)
            .unwrap_or_else(|| sub(chest_mid, mul(lat, 0.42 * sh_w)));
        let b_pt = ctx
            .march_edge(chest_mid, lat, max_scan, ctx.step, is_torso)
            .unwrap_or_else(|| add(chest_mid, mul(lat, 0.42 * sh_w)));
        let span = len(sub(b_pt, a_pt));
        if span < 12.0 {
            continue;
        }
        avail = true;
        if s < 1e-4 {
            continue;
        }

        let up = mul(down, -1.0);
        let protect = ProtectFlags {
            face: true,
            limbs: LimbProtection::ArmsAndHands,
            bg_mode: 1,
        };
        // Two 15-stroke passes across the full bust line (including center chest!).
        let pass_specs = [
            (chest_bot, 0.34 * span, 0.0135 * torso_len * s),
            (chest_mid, 0.28 * span, 0.0095 * torso_len * s),
        ];
        for (line_c, radius, step_shift) in pass_specs {
            let start = sub(line_c, mul(lat, 0.36 * span));
            let end = add(line_c, mul(lat, 0.36 * span));
            let r_clamped = bounded_radius(radius, 12.0, ctx.sw.min(ctx.sh) * 0.16);
            for i in 0..15 {
                let u = i as f32 / 14.0;
                // Gentle bell emphasis across the two breast mounds & center without pinching edges.
                let bell = 0.65 + 0.35 * (std::f32::consts::PI * u).sin();
                let center = mix(start, end, u);
                if let Some(ctrl) =
                    CosineControl::new(center, up, r_clamped, step_shift * bell, protect)
                {
                    strokes.push(ctrl);
                }
            }
        }
    }

    let op = AnalyticOp::brush_lift(strokes);
    let reason = if avail {
        "30-stroke smooth upward bust-lift warp"
    } else {
        "requires visible chest and torso mask"
    };
    (op, avail, reason)
}

// ============================================================================
// 8. Slim Arm (`slim_arm`, bidirectional `[-100, +100]`, continuous elbow)
// ============================================================================

pub(crate) fn build_slim_arm(
    ctx: &SceneContext<'_>,
    raw: f32,
) -> (Option<AnalyticOp>, bool, &'static str) {
    let s = (raw / 100.0).clamp(-1.0, 1.0);
    let mut avail = false;
    let mut controls = Vec::new();

    for pose in &ctx.poses {
        let Some(mask) = pose.mask else {
            continue;
        };
        let l_up = pose.kps[KP_L_SH].zip(pose.kps[KP_L_ELB]);
        let r_up = pose.kps[KP_R_SH].zip(pose.kps[KP_R_ELB]);
        let l_fo = pose.kps[KP_L_ELB].zip(pose.kps[KP_L_WRI]);
        let r_fo = pose.kps[KP_R_ELB].zip(pose.kps[KP_R_WRI]);

        let l_up_cls = l_up.and_then(|(a, b)| resolve_limb_class(mask, a, b, [1, 3], r_up));
        let r_up_cls = r_up.and_then(|(a, b)| resolve_limb_class(mask, a, b, [1, 3], l_up));
        let l_fo_cls = l_fo.and_then(|(a, b)| resolve_limb_class(mask, a, b, [2, 4], r_fo));
        let r_fo_cls = r_fo.and_then(|(a, b)| resolve_limb_class(mask, a, b, [2, 4], l_fo));

        for (bone_opt, cls_opt, ts) in [
            (l_up, l_up_cls, &[0.22_f32, 0.50, 0.78, 0.96][..]),
            (r_up, r_up_cls, &[0.22_f32, 0.50, 0.78, 0.96][..]),
            (l_fo, l_fo_cls, &[0.16_f32, 0.44, 0.72][..]),
            (r_fo, r_fo_cls, &[0.16_f32, 0.44, 0.72][..]),
        ] {
            let (Some((a, b)), Some(cls)) = (bone_opt, cls_opt) else {
                continue;
            };
            let Some(down) = unit(sub(b, a)) else { continue };
            let bone_len = len(sub(b, a));
            let n = normal(down);
            let max_scan = bounded_radius(bone_len * 0.65, 14.0, ctx.sw.min(ctx.sh) * 0.14);
            let mut seg_controls = Vec::new();
            let mut hits = 0usize;
            for &t in ts {
                let c = mix(a, b, t);
                let e_pos = scan_limb_half_edge(mask, c, n, cls, max_scan, ctx.sw, ctx.sh);
                let e_neg = scan_limb_half_edge(mask, c, mul(n, -1.0), cls, max_scan, ctx.sw, ctx.sh);
                let slice_c = match (e_pos, e_neg) {
                    (Some(p1), Some(p2)) => mix(p1, p2, 0.5),
                    _ => c,
                };
                for edge_opt in [e_pos, e_neg] {
                    let Some(edge) = edge_opt else { continue };
                    let half_w = len(sub(edge, slice_c)).max(3.0);
                    hits += 1;
                    if s.abs() < 1e-4 {
                        continue;
                    }
                    let Some(in_dir) = unit(sub(slice_c, edge)) else { continue };
                    let radius = bounded_radius(half_w * 1.55, 10.0, ctx.sw.min(ctx.sh) * 0.10);
                    let shift = half_w * 0.17 * s;
                    let bg_mode = if s > 0.0 { 1 } else { 2 };
                    if let Some(ctrl) = CosineControl::new(
                        edge,
                        in_dir,
                        radius,
                        shift,
                        ProtectFlags {
                            face: true,
                            limbs: LimbProtection::Hands,
                            bg_mode,
                        },
                    ) {
                        seg_controls.push(ctrl);
                    }
                }
            }
            if hits >= 2 {
                avail = true;
            }
            normalize_cosine_overlaps(&mut seg_controls);
            controls.extend(seg_controls);
        }
    }

    let op = AnalyticOp::cosine_additive(controls);
    let reason = if avail {
        "smooth meshless cosine arm warp"
    } else {
        "no visible arm mask/keypoints"
    };
    (op, avail, reason)
}

// ============================================================================
// 9. Slim Waist (`slim_waist`, `[0, 100]`, independent left/right side gating)
// ============================================================================

pub(crate) fn build_slim_waist(
    ctx: &SceneContext<'_>,
    raw: f32,
    masks: &BodyProtectMasks,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    let s = (raw / 100.0).clamp(0.0, 1.0);
    let mut avail = false;
    let mut controls = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, hip_mid, _, lat, torso_len, sh_w)) = ctx.torso_frame(pose, true) else {
            continue;
        };
        let is_torso = |q: P| ctx.is_person(pose, q) && !ctx.is_arm_or_hand(pose, q);
        let max_scan = (sh_w * 1.1).max(torso_len * 0.70);
        let mut person_controls = Vec::new();
        let mut hits = 0usize;

        for (idx, &t) in [0.46_f32, 0.56, 0.66, 0.76].iter().enumerate() {
            let c = mix(sh_mid, hip_mid, t);
            if !in_canvas(c, ctx.sw, ctx.sh) {
                continue;
            }
            let bell = [0.62_f32, 1.00, 0.94, 0.54][idx];
            let el = ctx.march_edge(c, mul(lat, -1.0), max_scan, ctx.step, is_torso);
            let er = ctx.march_edge(c, lat, max_scan, ctx.step, is_torso);
            let center = match (el, er) {
                (Some(a), Some(b)) => mix(a, b, 0.5),
                _ => c,
            };
            // Independent left/right gating: if one arm crosses the waist (e.g. seated pose)
            // or terminates on an interior torso-arm seam / neighbor, only the occluded side skips
            // while the visible waist side still slims cleanly!
            for (edge_opt, in_dir) in [(el, lat), (er, mul(lat, -1.0))] {
                let Some(edge) = edge_opt else { continue };
                let out_dir = mul(in_dir, -1.0);
                if ctx.is_hand(pose, edge)
                    || !ctx.is_unoccluded_bg_edge(pose, edge, out_dir, ctx.step)
                {
                    continue;
                }
                let half_w = len(sub(edge, center)).max(6.0);
                if s < 1e-4 {
                    hits += 1;
                    continue;
                }
                // Apply limb protection per sample. A raised arm near one
                // edge must not suppress an entire side of the waist.
                let preferred = bounded_radius(half_w * 0.92, 16.0, ctx.sw.min(ctx.sh) * 0.16);
                let mut radius = preferred;
                if let Some(slot) = pose.slot {
                    radius = masks.limit_radius_to_owner(slot, edge, radius);
                }
                let shift = half_w * 0.175 * bell * s * (radius / preferred);
                if let Some(ctrl) = CosineControl::new(
                    edge,
                    in_dir,
                    radius,
                    shift,
                    ProtectFlags {
                        face: true,
                        limbs: LimbProtection::StationaryArms,
                        bg_mode: 1,
                    },
                ) {
                    hits += 1;
                    person_controls.push(ctrl);
                }
            }
        }
        if hits >= 2 {
            avail = true;
        }
        normalize_cosine_overlaps(&mut person_controls);
        controls.extend(person_controls);
    }

    let op = AnalyticOp::cosine_additive(controls);
    let reason = if avail {
        "smooth meshless bilateral waist-slim warp"
    } else {
        "requires visible waist and torso mask"
    };
    (op, avail, reason)
}

// ============================================================================
// 10. Body Fluency (`body_fluency`, `[0, 100]`, anatomical contour fairing)
// ============================================================================

pub(crate) fn build_body_fluency(
    ctx: &SceneContext<'_>,
    raw: f32,
    masks: &BodyProtectMasks,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    let s = (raw / 100.0).clamp(0.0, 1.0);
    let mut avail = false;
    let mut controls = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, hip_mid, down, lat, torso_len, sh_w)) = ctx.torso_frame(pose, true) else {
            continue;
        };
        let is_torso = |q: P| ctx.is_person(pose, q) && !ctx.is_arm_or_hand(pose, q);
        let max_scan = (sh_w * 1.15).max(torso_len * 0.75);
        let ts = [0.22_f32, 0.36, 0.50, 0.64, 0.78, 0.92];
        let left_out = mul(lat, -1.0);
        let right_out = lat;
        let mut left_pts: Vec<(usize, P, P)> = Vec::new();
        let mut right_pts: Vec<(usize, P, P)> = Vec::new();
        for (idx, &t) in ts.iter().enumerate() {
            let c = mix(sh_mid, hip_mid, t);
            if !in_canvas(c, ctx.sw, ctx.sh) {
                continue;
            }
            if let Some(el) = ctx.march_edge(c, left_out, max_scan, ctx.step, is_torso) {
                if ctx.is_unoccluded_bg_edge(pose, el, left_out, ctx.step)
                    && masks.arm_hand_at(el[0], el[1]) < 0.05
                {
                    left_pts.push((idx, c, el));
                }
            }
            if let Some(er) = ctx.march_edge(c, right_out, max_scan, ctx.step, is_torso) {
                if ctx.is_unoccluded_bg_edge(pose, er, right_out, ctx.step)
                    && masks.arm_hand_at(er[0], er[1]) < 0.05
                {
                    right_pts.push((idx, c, er));
                }
            }
        }
        let mut person_controls = Vec::new();
        for (pts, in_sign) in [(&left_pts, 1.0_f32), (&right_pts, -1.0_f32)] {
            if pts.len() < 3 {
                continue;
            }
            // Smooth each interior silhouette point toward a gentle anatomical fairing envelope
            // ONLY across strictly contiguous unoccluded slices (never bridging across an occluded
            // arm/hand gap), clamping outward/negative fairing strictly to >= 0 so concavities
            // never inflate into adjacent arms.
            let lat_in = mul(lat, in_sign);
            let out_dir = mul(lat_in, -1.0);
            for j in 1..pts.len() - 1 {
                if pts[j].0 != pts[j - 1].0 + 1 || pts[j + 1].0 != pts[j].0 + 1 {
                    continue;
                }
                let (slice_idx, c, p) = pts[j];
                if masks.arm_hand_at(p[0], p[1]) >= 0.05 {
                    continue;
                }
                avail = true;
                if s < 1e-4 {
                    continue;
                }
                let prev = pts[j - 1].2;
                let next = pts[j + 1].2;
                let smooth_guide = mix(prev, next, 0.5);
                let half_w = len(sub(p, c)).max(8.0);
                // Signed lateral deviation relative to neighbor chord (positive = inward).
                let dev = dot(sub(smooth_guide, p), lat_in);
                // Add a gentle posture-fairing inward tuck at mid-torso if silhouette bulges.
                let grace = if (2..=4).contains(&slice_idx) {
                    0.045 * half_w
                } else {
                    0.0
                };
                // Strictly inward-only fairing: never inflate concavities outward into arms.
                let shift = (dev * 0.85 + grace).clamp(0.0, 0.12 * half_w) * s;
                if shift <= 1e-4 {
                    continue;
                }
                let mut radius = bounded_radius(half_w * 0.72, 16.0, ctx.sw.min(ctx.sh) * 0.12);
                // Cap radius against nearby arm/hand seams or adjacent people along outward and
                // vertical probes so kernel support reaches zero before touching an arm.
                let probe_step = ctx.step.max(2.0);
                // These are perpendicular unit directions, not source-pixel
                // segments. The 1.5 px minimum in unit() rejects both diagonals.
                let diagonal = |slope: f32| {
                    mul(add(out_dir, mul(down, slope)), slope.hypot(1.0).recip())
                };
                let rays = [
                    (out_dir, true),
                    (diagonal(-0.45), true),
                    (diagonal(0.45), true),
                    (down, false),
                    (mul(down, -1.0), false),
                ];
                let mut min_hazard = radius;
                for (dir, check_other_person) in rays {
                    let mut d = probe_step;
                    while d < min_hazard {
                        let q = add(p, mul(dir, d));
                        if !in_canvas(q, ctx.sw, ctx.sh) {
                            break;
                        }
                        let hit_arm =
                            masks.arm_hand_at(q[0], q[1]) >= 0.10 || ctx.is_any_arm_or_hand(q);
                        let hit_other = check_other_person && ctx.is_any_person(q);
                        if hit_arm || hit_other {
                            min_hazard = min_hazard.min(d * 0.85);
                            break;
                        }
                        d += probe_step;
                    }
                }
                radius = radius.min(min_hazard);
                if let Some(slot) = pose.slot {
                    radius = masks.limit_radius_to_owner(slot, p, radius);
                }
                if radius < 10.0 {
                    continue;
                }
                if let Some(ctrl) = CosineControl::new(
                    p,
                    lat_in,
                    radius,
                    shift,
                    ProtectFlags {
                        face: true,
                        limbs: LimbProtection::ArmsAndHands,
                        bg_mode: 1,
                    },
                ) {
                    person_controls.push(ctrl);
                }
            }
        }
        normalize_cosine_overlaps(&mut person_controls);
        controls.extend(person_controls);
    }

    let op = AnalyticOp::cosine_additive(controls);
    let reason = if avail {
        "smooth anatomical contour fairing warp"
    } else {
        "requires visible torso silhouette"
    };
    (op, avail, reason)
}

// ============================================================================
// 11. Coherent Vertical Torso Lengthening (`upper_body_len` & `waist_len`)
// ============================================================================

pub(crate) fn build_vertical_torso(
    ctx: &SceneContext<'_>,
    raw: f32,
    is_waist: bool,
) -> (Option<AnalyticOp>, bool, &'static str) {
    if ctx.bank.is_none() {
        return (None, false, "requires valid scene WholePerson bank");
    }
    if ctx.poses.is_empty() {
        return (None, false, "requires at least one detected subject");
    }

    let s = (raw / 100.0).clamp(-1.0, 1.0);
    let (base_frac, stretch_top_t, stretch_bot_t) = if is_waist {
        (0.105_f32, 0.50_f32, 0.98_f32)
    } else {
        (0.135_f32, 0.34_f32, 1.00_f32)
    };

    let mut avail = false;
    let mut last_skip_reason = "requires reliable shoulders and hips";
    let mut stretches: Vec<VerticalTorsoStretch> = Vec::new();

    for pose in &ctx.poses {
        let Some((sh_mid, hip_mid, down, lat, torso_len, sh_w)) = ctx.torso_frame(pose, true) else {
            last_skip_reason = "requires reliable shoulders and hips";
            continue;
        };
        if !in_canvas(hip_mid, ctx.sw, ctx.sh) {
            last_skip_reason = "hips must be inside frame";
            continue;
        }

        // Close-up head-ratio gate (`head_h / H <= 0.36`).
        let mut head_top_y = pose.kps[KP_NOSE]
            .map(|n| n[1] - 0.32 * torso_len)
            .unwrap_or_else(|| sh_mid[1] - 0.65 * torso_len);
        if let Some(fi) = pose.face_index {
            if let Some(face) = ctx.analysis.context.faces.get(fi) {
                let fh = (face.bbox[3] - face.bbox[1]).abs();
                if fh / ctx.sh > 0.36 {
                    last_skip_reason = "subject head ratio exceeds close-up limit";
                    continue;
                }
                head_top_y = head_top_y.min(face.bbox[1] - 0.55 * fh);
            }
        }
        let head_top_y = head_top_y.clamp(0.0, sh_mid[1].max(0.0));

        avail = true;
        if s.abs() < 1e-4 {
            continue;
        }

        // Headroom guard when lifting upward so crown is never clipped off the top of the frame.
        let top_margin = head_top_y.max(0.0);
        let headroom_atten = if s > 0.0 {
            (top_margin / (0.08 * ctx.sh).max(1.0)).clamp(0.25, 1.0)
        } else {
            1.0
        };

        // Both `upper_body_len` and `waist_len` lift UPWARD for positive values (`+100` = longer!)
        // and shorten DOWNWARD for negative values (`-100` = shorter!).
        // `upper_body_len` stretches across `[0.34 .. 1.0]` with ~13.5% torso lift;
        // `waist_len` stretches more locally across the waist `[0.50 .. 0.98]` with ~10.5% lift.
        let mut lift_px = torso_len * base_frac * s * headroom_atten;
        if s > 0.0 && top_margin > 2.0 {
            lift_px = lift_px.min(top_margin * 0.72);
        }
        if lift_px.abs() < 0.5 {
            last_skip_reason = "insufficient top headroom for upward lift";
            continue;
        }

        // Measure person half-width across shoulders/arms so the entire upper body + head lifts rigidly.
        let head_span_px = (sh_mid[1] - head_top_y).max(0.55 * torso_len);
        let head_top_t = (head_span_px / torso_len).clamp(0.55, 1.45);
        let crown_fade_t = 0.42_f32;
        let person_w = (pose.bbox[2] - pose.bbox[0]).abs().max(sh_w * 1.4);
        let base_inner = (0.52 * person_w).clamp(0.75 * sh_w, 1.45 * sh_w);
        let base_pad = bounded_radius(0.45 * sh_w, 24.0, ctx.sw * 0.22);

        // Clip lateral envelope independently on `-lat` (left) and `+lat` (right) against all
        // neighboring poses in the scene so multi-person group portraits and `active_face`
        // selection never distort neighboring subjects.
        let mut limit_neg = base_inner + base_pad;
        let mut limit_pos = base_inner + base_pad;
        let my_top_t = -(head_top_t + crown_fade_t);
        let my_bot_t = stretch_bot_t;
        for (other_idx, other) in ctx.analysis.context.poses.iter().enumerate() {
            if other_idx == pose.pose_index || !other.score.is_finite() || other.score < KP_CONF {
                continue;
            }
            // Project other subject's bbox and reliable upper-body keypoints into our torso frame.
            let mut o_min_lat = f32::INFINITY;
            let mut o_max_lat = f32::NEG_INFINITY;
            let mut o_min_t = f32::INFINITY;
            let mut o_max_t = f32::NEG_INFINITY;
            let mut has_upper = false;
            for &ki in &[KP_NOSE, KP_L_SH, KP_R_SH, KP_L_ELB, KP_R_ELB, KP_L_HIP, KP_R_HIP] {
                let kp = other.keypoints[ki];
                if kp[0].is_finite() && kp[1].is_finite() && kp[2].is_finite() && kp[2] >= KP_CONF {
                    let rel = sub([kp[0], kp[1]], sh_mid);
                    let ol = dot(rel, lat);
                    let ot = dot(rel, down) / torso_len;
                    o_min_lat = o_min_lat.min(ol);
                    o_max_lat = o_max_lat.max(ol);
                    o_min_t = o_min_t.min(ot);
                    o_max_t = o_max_t.max(ot);
                    has_upper = true;
                }
            }
            if !has_upper && other.bbox.iter().all(|v| v.is_finite()) {
                for corner in [
                    [other.bbox[0], other.bbox[1]],
                    [other.bbox[2], other.bbox[1]],
                    [other.bbox[0], other.bbox[3]],
                    [other.bbox[2], other.bbox[3]],
                ] {
                    let rel = sub(corner, sh_mid);
                    let ol = dot(rel, lat);
                    let ot = dot(rel, down) / torso_len;
                    o_min_lat = o_min_lat.min(ol);
                    o_max_lat = o_max_lat.max(ol);
                    o_min_t = o_min_t.min(ot);
                    o_max_t = o_max_t.max(ot);
                }
            }
            if !o_min_lat.is_finite() || !o_max_lat.is_finite() {
                continue;
            }
            // Skip neighbors that do not vertically overlap our head+torso band.
            if o_max_t < my_top_t - 0.25 || o_min_t > my_bot_t + 0.25 {
                continue;
            }
            let o_center_lat = 0.5 * (o_min_lat + o_max_lat);
            if o_center_lat > 0.25 * sh_w {
                // Neighbor sits on our `+lat` side: keep total support strictly clear of neighbor's
                // near torso/shoulder edge (falling back to Voronoi midpoint if bboxes touch).
                let safe_edge = o_min_lat.min(o_center_lat * 0.72).max(o_center_lat * 0.45);
                limit_pos = limit_pos.min(safe_edge.max(0.35 * sh_w));
            } else if o_center_lat < -0.25 * sh_w {
                let safe_edge = (-o_max_lat).min((-o_center_lat) * 0.72).max((-o_center_lat) * 0.45);
                limit_neg = limit_neg.min(safe_edge.max(0.35 * sh_w));
            }
        }

        let split_side = |limit: f32| -> (f32, f32) {
            if limit >= base_inner + base_pad {
                (base_inner, base_pad)
            } else {
                let pad = base_pad.min(limit * 0.38).max(8.0).min(limit * 0.5);
                let inner = (limit - pad).max(0.0).min(base_inner);
                (inner, pad)
            }
        };
        let (lateral_inner_neg, lateral_pad_neg) = split_side(limit_neg);
        let (lateral_inner_pos, lateral_pad_pos) = split_side(limit_pos);

        // Conservative axis-aligned bounding box.
        let top_ext = add(sh_mid, mul(down, -(head_top_t + crown_fade_t) * torso_len));
        let bot_ext = add(sh_mid, mul(down, stretch_bot_t * torso_len));
        let span_neg = lateral_inner_neg + lateral_pad_neg;
        let span_pos = lateral_inner_pos + lateral_pad_pos;
        let corners = [
            add(top_ext, mul(lat, -span_neg)),
            add(top_ext, mul(lat, span_pos)),
            add(bot_ext, mul(lat, -span_neg)),
            add(bot_ext, mul(lat, span_pos)),
        ];
        let mut bounds = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for c in corners {
            bounds[0] = bounds[0].min(c[0]);
            bounds[1] = bounds[1].min(c[1]);
            bounds[2] = bounds[2].max(c[0]);
            bounds[3] = bounds[3].max(c[1]);
        }

        stretches.push(VerticalTorsoStretch {
            shoulder_mid: sh_mid,
            down,
            lat,
            torso_len,
            lift_px,
            stretch_top_t,
            stretch_bot_t,
            head_top_t,
            crown_fade_t,
            lateral_inner_neg,
            lateral_inner_pos,
            lateral_pad_neg,
            lateral_pad_pos,
            owner_slot: pose.slot,
            bounds,
            substeps: 1,
        });
    }

    if stretches.is_empty() {
        let reason = if avail && s.abs() < 1e-4 {
            "available for coherent upward torso lengthening"
        } else {
            last_skip_reason
        };
        return (None, avail, reason);
    }

    (
        Some(AnalyticOp::VerticalTorso(stretches)),
        true,
        if is_waist {
            "coherent upward waist-lengthening stretch"
        } else {
            "coherent upward upper-body lengthening stretch"
        },
    )
}
