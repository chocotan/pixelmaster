//! Scene semantic bank & per-pose local mask sampling, ownership resolution, and torso sections.

use super::geom::{
    add, contains, distance_segment, dot, fixed, in_canvas, kp_in_canvas, len, mix, mul, sub, unit,
    valid_pose, variable, ARM_BONES, BONES, KP_LEFT_HIP, KP_LEFT_SHOULDER, KP_RIGHT_HIP,
    KP_RIGHT_SHOULDER, MAX_OWNERS, P,
};
use super::ControlOwner;
use crate::warp::body_shaping_mesh::MeshPoint;
use crate::{
    analyzer::PhotoAnalysis, body_shaping_local_v1::LocalBodyShapingMask, pose::PoseInstance,
};
use pm_render_contract::semantics::Bank;

const MAX_PROXY_SIDE: u32 = 2048;

pub(super) const SEMANTIC_WHOLE_PERSON: usize = 0;
const SEMANTIC_HAIR: usize = 5;
const SEMANTIC_ALL_FACE: usize = 12;
pub(super) const SEMANTIC_THRESHOLD: u8 = 128;

pub(super) const LOCAL_CLASS_LIMB_MIN: u8 = 1;
pub(super) const LOCAL_CLASS_ARM_MAX: u8 = 4;
const LOCAL_CLASS_HAND_A: u8 = 5;
const LOCAL_CLASS_HAND_B: u8 = 6;
pub(super) const LOCAL_CLASS_UPPER_LIMB_MAX: u8 = 6;
const LOCAL_CLASS_LIMB_MAX: u8 = 10;

pub(super) struct Materials<'a> {
    pub(super) a: &'a PhotoAnalysis,
    pub(super) dims: P,
    pub(super) bank: Option<Bank<'a>>,
    pose_slots: Vec<Option<usize>>,
    face_slots: Vec<Option<usize>>,
    pub(super) pose_valid: Vec<bool>,
    pub(super) poses_valid: bool,
    pub(super) masks: Vec<Option<&'a LocalBodyShapingMask>>,
    pub(super) step: f32,
}

impl<'a> Materials<'a> {
    pub(super) fn new(a: &'a PhotoAnalysis) -> Self {
        let dims = [a.source_width as f32, a.source_height as f32];
        let (pw, ph) = (a.proxy_width, a.proxy_height);
        let bank = a.bank().filter(|_| {
            pw > 1 && ph > 1 && pw <= MAX_PROXY_SIDE && ph <= MAX_PROXY_SIDE
        });
        let poses = &a.context.poses;
        let pose_slots = (0..poses.len()).map(|i| a.owner_for_pose(i)).collect();
        let faces = a.slot_faces();
        let face_slots = (0..a.context.faces.len())
            .map(|i| faces.iter().position(|&fi| fi >= 0 && fi as usize == i))
            .collect();
        let masks = poses.iter().enumerate().map(|(i, p)| {
            let mut matches = a.body_shaping_materials.iter().filter(|m| m.pose_index == i);
            let m = matches.next()?;
            if matches.next().is_some() || m.source_bbox != p.bbox {
                return None;
            }
            let mask = m.local_mask.as_ref()?;
            let finite_extent = (0..2).all(|d| {
                let span = mask.source_from_mask[d] * [mask.width, mask.height][d] as f32;
                (mask.roi_origin[d] + span).is_finite()
            });
            let valid = mask.validate().is_ok()
                && mask.source_width == a.source_width
                && mask.source_height == a.source_height
                && mask.roi_origin[0] >= 0.0 && mask.roi_origin[0] < dims[0]
                && mask.roi_origin[1] >= 0.0 && mask.roi_origin[1] < dims[1]
                && finite_extent;
            valid.then_some(mask)
        }).collect();
        let step = if bank.is_some() {
            ((dims[0] - 1.0) / (pw - 1) as f32).max((dims[1] - 1.0) / (ph - 1) as f32).max(0.5)
        } else {
            1.0
        };
        let face_count = a.context.faces.len();
        let pose_valid: Vec<bool> = poses
            .iter()
            .map(|p| valid_pose(p, dims, face_count))
            .collect();
        let poses_valid = poses.len() <= MAX_OWNERS && pose_valid.iter().all(|&v| v);
        Self { a, dims, bank, pose_slots, face_slots, pose_valid, poses_valid, masks, step }
    }

    fn pixel(&self, p: P) -> Option<usize> {
        if !in_canvas(p, self.dims) || p[0] == self.dims[0] || p[1] == self.dims[1] {
            return None;
        }
        let (pw, ph) = (self.a.proxy_width, self.a.proxy_height);
        let x = (((p[0] - 0.5) * (pw - 1) as f32 / (self.dims[0] - 1.0) + 0.5).floor() as i64)
            .clamp(0, i64::from(pw) - 1) as usize;
        let y = (((p[1] - 0.5) * (ph - 1) as f32 / (self.dims[1] - 1.0) + 0.5).floor() as i64)
            .clamp(0, i64::from(ph) - 1) as usize;
        Some(y * pw as usize + x)
    }

    fn semantic(&self, p: P, semantic: usize) -> Option<u8> {
        let bank = self.bank?;
        let pixel = self.pixel(p)?;
        (0..bank.slots()).map(|s| bank.slot(pixel, s)[semantic]).max()
    }

    pub(super) fn class(&self, i: usize, p: P) -> Option<u8> {
        self.masks.get(i).copied().flatten()?.sample_source_class(p[0], p[1]).ok().flatten()
    }

    pub(super) fn hand(&self, p: P) -> bool {
        (0..self.masks.len())
            .any(|i| matches!(self.class(i, p), Some(LOCAL_CLASS_HAND_A | LOCAL_CLASS_HAND_B)))
    }

    pub(super) fn owner(&self, p: P) -> Option<usize> {
        if self.a.context.poses.len() > MAX_OWNERS {
            return None;
        }
        let mut distances = Vec::new();
        for (i, pose) in self.a.context.poses.iter().enumerate() {
            if !self.pose_valid.get(i).copied().unwrap_or(false) || !contains(pose.bbox, p) {
                continue;
            }
            let distance = BONES
                .iter()
                .filter_map(|&(a, b)| {
                    Some(distance_segment(
                        p,
                        kp_in_canvas(pose, a, self.dims)?,
                        kp_in_canvas(pose, b, self.dims)?,
                    ))
                })
                .fold(f32::INFINITY, f32::min);
            if !distance.is_finite() {
                // A real overlapping bbox with no reliable skeleton is not empty space.
                return None;
            }
            distances.push((distance, i));
        }
        distances.sort_by(|a, b| a.0.total_cmp(&b.0));
        let &(best, index) = distances.first()?;
        let ambiguous = distances
            .get(1)
            .is_some_and(|&(other, _)| other - best <= (self.step * 2.0).max(best * 0.2));
        (!ambiguous).then_some(index)
    }

    fn belongs(&self, owner: ControlOwner, p: P) -> bool {
        if let Some(i) = owner.pose_index {
            return self.owner(p) == Some(i);
        }
        // Face-only head selection still excludes every other face and every pose.
        let Some(fi) = owner.face_index else { return false };
        let faces = &self.a.context.faces;
        let f = &faces[fi];
        let (w, h) = (f.bbox[2] - f.bbox[0], f.bbox[3] - f.bbox[1]);
        let b = [f.bbox[0] - w * 0.5, f.bbox[1] - h, f.bbox[2] + w * 0.5, f.bbox[3]];
        contains(b, p)
            && self.owner(p).is_none()
            && !self.a.context.poses.iter().any(|p0| contains(p0.bbox, p))
            && !faces.iter().enumerate().any(|(j, f)| j != fi && contains(f.bbox, p))
    }

    pub(super) fn scene_sample(&self, owner: ControlOwner, p: P, semantic: usize) -> Sample {
        let slot = match owner.pose_index {
            Some(i) => self.pose_slots[i],
            None => owner.face_index.and_then(|fi| self.face_slots[fi]),
        };
        let (Some(bank), Some(slot), Some(pixel)) = (self.bank, slot, self.pixel(p)) else {
            return Sample::Unknown;
        };
        let values = bank.slot(pixel, slot);
        if values[SEMANTIC_WHOLE_PERSON] < SEMANTIC_THRESHOLD { return Sample::Outside; }
        if !self.belongs(owner, p) { return Sample::Unknown; }
        if values[semantic] >= SEMANTIC_THRESHOLD { Sample::Inside } else { Sample::Outside }
    }

    pub(super) fn protected_face_core(&self, p: P) -> bool {
        self.a.context.faces.iter().any(|f| contains(f.bbox, p))
            || self
                .semantic(p, SEMANTIC_ALL_FACE)
                .is_some_and(|v| v >= SEMANTIC_THRESHOLD)
    }

    pub(super) fn protected_head(&self, p: P) -> bool {
        let faces = &self.a.context.faces;
        if self.protected_face_core(p) {
            return true;
        }
        if !self.semantic(p, SEMANTIC_HAIR).is_some_and(|v| v >= SEMANTIC_THRESHOLD) { return false; }
        // Protect cranial/facial hair around or above the head, but allow long hair
        // cascading below the chin onto the neck/shoulders/torso so neck & torso
        // shaping controls remain usable on long-haired portraits.
        if faces.is_empty() { return true; }
        faces.iter().any(|f| {
            let (fw, fh) = ((f.bbox[2] - f.bbox[0]).max(1.0), (f.bbox[3] - f.bbox[1]).max(1.0));
            let chin_y = f.bbox[3] + 0.5 + fh * 0.04;
            p[1] <= chin_y
                && p[0] >= f.bbox[0] + 0.5 - fw * 0.75
                && p[0] <= f.bbox[2] + 0.5 + fw * 0.75
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Sample { Inside, Outside, Unknown }

#[derive(Clone, Copy)]
pub(super) struct Section {
    pub(super) c: P,
    pub(super) ends: [P; 2],
    pub(super) width: f32,
}

/// Nearest closed interval to the anatomical axis; Unknown never closes a mask.
pub(super) fn section(
    c: P, n: P, extent: f32, step: f32, sample: impl Fn(P) -> Sample,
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
            start = if previous == Sample::Outside { boundary(t - dt, t, false) } else { None };
        }
        if previous == Sample::Inside && current != Sample::Inside {
            if let (Some(a), Sample::Outside, Some(b)) = (start, current, boundary(t - dt, t, true))
            {
                let distance = if a > 0.0 { a } else if b < 0.0 { -b } else { 0.0 };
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
    Ok(Section { c, ends: [at(a), at(b)], width: b - a })
}

pub(super) fn extent(m: &Materials<'_>, owner: ControlOwner) -> f32 {
    owner.pose_index.map(|i| {
        let b = m.a.context.poses[i].bbox;
        (b[2] - b[0]).hypot(b[3] - b[1])
    }).unwrap_or_else(|| len(m.dims))
}

pub(super) fn pose_for<'a>(
    m: &'a Materials<'_>, owner: ControlOwner,
) -> Result<&'a PoseInstance, &'static str> {
    let i = owner.pose_index.ok_or("requires an associated reliable pose")?;
    if !m.pose_valid.get(i).copied().unwrap_or(false) {
        return Err("invalid pose bbox, scores, points or face association");
    }
    m.a.context.poses.get(i)
        .ok_or("requires an associated reliable pose")
}

pub(super) fn torso_axis(m: &Materials<'_>, owner: ControlOwner) -> Result<(P, P, P), &'static str> {
    let p = pose_for(m, owner)?;
    let l_sh = kp_in_canvas(p, KP_LEFT_SHOULDER, m.dims).ok_or("missing reliable shoulders")?;
    let r_sh = kp_in_canvas(p, KP_RIGHT_SHOULDER, m.dims).ok_or("missing reliable shoulders")?;
    let s = mix(l_sh, r_sh, 0.5);
    let sh_vec = sub(r_sh, l_sh);
    let sh_w = len(sh_vec);
    let down_perp = if sh_w > 1e-3 {
        let mut d = [-sh_vec[1] / sh_w, sh_vec[0] / sh_w];
        if d[1] < 0.0 {
            d = [-d[0], -d[1]];
        }
        d
    } else {
        [0.0, 1.0]
    };
    let h = match (kp_in_canvas(p, KP_LEFT_HIP, m.dims), kp_in_canvas(p, KP_RIGHT_HIP, m.dims)) {
        (Some(lh), Some(rh)) => mix(lh, rh, 0.5),
        (Some(vis), None) | (None, Some(vis)) => {
            let tlen = dot(sub(vis, s), down_perp).max(sh_w * 0.90);
            add(s, mul(down_perp, tlen))
        }
        (None, None) => {
            // Half-body / waist-up fallback: project a canonical anatomical virtual hip axis
            // when visible foreground extends at least 0.55 * shoulder_width below the shoulders.
            if m.bank.is_none() || sh_w <= m.step * 4.0 || p.bbox[3] - s[1] < 0.55 * sh_w {
                return Err("missing reliable hips");
            }
            let probe = add(s, mul(down_perp, 0.55 * sh_w));
            if m.scene_sample(owner, probe, SEMANTIC_WHOLE_PERSON) != Sample::Inside {
                return Err("missing reliable hips");
            }
            add(s, mul(down_perp, 1.68 * sh_w))
        }
    };
    let down = unit(sub(h, s)).ok_or("degenerate shoulder-to-hip axis")?;
    Ok((s, h, down))
}

pub(super) fn torso_section(
    m: &Materials<'_>, owner: ControlOwner, c: P, n: P, shoulder: bool, allow_thigh_junction: bool,
) -> Result<Section, &'static str> {
    if m.bank.is_none() {
        return Err("requires valid scene WholePerson bank");
    }
    let pose = pose_for(m, owner)?;
    let sh_w = match (
        kp_in_canvas(pose, KP_LEFT_SHOULDER, m.dims),
        kp_in_canvas(pose, KP_RIGHT_SHOULDER, m.dims),
    ) {
        (Some(a), Some(b)) => len(sub(b, a)),
        _ => extent(m, owner) * 0.25,
    };
    let center_hand_tol = 0.35 * sh_w;
    let local_mask_pose = owner.pose_index.filter(|&i| m.masks[i].is_some());
    let sec = section(c, n, extent(m, owner), m.step, |p| {
        match m.scene_sample(owner, p, SEMANTIC_WHOLE_PERSON) {
            Sample::Inside => {
                // Separate hanging/adjacent upper arms & forearms (1..=4) from the torso silhouette.
                // Hands clasped near the interior spine centerline (5..=6 within `0.35 * sh_w`)
                // are tolerated during scanline bridging so the torso interval is not split in two,
                // while outer-edge hand intersections are still rejected below (`m.hand(end)`).
                if let Some(i) = local_mask_pose {
                    match m.class(i, p) {
                        Some(LOCAL_CLASS_LIMB_MIN..=LOCAL_CLASS_ARM_MAX) => {
                            return Sample::Outside;
                        }
                        Some(LOCAL_CLASS_HAND_A | LOCAL_CLASS_HAND_B)
                            if len(sub(p, c)) > center_hand_tol =>
                        {
                            return Sample::Outside;
                        }
                        _ => {}
                    }
                }
                Sample::Inside
            }
            other => other,
        }
    })?;
    let inset = owner.pose_index.and_then(|i| m.masks[i])
        .map(|mask| mask.source_from_mask[0].max(mask.source_from_mask[1]))
        .unwrap_or(m.step)
        .max(m.step);
    let max_limb_cls = if allow_thigh_junction { LOCAL_CLASS_UPPER_LIMB_MAX } else { LOCAL_CLASS_LIMB_MAX };
    for end in sec.ends {
        if m.hand(end) || m.protected_head(end) {
            return Err("torso contour intersects a protected hand/head");
        }
        // A bisected boundary may round to the outside cell; inspect its interior.
        let inside = add(end, mul(unit(sub(c, end)).unwrap_or(n), inset * 0.75));
        let inside_class = owner.pose_index.and_then(|i| m.class(i, inside));
        if inside_class.is_some_and(|cls| (LOCAL_CLASS_LIMB_MIN..=max_limb_cls).contains(&cls)) {
            return Err("torso contour includes a limb protrusion");
        }
        for (ai, bi) in ARM_BONES {
            if let (Some(a0), Some(b)) = (
                kp_in_canvas(pose, ai, m.dims),
                kp_in_canvas(pose, bi, m.dims),
            ) {
                let (a, clearance) = if local_mask_pose.is_some() {
                    // Local arm mask already separated the arm from the torso seam; trim past the
                    // shoulder joint (kp 5/6) and only reject direct bone-centerline collapse.
                    let start = if ai == KP_LEFT_SHOULDER || ai == KP_RIGHT_SHOULDER {
                        mix(a0, b, 0.28)
                    } else { a0 };
                    (start, m.step * 0.75)
                } else if shoulder {
                    (a0, m.step * 2.0)
                } else {
                    (a0, (m.step * 2.0).max(len(sub(a0, b)) * 0.12))
                };
                if distance_segment(end, a, b) < clearance {
                    return Err("torso silhouette is too close to an arm");
                }
            }
        }
    }
    Ok(sec)
}

pub(super) fn torso_rail_section(
    m: &Materials<'_>, owner: ControlOwner, s: P, h: P, t: f32, n: P,
) -> Result<Section, &'static str> {
    let mut last_err = "torso rail unavailable";
    for dt in [0.0_f32, 0.03, -0.03, 0.06, -0.06] {
        let probe_t = (t + dt).clamp(0.0, 1.0);
        match torso_section(m, owner, mix(s, h, probe_t), n, true, probe_t >= 0.75) {
            Ok(sec) => return Ok(sec),
            Err(e) => last_err = e,
        }
    }
    // `torso_rail_section` emits strictly Fixed (0px displacement) anchor points.
    // On bottom-cropped half-body portraits or lap-occluded seated subjects, fall back to a
    // pure `WholePerson` Fixed rail scan clamped cleanly inside the visible canvas.
    if t >= 0.80 && m.bank.is_some() {
        let pad = (m.step * 3.0).max(2.0);
        let max_x = (m.dims[0] - pad).max(pad);
        let max_y = (m.dims[1] - pad).max(pad);
        let ext = extent(m, owner);
        for probe_t in [t, t - 0.10, t - 0.16, t - 0.22] {
            let pt = probe_t.clamp(0.55, 1.0);
            let raw_c = mix(s, h, pt);
            let c = [raw_c[0].clamp(pad, max_x), raw_c[1].clamp(pad, max_y)];
            if let Ok(sec) = section(c, n, ext, m.step, |q| {
                m.scene_sample(owner, q, SEMANTIC_WHOLE_PERSON)
            }) {
                return Ok(sec);
            }
        }
    }
    Err(last_err)
}

pub(super) fn rails(points: &mut Vec<MeshPoint>, s: Section) {
    points.extend([fixed(s.ends[0]), fixed(s.c), fixed(s.ends[1])]);
}

pub(super) fn width_points(points: &mut Vec<MeshPoint>, s: Section, expand: bool, fraction: f32) {
    let sign = if expand { -1.0 } else { 1.0 };
    for p in s.ends {
        let direction = unit(sub(s.c, p)).unwrap_or([0.0, 0.0]);
        points.push(variable(p, mul(direction, s.width * fraction * sign)));
    }
    points.push(fixed(s.c));
}
