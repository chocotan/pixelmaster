//! Meshless analytic local body warp primitives (raised-cosine directional push/pull,
//! self-refresh cosine, dual-center radial spherical scale, sequential brush lift, and
//! coherent vertical torso stretch).

use std::f32::consts::PI;

use super::masks::BodyProtectMasks;

/// Protection flags for a single analytic warp kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ProtectFlags {
    pub(crate) face: bool,
    pub(crate) hand: bool,
    pub(crate) arm_hand: bool,
    /// `0` = no bg mask, `1` = tight foreground keep (slimming), `2` = wider foreground keep (expansion).
    pub(crate) bg_mode: u8,
}

/// One raised-cosine directional push/pull control point.
///
/// Positive `shift` moves pixels visually along `+dir_unit` (so backward lookup subtracts
/// `dir_unit * shift * falloff`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct CosineControl {
    pub(crate) center: [f32; 2],
    pub(crate) dir_unit: [f32; 2],
    pub(crate) radius: f32,
    pub(crate) inv_radius_sq: f32,
    /// Peak backward pixel displacement along `-dir_unit` (signed).
    pub(crate) shift: f32,
    pub(crate) protect: ProtectFlags,
}

impl CosineControl {
    pub(crate) fn new(
        center: [f32; 2],
        dir_unit: [f32; 2],
        radius: f32,
        shift: f32,
        protect: ProtectFlags,
    ) -> Option<Self> {
        let dlen = dir_unit[0].hypot(dir_unit[1]);
        if !radius.is_finite()
            || radius < 2.0
            || !shift.is_finite()
            || shift.abs() < 1e-4
            || !dlen.is_finite()
            || dlen < 1e-5
        {
            return None;
        }
        // Cap peak shift to <= 0.42 * radius so individual kernel Jacobian stays strictly > 0.34.
        let safe_shift = shift.clamp(-0.42 * radius, 0.42 * radius);
        Some(Self {
            center,
            dir_unit: [dir_unit[0] / dlen, dir_unit[1] / dlen],
            radius,
            inv_radius_sq: 1.0 / (radius * radius),
            shift: safe_shift,
            protect,
        })
    }
}

/// Normalize overlapping control shifts within one additive cosine group so adjacent overlapping
/// controls never stack above their target contour displacement.
pub(crate) fn normalize_cosine_overlaps(controls: &mut [CosineControl]) {
    if controls.len() <= 1 {
        return;
    }
    let mut factors = vec![1.0_f32; controls.len()];
    for i in 0..controls.len() {
        let pi = controls[i].center;
        let ui = controls[i].dir_unit;
        let mut proj_sum = 0.0_f32;
        for j in 0..controls.len() {
            let cj = &controls[j];
            let dx = pi[0] - cj.center[0];
            let dy = pi[1] - cj.center[1];
            let r_sq = (dx * dx + dy * dy) * cj.inv_radius_sq;
            if r_sq >= 1.0 {
                continue;
            }
            let f = 0.5 * (1.0 + (PI * r_sq.sqrt()).cos());
            // Count only same-direction overlap (opposing left/right sides don't stack).
            let align = (ui[0] * cj.dir_unit[0] + ui[1] * cj.dir_unit[1]).max(0.0);
            proj_sum += f * align;
        }
        if proj_sum > 1.0 {
            factors[i] = 1.0 / proj_sum;
        }
    }
    for (c, f) in controls.iter_mut().zip(factors) {
        c.shift *= f;
    }
}

/// Dual-center spherical radial scale kernel (for `chest_enlarge`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct RadialCircle {
    pub(crate) center: [f32; 2],
    pub(crate) radius: f32,
    pub(crate) inv_radius_sq: f32,
    /// Positive = spherical enlargement (sample closer to center); negative = reduction.
    pub(crate) gain: f32,
    pub(crate) protect: ProtectFlags,
}

/// Coherent vertical torso + head lengthening kernel (`upper_body_len` & `waist_len`).
///
/// Anchors hips (`t >= 1.0`) at `0 px`, stretches smoothly across the waist/lower-torso
/// `[stretch_top .. 1.0]`, and rigidly translates chest + shoulders + full head upward
/// (zero chest squashing, zero head distortion) with top headroom & foreground protection.
#[derive(Clone, Debug)]
pub(crate) struct VerticalTorsoStretch {
    pub(crate) shoulder_mid: [f32; 2],
    /// Unit vector pointing from shoulders toward hips.
    pub(crate) down: [f32; 2],
    /// Unit lateral vector perpendicular to `down`.
    pub(crate) lat: [f32; 2],
    pub(crate) torso_len: f32,
    /// Signed upward lift amplitude in pixels (`> 0` = lengthen upward, `< 0` = shorten downward).
    pub(crate) lift_px: f32,
    /// Start of the vertical stretch ramp (`0.34` for upper_body_len, `0.50` for waist_len).
    pub(crate) stretch_top_t: f32,
    /// End of the vertical stretch ramp (`1.0` = hip rail, fixed below).
    pub(crate) stretch_bot_t: f32,
    /// Extent above shoulders (in units of `torso_len`) over which chest+shoulders+head move rigidly.
    pub(crate) head_top_t: f32,
    /// Smooth taper distance above the hair crown (in units of `torso_len`).
    pub(crate) crown_fade_t: f32,
    /// Full-weight lateral half-width along `-lat` (left) and `+lat` (right).
    pub(crate) lateral_inner_neg: f32,
    pub(crate) lateral_inner_pos: f32,
    /// Lateral smooth cosine taper margin along `-lat` (left) and `+lat` (right).
    pub(crate) lateral_pad_neg: f32,
    pub(crate) lateral_pad_pos: f32,
    /// Optional owner slot index in `WholePerson` bank for multi-person neighbor isolation.
    pub(crate) owner_slot: Option<usize>,
    pub(crate) bounds: [f32; 4],
    pub(crate) substeps: u8,
}

/// One ordered analytic body warp pass.
#[derive(Clone, Debug)]
pub(crate) enum AnalyticOp {
    /// Additive raised-cosine directional pass (legs, arms, waist, shoulders, swan neck, fluency).
    CosineAdditive {
        bounds: [f32; 4],
        controls: Vec<CosineControl>,
        substeps: u8,
        uniform_protect: Option<ProtectFlags>,
    },
    /// Two-round self-refresh cosine pass (hips rounding + complementary waist tuck).
    CosineSelfRefresh {
        bounds: [f32; 4],
        rounds: Vec<Vec<CosineControl>>,
        round_substeps: Vec<u8>,
        round_uniform_protect: Vec<Option<ProtectFlags>>,
    },
    /// Spherical radial scale circles (frontal chest enlarge/reduce).
    RadialScale {
        bounds: [f32; 4],
        circles: Vec<RadialCircle>,
        substeps: u8,
    },
    /// Sequential smooth upward brush strokes (chest lift across full bust line).
    BrushLift {
        bounds: [f32; 4],
        strokes: Vec<CosineControl>,
        stroke_substeps: Vec<u8>,
    },
    /// Coherent upward torso + head stretch (upper_body_len & waist_len), one entry per subject.
    VerticalTorso(Vec<VerticalTorsoStretch>),
}

/// Target per-substep Lipschitz ceiling (`L_step <= 0.42`) so every substep stays strictly
/// diffeomorphic (`det(J_step) >= 0.34`) even across steep protection/border gradients.
const MAX_STEP_LIPSCHITZ: f32 = 0.42;
const MAX_COSINE_SUBSTEPS: u8 = 20;
const MAX_TORSO_SUBSTEPS: u8 = 28;
const MAX_RADIAL_SUBSTEPS: u8 = 8;
const MAX_STROKE_SUBSTEPS: u8 = 6;

impl AnalyticOp {
    pub(crate) fn cosine_additive(controls: Vec<CosineControl>) -> Option<Self> {
        if controls.is_empty() {
            return None;
        }
        let bounds = bounds_of_cosines(&controls);
        let uniform_protect = uniform_protect_of(&controls);
        Some(Self::CosineAdditive {
            bounds,
            controls,
            substeps: 1,
            uniform_protect,
        })
    }

    pub(crate) fn cosine_self_refresh(rounds: Vec<Vec<CosineControl>>) -> Option<Self> {
        if rounds.is_empty() || rounds.iter().all(|r| r.is_empty()) {
            return None;
        }
        let all: Vec<CosineControl> = rounds.iter().flatten().copied().collect();
        let bounds = bounds_of_cosines(&all);
        let round_substeps = vec![1u8; rounds.len()];
        let round_uniform_protect = rounds.iter().map(|r| uniform_protect_of(r)).collect();
        Some(Self::CosineSelfRefresh {
            bounds,
            rounds,
            round_substeps,
            round_uniform_protect,
        })
    }

    pub(crate) fn radial_scale(circles: Vec<RadialCircle>) -> Option<Self> {
        if circles.is_empty() {
            return None;
        }
        let bounds = bounds_of_circles(&circles);
        Some(Self::RadialScale {
            bounds,
            circles,
            substeps: 1,
        })
    }

    pub(crate) fn brush_lift(strokes: Vec<CosineControl>) -> Option<Self> {
        if strokes.is_empty() {
            return None;
        }
        let bounds = bounds_of_cosines(&strokes);
        let stroke_substeps = vec![1u8; strokes.len()];
        Some(Self::BrushLift {
            bounds,
            strokes,
            stroke_substeps,
        })
    }

    /// Precompute tight adaptive diffeomorphic substep counts from the active op's shift
    /// magnitudes, kernel radii, border overlap, and actual mask gradients inside `bounds`.
    pub(crate) fn prepare_substeps(&mut self, sw: f32, sh: f32, masks: &BodyProtectMasks) {
        match self {
            Self::CosineAdditive {
                bounds,
                controls,
                substeps,
                ..
            } => {
                let lip = estimate_cosine_lipschitz(controls, *bounds, sw, sh, 0.035, masks);
                *substeps = substeps_from_lipschitz(lip, MAX_COSINE_SUBSTEPS);
            }
            Self::CosineSelfRefresh {
                rounds,
                round_substeps,
                ..
            } => {
                round_substeps.clear();
                for round in rounds {
                    let rb = bounds_of_cosines(round);
                    let lip = estimate_cosine_lipschitz(round, rb, sw, sh, 0.035, masks);
                    round_substeps.push(substeps_from_lipschitz(lip, MAX_COSINE_SUBSTEPS));
                }
            }
            Self::RadialScale {
                bounds,
                circles,
                substeps,
            } => {
                let mut max_lip = 0.0_f32;
                for c in circles {
                    let peak_disp = (c.gain.abs() * c.radius * 0.385).max(0.0);
                    let grad_mask = masks.max_combined_weight_grad_in(
                        *bounds,
                        0.035,
                        c.protect.face,
                        c.protect.hand,
                        c.protect.arm_hand,
                        c.protect.bg_mode,
                    );
                    let self_grad = (2.0 * c.gain.abs()).max(0.0);
                    max_lip = max_lip.max(self_grad + peak_disp * grad_mask);
                }
                *substeps = substeps_from_lipschitz(max_lip, MAX_RADIAL_SUBSTEPS);
            }
            Self::BrushLift {
                strokes,
                stroke_substeps,
                ..
            } => {
                stroke_substeps.clear();
                for s in strokes {
                    let sb = [
                        s.center[0] - s.radius,
                        s.center[1] - s.radius,
                        s.center[0] + s.radius,
                        s.center[1] + s.radius,
                    ];
                    let grad_mask = masks.max_combined_weight_grad_in(
                        sb,
                        0.05,
                        s.protect.face,
                        s.protect.hand,
                        s.protect.arm_hand,
                        s.protect.bg_mode,
                    );
                    let lip = s.shift.abs() * (0.5 * PI / s.radius + grad_mask);
                    stroke_substeps.push(substeps_from_lipschitz(lip, MAX_STROKE_SUBSTEPS));
                }
            }
            Self::VerticalTorso(stretches) => {
                let band = (0.03 * sw.min(sh)).max(3.0);
                for v in stretches {
                    let grad_border = if touches_border(v.bounds, sw, sh, band) {
                        1.5 / band
                    } else {
                        0.0
                    };
                    let min_v_span = ((v.stretch_bot_t - v.stretch_top_t)
                        .min(v.crown_fade_t.max(0.05))
                        * v.torso_len)
                        .max(1.0);
                    let min_pad = v.lateral_pad_neg.min(v.lateral_pad_pos).max(1.0);
                    let grad_profile = (0.5 * PI / min_v_span).max(0.5 * PI / min_pad);
                    let grad_fg = if masks.bg_protect_enabled() {
                        let g_slim = masks.max_grad_fg_slim_in(v.bounds);
                        let g_exp = masks.max_grad_fg_expand_in(v.bounds);
                        let g_blend = 1.5 / (0.35 * v.torso_len).max(1.0);
                        g_slim.max(g_exp) + g_blend
                    } else {
                        0.0
                    };
                    let grad_slot = v
                        .owner_slot
                        .filter(|_| masks.has_multi_slots())
                        .map_or(0.0, |slot| masks.max_grad_other_slot_in(slot, v.bounds));
                    let lip = v.lift_px.abs() * (grad_profile + grad_border + grad_fg + grad_slot);
                    v.substeps = substeps_from_lipschitz(lip, MAX_TORSO_SUBSTEPS);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn inverse(&self, q: [f32; 2], sw: f32, sh: f32, masks: &BodyProtectMasks) -> [f32; 2] {
        self.integrate(q, -1.0, sw, sh, masks)
    }

    #[inline]
    fn integrate(
        &self,
        q: [f32; 2],
        sign: f32,
        sw: f32,
        sh: f32,
        masks: &BodyProtectMasks,
    ) -> [f32; 2] {
        match self {
            Self::CosineAdditive {
                bounds,
                controls,
                substeps,
                uniform_protect,
            } => {
                if !in_bounds(q, *bounds) {
                    return q;
                }
                integrate_cosine_flow(
                    q,
                    controls,
                    *substeps,
                    *uniform_protect,
                    sign,
                    0.035,
                    sw,
                    sh,
                    masks,
                )
            }
            Self::CosineSelfRefresh {
                bounds,
                rounds,
                round_substeps,
                round_uniform_protect,
            } => {
                if !in_bounds(q, *bounds) {
                    return q;
                }
                let mut cur = q;
                if sign < 0.0 {
                    for ((round, &k), &uprot) in rounds
                        .iter()
                        .zip(round_substeps)
                        .zip(round_uniform_protect)
                    {
                        cur = integrate_cosine_flow(
                            cur, round, k, uprot, sign, 0.035, sw, sh, masks,
                        );
                    }
                } else {
                    for ((round, &k), &uprot) in rounds
                        .iter()
                        .zip(round_substeps)
                        .zip(round_uniform_protect)
                        .rev()
                    {
                        cur = integrate_cosine_flow(
                            cur, round, k, uprot, sign, 0.035, sw, sh, masks,
                        );
                    }
                }
                cur
            }
            Self::RadialScale {
                bounds,
                circles,
                substeps,
            } => {
                if !in_bounds(q, *bounds) {
                    return q;
                }
                let k = (*substeps).max(1);
                let inv_k = 1.0 / k as f32;
                let mut cur = q;
                for c in circles {
                    let step_gain = if sign < 0.0 {
                        c.gain * inv_k
                    } else {
                        -c.gain * inv_k
                    };
                    for _ in 0..k {
                        let vx = cur[0] - c.center[0];
                        let vy = cur[1] - c.center[1];
                        let r_sq = (vx * vx + vy * vy) * c.inv_radius_sq;
                        if r_sq >= 1.0 {
                            break;
                        }
                        let edge = border_taper_px(cur[0], cur[1], sw, sh, 0.035);
                        if edge <= 0.0 {
                            break;
                        }
                        let prot = protect_weight(cur[0], cur[1], c.protect, masks);
                        if prot <= 1e-6 {
                            break;
                        }
                        let factor = 1.0 - step_gain * (1.0 - r_sq) * edge * prot;
                        cur[0] = c.center[0] + vx * factor;
                        cur[1] = c.center[1] + vy * factor;
                    }
                }
                cur
            }
            Self::BrushLift {
                bounds,
                strokes,
                stroke_substeps,
            } => {
                if !in_bounds(q, *bounds) {
                    return q;
                }
                let mut cur = q;
                let step_one = |cur: &mut [f32; 2], s: &CosineControl, k: u8| {
                    let k = k.max(1);
                    let inv_k = sign / k as f32;
                    for _ in 0..k {
                        let dx = cur[0] - s.center[0];
                        let dy = cur[1] - s.center[1];
                        let r_sq = (dx * dx + dy * dy) * s.inv_radius_sq;
                        if r_sq >= 1.0 {
                            break;
                        }
                        let edge = border_taper_px(cur[0], cur[1], sw, sh, 0.05);
                        if edge <= 0.0 {
                            break;
                        }
                        let prot = protect_weight(cur[0], cur[1], s.protect, masks);
                        if prot <= 1e-6 {
                            break;
                        }
                        let f = 0.5 * (1.0 + (PI * r_sq.sqrt()).cos());
                        let mag = s.shift * f * edge * prot * inv_k;
                        cur[0] += s.dir_unit[0] * mag;
                        cur[1] += s.dir_unit[1] * mag;
                    }
                };
                if sign < 0.0 {
                    for (s, &k) in strokes.iter().zip(stroke_substeps) {
                        step_one(&mut cur, s, k);
                    }
                } else {
                    for (s, &k) in strokes.iter().zip(stroke_substeps).rev() {
                        step_one(&mut cur, s, k);
                    }
                }
                cur
            }
            Self::VerticalTorso(stretches) => {
                let mut cur = q;
                let apply_one = |cur: &mut [f32; 2], v: &VerticalTorsoStretch| {
                    if !in_bounds(*cur, v.bounds) {
                        return;
                    }
                    let k = v.substeps.max(1);
                    // Positive `lift_px` moves upper body UP (`-down`), so backward lookup (`sign < 0`)
                    // steps along `+down * lift_px`, while forward lookup (`sign > 0`) steps `-down`.
                    let dir_scale = -sign / k as f32;
                    for _ in 0..k {
                        let shift = vertical_torso_shift(v, *cur, sw, sh, masks);
                        if shift.abs() <= 1e-5 {
                            break;
                        }
                        let step = shift * dir_scale;
                        cur[0] += v.down[0] * step;
                        cur[1] += v.down[1] * step;
                    }
                };
                if sign < 0.0 {
                    for v in stretches {
                        apply_one(&mut cur, v);
                    }
                } else {
                    for v in stretches.iter().rev() {
                        apply_one(&mut cur, v);
                    }
                }
                cur
            }
        }
    }

    /// Forward map `src -> dst` for forwarding pose/face landmarks to downstream stages:
    /// starts from the exact reverse-time diffeomorphic flow and polishes with damped fixed-point
    /// iterations so it stays unconditionally convergent even across steep mask boundaries.
    pub(crate) fn forward(&self, src: [f32; 2], sw: f32, sh: f32, masks: &BodyProtectMasks) -> [f32; 2] {
        let mut dst = self.integrate(src, 1.0, sw, sh, masks);
        let mut best_dst = dst;
        let mut best_err = f32::INFINITY;
        for _ in 0..8 {
            let mapped = self.inverse(dst, sw, sh, masks);
            let err_x = mapped[0] - src[0];
            let err_y = mapped[1] - src[1];
            let err = err_x.hypot(err_y);
            if err < best_err {
                best_err = err;
                best_dst = dst;
            }
            if err < 1e-3 {
                return dst;
            }
            let damp = if err > best_err * 1.05 { 0.5 } else { 0.85 };
            dst[0] -= err_x * damp;
            dst[1] -= err_y * damp;
        }
        best_dst
    }
}

#[inline]
fn vertical_torso_shift(
    v: &VerticalTorsoStretch,
    p: [f32; 2],
    sw: f32,
    sh: f32,
    masks: &BodyProtectMasks,
) -> f32 {
    let rel_x = p[0] - v.shoulder_mid[0];
    let rel_y = p[1] - v.shoulder_mid[1];
    let t = (rel_x * v.down[0] + rel_y * v.down[1]) / v.torso_len;
    if t >= v.stretch_bot_t || t <= -(v.head_top_t + v.crown_fade_t) {
        return 0.0;
    }
    let x_signed = rel_x * v.lat[0] + rel_y * v.lat[1];
    let (x_lat, inner_w, pad_w) = if x_signed >= 0.0 {
        (x_signed, v.lateral_inner_pos, v.lateral_pad_pos)
    } else {
        (-x_signed, v.lateral_inner_neg, v.lateral_pad_neg)
    };
    if x_lat >= inner_w + pad_w {
        return 0.0;
    }
    let edge = border_taper_px(p[0], p[1], sw, sh, 0.03);
    if edge <= 0.0 {
        return 0.0;
    }
    let v_w = if t > v.stretch_top_t {
        let u = ((t - v.stretch_top_t) / (v.stretch_bot_t - v.stretch_top_t)).clamp(0.0, 1.0);
        0.5 * (1.0 + (PI * u).cos())
    } else if t >= -v.head_top_t {
        1.0
    } else {
        let u = ((-v.head_top_t - t) / v.crown_fade_t.max(0.05)).clamp(0.0, 1.0);
        0.5 * (1.0 + (PI * u).cos())
    };
    let h_w = if x_lat <= inner_w {
        1.0
    } else {
        let u = ((x_lat - inner_w) / pad_w.max(1.0)).clamp(0.0, 1.0);
        0.5 * (1.0 + (PI * u).cos())
    };
    let owner_keep = match v.owner_slot {
        Some(slot) if masks.has_multi_slots() => {
            1.0 - masks.other_slot_person_at(slot, p[0], p[1])
        }
        _ => 1.0,
    };
    if owner_keep <= 1e-5 {
        return 0.0;
    }
    let fg_keep = if masks.bg_protect_enabled() {
        // Smooth transition between wider head/shoulder halo (`t <= -0.05`) and tight waist halo
        // (`t >= 0.30`) eliminates the old `t > 0.15` step discontinuity while keeping waist-adjacent
        // background railings straight and letting the lifted head rise cleanly into upper margin.
        let blend_u = ((t + 0.05) / 0.35).clamp(0.0, 1.0);
        let slim_w = blend_u * blend_u * (3.0 - 2.0 * blend_u);
        let fg_at = |qx: f32, qy: f32| {
            let exp_v = masks.fg_expand_keep(qx, qy);
            if slim_w <= 1e-5 {
                exp_v
            } else if slim_w >= 1.0 - 1e-5 {
                masks.fg_slim_keep(qx, qy)
            } else {
                let slim_v = masks.fg_slim_keep(qx, qy);
                exp_v + (slim_v - exp_v) * slim_w
            }
        };
        let here = fg_at(p[0], p[1]);
        if v.lift_px > 0.0 {
            let probe_x = p[0] + v.down[0] * v.lift_px * v_w;
            let probe_y = p[1] + v.down[1] * v.lift_px * v_w;
            here.max(fg_at(probe_x, probe_y))
        } else {
            here
        }
    } else {
        1.0
    };
    v.lift_px * v_w * h_w * owner_keep * edge * fg_keep
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn integrate_cosine_flow(
    q: [f32; 2],
    controls: &[CosineControl],
    substeps: u8,
    uniform_protect: Option<ProtectFlags>,
    sign: f32,
    edge_frac: f32,
    sw: f32,
    sh: f32,
    masks: &BodyProtectMasks,
) -> [f32; 2] {
    let k = substeps.max(1);
    let step_scale = sign / k as f32;
    let mut cur = q;
    for _ in 0..k {
        let edge = border_taper_px(cur[0], cur[1], sw, sh, edge_frac);
        if edge <= 0.0 {
            break;
        }
        let mut sum_x = 0.0_f32;
        let mut sum_y = 0.0_f32;
        if let Some(flags) = uniform_protect {
            let prot = protect_weight(cur[0], cur[1], flags, masks);
            if prot <= 1e-6 {
                break;
            }
            let scale = edge * prot;
            for c in controls {
                let dx = cur[0] - c.center[0];
                let dy = cur[1] - c.center[1];
                let r_sq = (dx * dx + dy * dy) * c.inv_radius_sq;
                if r_sq >= 1.0 {
                    continue;
                }
                let f = 0.5 * (1.0 + (PI * r_sq.sqrt()).cos());
                let mag = c.shift * f * scale;
                sum_x += c.dir_unit[0] * mag;
                sum_y += c.dir_unit[1] * mag;
            }
        } else {
            for c in controls {
                let dx = cur[0] - c.center[0];
                let dy = cur[1] - c.center[1];
                let r_sq = (dx * dx + dy * dy) * c.inv_radius_sq;
                if r_sq >= 1.0 {
                    continue;
                }
                let f = 0.5 * (1.0 + (PI * r_sq.sqrt()).cos());
                let prot = protect_weight(cur[0], cur[1], c.protect, masks);
                let mag = c.shift * f * edge * prot;
                sum_x += c.dir_unit[0] * mag;
                sum_y += c.dir_unit[1] * mag;
            }
        }
        if sum_x * sum_x + sum_y * sum_y <= 1e-8 {
            break;
        }
        cur[0] += sum_x * step_scale;
        cur[1] += sum_y * step_scale;
    }
    cur
}

fn uniform_protect_of(controls: &[CosineControl]) -> Option<ProtectFlags> {
    let first = controls.first()?.protect;
    controls.iter().all(|c| c.protect == first).then_some(first)
}

fn substeps_from_lipschitz(lip: f32, max_substeps: u8) -> u8 {
    if !lip.is_finite() || lip <= MAX_STEP_LIPSCHITZ {
        return 1;
    }
    (lip / MAX_STEP_LIPSCHITZ).ceil().clamp(1.0, max_substeps as f32) as u8
}

fn touches_border(bounds: [f32; 4], sw: f32, sh: f32, band: f32) -> bool {
    bounds[0] < band || bounds[1] < band || bounds[2] > sw - band || bounds[3] > sh - band
}

fn estimate_cosine_lipschitz(
    controls: &[CosineControl],
    bounds: [f32; 4],
    _sw: f32,
    _sh: f32,
    edge_frac: f32,
    masks: &BodyProtectMasks,
) -> f32 {
    if controls.is_empty() {
        return 0.0;
    }
    let grad_mask = if let Some(u) = uniform_protect_of(controls) {
        masks.max_combined_weight_grad_in(bounds, edge_frac, u.face, u.hand, u.arm_hand, u.bg_mode)
    } else {
        let mut g = 0.0_f32;
        for c in controls {
            let cb = [
                c.center[0] - c.radius,
                c.center[1] - c.radius,
                c.center[0] + c.radius,
                c.center[1] + c.radius,
            ];
            g = g.max(masks.max_combined_weight_grad_in(
                cb,
                edge_frac,
                c.protect.face,
                c.protect.hand,
                c.protect.arm_hand,
                c.protect.bg_mode,
            ));
        }
        g
    };

    let mut max_shift = 0.0_f32;
    let mut max_cosine_grad = 0.0_f32;
    for (i, ci) in controls.iter().enumerate() {
        let mut s_sum = ci.shift.abs();
        let mut g_sum = ci.shift.abs() * (0.5 * PI / ci.radius);
        for (j, cj) in controls.iter().enumerate() {
            if i == j {
                continue;
            }
            let dist = (ci.center[0] - cj.center[0]).hypot(ci.center[1] - cj.center[1]);
            let r_sum = ci.radius + cj.radius;
            if dist < r_sum {
                let w = (1.0 - dist / r_sum).clamp(0.0, 1.0);
                s_sum += cj.shift.abs() * w;
                g_sum += cj.shift.abs() * (0.5 * PI / cj.radius) * w;
            }
        }
        max_shift = max_shift.max(s_sum);
        max_cosine_grad = max_cosine_grad.max(g_sum);
    }
    max_cosine_grad + max_shift * grad_mask
}

pub(crate) fn bounds_of_cosines(controls: &[CosineControl]) -> [f32; 4] {
    let mut b = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    for c in controls {
        b[0] = b[0].min(c.center[0] - c.radius);
        b[1] = b[1].min(c.center[1] - c.radius);
        b[2] = b[2].max(c.center[0] + c.radius);
        b[3] = b[3].max(c.center[1] + c.radius);
    }
    b
}

pub(crate) fn bounds_of_circles(circles: &[RadialCircle]) -> [f32; 4] {
    let mut b = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    for c in circles {
        b[0] = b[0].min(c.center[0] - c.radius);
        b[1] = b[1].min(c.center[1] - c.radius);
        b[2] = b[2].max(c.center[0] + c.radius);
        b[3] = b[3].max(c.center[1] + c.radius);
    }
    b
}

#[inline]
fn in_bounds(q: [f32; 2], b: [f32; 4]) -> bool {
    q[0] >= b[0] && q[0] <= b[2] && q[1] >= b[1] && q[1] <= b[3]
}

#[inline]
fn protect_weight(x: f32, y: f32, flags: ProtectFlags, masks: &BodyProtectMasks) -> f32 {
    let mut keep = 1.0_f32;
    if flags.face {
        keep *= 1.0 - masks.face_at(x, y);
    }
    if flags.arm_hand {
        keep *= 1.0 - 0.90 * masks.arm_hand_at(x, y);
    } else if flags.hand {
        keep *= 1.0 - 0.92 * masks.hand_at(x, y);
    }
    if flags.bg_mode == 1 {
        keep *= masks.fg_slim_keep(x, y);
    } else if flags.bg_mode == 2 {
        keep *= masks.fg_expand_keep(x, y);
    }
    keep.clamp(0.0, 1.0)
}

#[inline]
fn border_taper_px(x: f32, y: f32, sw: f32, sh: f32, frac: f32) -> f32 {
    let band = (frac * sw.min(sh)).max(3.0);
    let d = x.min(sw - x).min(y).min(sh - y).max(0.0);
    let t = (d / band).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
