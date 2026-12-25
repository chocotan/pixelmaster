//! Meshless analytic local body warp primitives (raised-cosine directional push/pull,
//! self-refresh cosine, dual-center radial spherical scale, sequential brush lift, and
//! coherent vertical torso stretch).

use std::f32::consts::PI;

use super::masks::BodyProtectMasks;

/// Protection flags for a single analytic warp kernel.
#[derive(Clone, Copy, Debug)]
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
    /// Full-weight lateral half-width covering shoulders/head/torso.
    pub(crate) lateral_inner_half_w: f32,
    /// Lateral smooth cosine taper margin outside `lateral_inner_half_w`.
    pub(crate) lateral_pad: f32,
    pub(crate) bounds: [f32; 4],
}

/// One ordered analytic body warp pass.
#[derive(Clone, Debug)]
pub(crate) enum AnalyticOp {
    /// Additive raised-cosine directional pass (legs, arms, waist, shoulders, swan neck, fluency).
    CosineAdditive {
        bounds: [f32; 4],
        controls: Vec<CosineControl>,
    },
    /// Two-round self-refresh cosine pass (hips rounding + complementary waist tuck).
    CosineSelfRefresh {
        bounds: [f32; 4],
        rounds: Vec<Vec<CosineControl>>,
    },
    /// Spherical radial scale circles (frontal chest enlarge/reduce).
    RadialScale {
        bounds: [f32; 4],
        circles: Vec<RadialCircle>,
    },
    /// Sequential smooth upward brush strokes (chest lift across full bust line).
    BrushLift {
        bounds: [f32; 4],
        strokes: Vec<CosineControl>,
    },
    /// Coherent upward torso + head stretch (upper_body_len & waist_len).
    VerticalTorso(VerticalTorsoStretch),
}

impl AnalyticOp {
    #[inline]
    pub(crate) fn inverse(&self, q: [f32; 2], sw: f32, sh: f32, masks: &BodyProtectMasks) -> [f32; 2] {
        match self {
            Self::CosineAdditive { bounds, controls } => {
                if !in_bounds(q, *bounds) {
                    return q;
                }
                let edge = border_taper_px(q[0], q[1], sw, sh, 0.035);
                if edge <= 0.0 {
                    return q;
                }
                let mut sum_x = 0.0_f32;
                let mut sum_y = 0.0_f32;
                for c in controls {
                    let dx = q[0] - c.center[0];
                    let dy = q[1] - c.center[1];
                    let r_sq = (dx * dx + dy * dy) * c.inv_radius_sq;
                    if r_sq >= 1.0 {
                        continue;
                    }
                    let f = 0.5 * (1.0 + (PI * r_sq.sqrt()).cos());
                    let prot = protect_weight(q[0], q[1], c.protect, masks);
                    let mag = c.shift * f * edge * prot;
                    sum_x += c.dir_unit[0] * mag;
                    sum_y += c.dir_unit[1] * mag;
                }
                [q[0] - sum_x, q[1] - sum_y]
            }
            Self::CosineSelfRefresh { bounds, rounds } => {
                if !in_bounds(q, *bounds) {
                    return q;
                }
                let mut cur = q;
                for round in rounds {
                    let edge = border_taper_px(cur[0], cur[1], sw, sh, 0.035);
                    if edge <= 0.0 {
                        continue;
                    }
                    let mut sum_x = 0.0_f32;
                    let mut sum_y = 0.0_f32;
                    for c in round {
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
                    cur[0] -= sum_x;
                    cur[1] -= sum_y;
                }
                cur
            }
            Self::RadialScale { bounds, circles } => {
                if !in_bounds(q, *bounds) {
                    return q;
                }
                let edge = border_taper_px(q[0], q[1], sw, sh, 0.035);
                if edge <= 0.0 {
                    return q;
                }
                let mut cur = q;
                for c in circles {
                    let vx = cur[0] - c.center[0];
                    let vy = cur[1] - c.center[1];
                    let r_sq = (vx * vx + vy * vy) * c.inv_radius_sq;
                    if r_sq >= 1.0 {
                        continue;
                    }
                    let falloff = 1.0 - r_sq;
                    let prot = protect_weight(cur[0], cur[1], c.protect, masks);
                    let factor = 1.0 - c.gain * falloff * edge * prot;
                    cur[0] = c.center[0] + vx * factor;
                    cur[1] = c.center[1] + vy * factor;
                }
                cur
            }
            Self::BrushLift { bounds, strokes } => {
                if !in_bounds(q, *bounds) {
                    return q;
                }
                let mut cur = q;
                for s in strokes {
                    let dx = cur[0] - s.center[0];
                    let dy = cur[1] - s.center[1];
                    let r_sq = (dx * dx + dy * dy) * s.inv_radius_sq;
                    if r_sq >= 1.0 {
                        continue;
                    }
                    let edge = border_taper_px(cur[0], cur[1], sw, sh, 0.05);
                    if edge <= 0.0 {
                        continue;
                    }
                    let r = r_sq.sqrt();
                    let f = 0.5 * (1.0 + (PI * r).cos());
                    let prot = protect_weight(cur[0], cur[1], s.protect, masks);
                    let mag = s.shift * f * edge * prot;
                    cur[0] -= s.dir_unit[0] * mag;
                    cur[1] -= s.dir_unit[1] * mag;
                }
                cur
            }
            Self::VerticalTorso(v) => {
                if !in_bounds(q, v.bounds) {
                    return q;
                }
                let rel_x = q[0] - v.shoulder_mid[0];
                let rel_y = q[1] - v.shoulder_mid[1];
                let t = (rel_x * v.down[0] + rel_y * v.down[1]) / v.torso_len;
                if t >= v.stretch_bot_t || t <= -(v.head_top_t + v.crown_fade_t) {
                    return q;
                }
                let x_lat = (rel_x * v.lat[0] + rel_y * v.lat[1]).abs();
                if x_lat >= v.lateral_inner_half_w + v.lateral_pad {
                    return q;
                }

                // Vertical profile: 0 at hips (t >= stretch_bot_t), cosine ramp over
                // [stretch_top_t .. stretch_bot_t], 1.0 across chest/shoulders/head,
                // smooth cosine taper above hair crown.
                let v_w = if t > v.stretch_top_t {
                    let u = ((t - v.stretch_top_t) / (v.stretch_bot_t - v.stretch_top_t))
                        .clamp(0.0, 1.0);
                    0.5 * (1.0 + (PI * u).cos())
                } else if t >= -v.head_top_t {
                    1.0
                } else {
                    let u = ((-v.head_top_t - t) / v.crown_fade_t.max(0.05)).clamp(0.0, 1.0);
                    0.5 * (1.0 + (PI * u).cos())
                };

                // Lateral profile: 1.0 across person width, smooth cosine fade outside.
                let h_w = if x_lat <= v.lateral_inner_half_w {
                    1.0
                } else {
                    let u = ((x_lat - v.lateral_inner_half_w) / v.lateral_pad.max(1.0))
                        .clamp(0.0, 1.0);
                    0.5 * (1.0 + (PI * u).cos())
                };

                let edge = border_taper_px(q[0], q[1], sw, sh, 0.03);
                // When background protection is enabled, attenuate outside the dilated foreground
                // silhouette so horizontal railings & brick joints behind the waist stay straight.
                let fg_keep = if masks.bg_protect_enabled() {
                    // Use tight foreground halo along the waist/torso so horizontal railings right
                    // next to the sleeves stay straight, and expanded halo above the shoulders/crown
                    // so the lifted head transitions smoothly into the upper margin.
                    let probe_x = q[0] + v.down[0] * v.lift_px * v_w;
                    let probe_y = q[1] + v.down[1] * v.lift_px * v_w;
                    if t > 0.15 {
                        masks.fg_slim_keep(q[0], q[1]).max(masks.fg_slim_keep(probe_x, probe_y))
                    } else {
                        masks.fg_expand_keep(q[0], q[1]).max(masks.fg_expand_keep(probe_x, probe_y))
                    }
                } else {
                    1.0
                };

                // Positive `lift_px` moves upper body UP (`-down`), so backward lookup reads from
                // `+down * lift_px`.
                let shift = v.lift_px * v_w * h_w * edge * fg_keep;
                [q[0] + v.down[0] * shift, q[1] + v.down[1] * shift]
            }
        }
    }

    /// Fixed-point forward map `src -> dst` for forwarding pose/face landmarks to downstream stages.
    pub(crate) fn forward(&self, src: [f32; 2], sw: f32, sh: f32, masks: &BodyProtectMasks) -> [f32; 2] {
        let mut dst = src;
        for _ in 0..8 {
            let mapped = self.inverse(dst, sw, sh, masks);
            let err_x = mapped[0] - src[0];
            let err_y = mapped[1] - src[1];
            dst[0] -= err_x;
            dst[1] -= err_y;
            if err_x.abs() < 1e-3 && err_y.abs() < 1e-3 {
                break;
            }
        }
        dst
    }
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
