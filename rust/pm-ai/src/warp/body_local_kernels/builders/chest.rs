//! Radial volume controls and sequential vertical lift strokes.

use super::super::kernels::RadialCircle;
use super::{
    add, bounded_radius, in_canvas, len, mix, mul, sub, AnalyticOp, CosineControl, ForegroundBand,
    LimbProtection, ProtectFlags, SceneContext, P,
};

/// Chest Enlarge (`chest_enlarge`, bidirectional `[-100, +100]`, dual radial).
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
            foreground: ForegroundBand::None, // Strictly zero outside circle; stays inside torso.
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

/// Chest Lift (`chest_lift`, `[0, 100]`, 30-stroke smooth upward bust sweep).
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
            foreground: ForegroundBand::Tight,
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
