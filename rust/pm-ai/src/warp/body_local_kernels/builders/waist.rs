//! Waist contour contraction. Clothing is part of the owner silhouette.
//! A crossing arm is a stationary occluder, never a new waist edge.
use super::{
    bounded_radius, in_canvas, len, mix, mul, normalize_cosine_overlaps, sub, AnalyticOp,
    BodyProtectMasks, CosineControl, ForegroundBand, LimbProtection, ProtectFlags, SceneContext, P,
};

// Fraction along the shoulder-to-hip axis, then relative contraction.
const WAIST_SECTIONS: [(f32, f32); 4] = [(0.46, 0.62), (0.56, 1.0), (0.66, 0.94), (0.76, 0.54)];
const MAX_HALF_WIDTH_CONTRACTION: f32 = 0.175;

pub(crate) fn build_slim_waist(
    ctx: &SceneContext<'_>,
    raw: f32,
    masks: &BodyProtectMasks,
) -> (Option<AnalyticOp>, bool, &'static str) {
    let Some(bank) = ctx.bank else {
        return (None, false, "requires valid scene WholePerson bank");
    };
    let s = (raw / 100.0).clamp(0.0, 1.0);
    let mut avail = false;
    let mut controls = Vec::new();
    let mut missing_material = false;

    for pose in &ctx.poses {
        // Never let is_person fall back to the union when writing a local edit.
        let Some(owner) = pose
            .slot
            .filter(|&slot| slot < bank.slots() && pose.mask.is_some())
        else {
            missing_material = true;
            continue;
        };
        let Some((sh_mid, hip_mid, _, lat, torso_len, sh_w)) = ctx.torso_frame(pose, true) else {
            continue;
        };
        let is_torso = |q: P| ctx.is_person(pose, q) && !ctx.is_arm_or_hand(pose, q);
        let max_scan = (sh_w * 1.1).max(torso_len * 0.70);
        let mut person_controls = Vec::new();
        let mut hits = 0usize;

        for (t, bell) in WAIST_SECTIONS {
            let c = mix(sh_mid, hip_mid, t);
            if !in_canvas(c, ctx.sw, ctx.sh) {
                continue;
            }
            let el = ctx.march_edge(c, mul(lat, -1.0), max_scan, ctx.step, is_torso);
            let er = ctx.march_edge(c, lat, max_scan, ctx.step, is_torso);
            let center = match (el, er) {
                (Some(a), Some(b)) => mix(a, b, 0.5),
                _ => c,
            };
            // Skip the obstructed side without disabling the other one.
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
                let radius = masks.limit_radius_to_owner(owner, edge, preferred);
                let shift = half_w * MAX_HALF_WIDTH_CONTRACTION * bell * s * (radius / preferred);
                if let Some(ctrl) = CosineControl::new(
                    edge,
                    in_dir,
                    radius,
                    shift,
                    ProtectFlags {
                        face: true,
                        limbs: LimbProtection::StationaryArms,
                        foreground: ForegroundBand::Tight,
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
    let reason = match (avail || op.is_some(), missing_material) {
        (false, true) => "requires a resolved person slot and local arm mask",
        (true, true) => "visible waist only; skipped poses missing a person slot or arm mask",
        (true, false) => "inward contraction of visible waist contours",
        (false, false) => "requires visible waist and torso mask",
    };
    (op, avail, reason)
}
