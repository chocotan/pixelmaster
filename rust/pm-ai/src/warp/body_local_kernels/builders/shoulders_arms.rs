//! Shoulder width, shoulder angle and continuous upper-arm and forearm controls.

use super::{
    add, bounded_radius, dot, in_canvas, len, mix, mul, normal, normalize_cosine_overlaps,
    resolve_limb_class, scan_limb_half_edge, sub, unit, AnalyticOp, CosineControl, ForegroundBand,
    LimbProtection, ProtectFlags, SceneContext, KP_L_ELB, KP_L_SH, KP_L_WRI, KP_R_ELB, KP_R_SH,
    KP_R_WRI,
};

/// Shoulder Width (`shoulder_width`, bidirectional `[-100, +100]`, hip-free).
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
            let foreground = ForegroundBand::for_direction(s <= 0.0);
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
                        foreground,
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

/// Right-Angle Shoulder (`right_shoulder`, `[0, 100]`, hip-free).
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
                        foreground: ForegroundBand::Wide,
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

/// Slim Arm (`slim_arm`, bidirectional `[-100, +100]`, continuous elbow).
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
                    let foreground = ForegroundBand::for_direction(s > 0.0);
                    if let Some(ctrl) = CosineControl::new(
                        edge,
                        in_dir,
                        radius,
                        shift,
                        ProtectFlags {
                            face: true,
                            limbs: LimbProtection::Hands,
                            foreground,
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
