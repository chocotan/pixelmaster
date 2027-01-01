//! Thigh and calf controls share a knee transition and per-leg contour scans.

use super::{
    add, bounded_radius, dot, len, mix, mul, normal, normalize_cosine_overlaps, resolve_limb_class,
    scan_limb_half_edge, sub, unit, AnalyticOp, CosineControl, ForegroundBand, LimbProtection,
    LocalBodyShapingMask, ProtectFlags, SceneContext, KP_L_ANK, KP_L_HIP, KP_L_KNEE, KP_R_ANK,
    KP_R_HIP, KP_R_KNEE, P,
};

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

/// Unified Slim Legs (`thigh` + `calf`, bidirectional `[-100, +100]`).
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
                            let foreground = ForegroundBand::for_direction(t_s > 0.0);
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
                            let foreground = ForegroundBand::for_direction(s_eff > 0.0);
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
