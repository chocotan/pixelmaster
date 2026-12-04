use super::*;
use super::face::encode_pixcake_ops_table;

pub fn build_body_geometry_tables(
    pose: &crate::pose::PoseInstance,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> Vec<[[f32; 4]; 64]> {
    let rel = pose.reliability.clamp(0.0, 1.0);
    if !p.body_active() || rel <= 1e-4 || source_width == 0 || source_height == 0 {
        return Vec::new();
    }
    let kp = &pose.keypoints;
    // COCO-17 indices:
    // 0=Nose, 1=LEye, 2=REye, 3=LEar, 4=REar, 5=LShoulder, 6=RShoulder,
    // 7=LElbow, 8=RElbow, 9=LWrist, 10=RWrist, 11=LHip, 12=RHip,
    // 13=LKnee, 14=RKnee, 15=LAnkle, 16=RAnkle.
    let valid_kp = |idx: usize| -> Option<[f32; 2]> {
        let k = kp[idx];
        (k[2] > 0.20 && k[0].is_finite() && k[1].is_finite()).then_some([k[0], k[1]])
    };
    let (Some(ls), Some(rs), Some(lh), Some(rh)) =
        (valid_kp(5), valid_kp(6), valid_kp(11), valid_kp(12))
    else {
        return Vec::new();
    };
    let mid_sh = mul(add2(ls, rs), 0.5);
    let mid_hip = mul(add2(lh, rh), 0.5);
    let spine = sub(mid_hip, mid_sh);
    let torso_h = len(spine);
    let sh_w = len(sub(rs, ls));
    let hip_w = len(sub(rh, lh));
    if !torso_h.is_finite() || torso_h < 8.0 || !sh_w.is_finite() || !hip_w.is_finite() {
        return Vec::new();
    }
    let down = [spine[0] / torso_h, spine[1] / torso_h];
    let right = [-down[1], down[0]];
    let body_w = sh_w.max(hip_w).max(torso_h * 0.35);
    let pregnant_protect = p.pregnant_protect > 0.5;

    let mut ops = Vec::with_capacity(24);
    let push_pair = |ops: &mut Vec<WarpOp>,
                     center_mid: [f32; 2],
                     half_span: f32,
                     ry: f32,
                     push_frac: f32,
                     strength: f32,
                     protect_mask: u32| {
        let rx = (half_span * 1.15).max(8.0);
        let ry = ry.max(8.0);
        for side in [-1.0f32, 1.0f32] {
            let edge_pt = add2(center_mid, mul(right, side * half_span));
            let delta = mul(right, -side * push_frac * body_w * strength);
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: edge_pt,
                rx,
                ry,
                dx_or_strength: delta[0],
                dy: delta[1],
                protect_mask,
            });
        }
    };

    // 1. Global `body_slim` (+ `body_slim_inc` boost); skips waist when `pregnant_protect` is enabled.
    let slim_inc_mul = 1.0 + 0.5 * (p.body_slim_inc / 100.0).clamp(0.0, 1.0);
    let slim_s = ((p.body_slim / 100.0).clamp(-1.0, 1.0) * slim_inc_mul).clamp(-1.4, 1.4) * rel;
    let waist_mid = add2(mid_sh, mul(spine, 0.62));
    let waist_half = 0.5 * (sh_w * 0.42 + hip_w * 0.58);
    if slim_s.abs() > 1e-4 {
        if !pregnant_protect {
            push_pair(&mut ops, waist_mid, waist_half * 1.05, torso_h * 0.34, 0.085, slim_s, PROTECT_NONE);
        }
        push_pair(&mut ops, mid_hip, hip_w * 0.62, torso_h * 0.30, 0.070, slim_s, if pregnant_protect { PROTECT_NOSE } else { PROTECT_NONE });
        if let (Some(lk), Some(rk)) = (valid_kp(13), valid_kp(14)) {
            let thigh_l = mul(add2(lh, lk), 0.5);
            let thigh_r = mul(add2(rh, rk), 0.5);
            let thigh_mid = mul(add2(thigh_l, thigh_r), 0.5);
            let thigh_half = (0.5 * len(sub(thigh_r, thigh_l))).max(hip_w * 0.36);
            let thigh_len = len(sub(thigh_mid, mid_hip)).max(torso_h * 0.35);
            push_pair(&mut ops, thigh_mid, thigh_half * 1.08, thigh_len * 0.55, 0.055, slim_s, PROTECT_NONE);
        }
    }

    // 2. Dedicated waist slimming (`slim_waist`, 0..100) — automatically disabled by `pregnant_protect`.
    let waist_s = (p.slim_waist / 100.0).clamp(0.0, 1.0) * rel;
    if waist_s > 1e-4 && !pregnant_protect {
        push_pair(&mut ops, waist_mid, waist_half * 1.02, torso_h * 0.30, 0.11, waist_s, PROTECT_EYES);
    }

    // 3. Hip enhancement (`hips`, 0..100): smooth outward + slight upward curve.
    let hip_s = (p.hips / 100.0).clamp(0.0, 1.0) * rel;
    if hip_s > 1e-4 {
        let rx = (hip_w * 0.72).max(10.0);
        let ry = (torso_h * 0.30).max(10.0);
        for side in [-1.0f32, 1.0f32] {
            let edge_pt = add2(mid_hip, mul(right, side * hip_w * 0.62));
            let delta = add2(mul(right, side * 0.085 * body_w * hip_s), mul(down, -0.025 * torso_h * hip_s));
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: edge_pt,
                rx,
                ry,
                dx_or_strength: delta[0],
                dy: delta[1],
                protect_mask: PROTECT_EYES,
            });
        }
    }

    // 4. Thigh & Calf slimming (`thigh`, `calf`, 0..100).
    let thigh_s = (p.thigh / 100.0).clamp(0.0, 1.0) * rel;
    if thigh_s > 1e-4 {
        if let (Some(lk), Some(rk)) = (valid_kp(13), valid_kp(14)) {
            for (hip, knee) in [(lh, lk), (rh, rk)] {
                let seg = sub(knee, hip);
                let seg_len = len(seg).max(12.0);
                let mid = add2(hip, mul(seg, 0.46));
                let half_t = (hip_w * 0.28).max(8.0);
                for side in [-1.0f32, 1.0f32] {
                    let edge = add2(mid, mul(right, side * half_t));
                    let delta = mul(right, -side * 0.065 * body_w * thigh_s);
                    ops.push(WarpOp {
                        kind: PIXCAKE_OP_PUSH,
                        center: edge,
                        rx: half_t * 1.15,
                        ry: seg_len * 0.42,
                        dx_or_strength: delta[0],
                        dy: delta[1],
                        protect_mask: PROTECT_EYES,
                    });
                }
            }
        }
    }
    let calf_s = (p.calf / 100.0).clamp(0.0, 1.0) * rel;
    if calf_s > 1e-4 {
        if let (Some(lk), Some(rk), Some(la), Some(ra)) = (valid_kp(13), valid_kp(14), valid_kp(15), valid_kp(16)) {
            for (knee, ankle) in [(lk, la), (rk, ra)] {
                let seg = sub(ankle, knee);
                let seg_len = len(seg).max(12.0);
                let mid = add2(knee, mul(seg, 0.38));
                let half_c = (hip_w * 0.21).max(7.0);
                for side in [-1.0f32, 1.0f32] {
                    let edge = add2(mid, mul(right, side * half_c));
                    let delta = mul(right, -side * 0.052 * body_w * calf_s);
                    ops.push(WarpOp {
                        kind: PIXCAKE_OP_PUSH,
                        center: edge,
                        rx: half_c * 1.15,
                        ry: seg_len * 0.38,
                        dx_or_strength: delta[0],
                        dy: delta[1],
                        protect_mask: PROTECT_EYES,
                    });
                }
            }
        }
    }

    // 5. Upper-arm slimming (`slim_arm`, -100..100).
    let arm_s = (p.slim_arm / 100.0).clamp(-1.0, 1.0) * rel;
    if arm_s.abs() > 1e-4 {
        for (sh, el_idx) in [(ls, 7usize), (rs, 8usize)] {
            if let Some(el) = valid_kp(el_idx) {
                let arm_v = sub(el, sh);
                let arm_len = len(arm_v);
                if arm_len > 10.0 {
                    let arm_dir = [arm_v[0] / arm_len, arm_v[1] / arm_len];
                    let arm_perp = [-arm_dir[1], arm_dir[0]];
                    let arm_mid = add2(sh, mul(arm_v, 0.45));
                    let half_a = (sh_w * 0.16).max(6.0);
                    for side in [-1.0f32, 1.0f32] {
                        let edge = add2(arm_mid, mul(arm_perp, side * half_a));
                        let delta = mul(arm_perp, -side * 0.048 * body_w * arm_s);
                        ops.push(WarpOp {
                            kind: PIXCAKE_OP_PUSH,
                            center: edge,
                            rx: (arm_len * 0.36).max(half_a * 1.2),
                            ry: (arm_len * 0.36).max(half_a * 1.2),
                            dx_or_strength: delta[0],
                            dy: delta[1],
                            protect_mask: PROTECT_EYES,
                        });
                    }
                }
            }
        }
    }

    // Head center estimation for head/neck/shoulder sculpting.
    let head_center = valid_kp(0).unwrap_or_else(|| add2(mid_sh, mul(down, -0.34 * torso_h)));
    let neck_mid = add2(mid_sh, mul(sub(head_center, mid_sh), 0.42));
    let neck_h = len(sub(head_center, mid_sh)).max(0.22 * torso_h);
    let neck_half = (sh_w * 0.20).max(8.0);

    // 6. Small head (`little_head`, -100..100): positive shrinks head smoothly.
    let lh_s = (p.little_head / 100.0).clamp(-1.0, 1.0) * rel;
    if lh_s.abs() > 1e-4 {
        let head_r = (body_w * 0.42).max(neck_h * 0.72);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_SCALE,
            center: add2(head_center, mul(down, -0.06 * neck_h)),
            rx: head_r,
            ry: head_r * 1.12,
            dx_or_strength: -lh_s * 0.125,
            dy: 0.0,
            protect_mask: PROTECT_NONE,
        });
    }

    // 7. Neck length (`neck_len`, -100..100): shifts head subtly up and lowers clavicle line.
    let nl_s = (p.neck_len / 100.0).clamp(-1.0, 1.0) * rel;
    if nl_s.abs() > 1e-4 {
        let shift = nl_s * 0.055 * torso_h;
        let up_d = mul(down, -shift);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: head_center,
            rx: body_w * 0.52,
            ry: neck_h * 0.95,
            dx_or_strength: up_d[0],
            dy: up_d[1],
            protect_mask: PROTECT_NONE,
        });
        let dn_d = mul(down, shift * 0.65);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: mid_sh,
            rx: sh_w * 0.65,
            ry: torso_h * 0.22,
            dx_or_strength: dn_d[0],
            dy: dn_d[1],
            protect_mask: PROTECT_EYES,
        });
    }

    // 8. Slim neck (`slim_neck`, 0..100) + Swan neck (`swan_neck`, 0..100).
    let sn_s = (p.slim_neck / 100.0).clamp(0.0, 1.0) * rel;
    let sw_s = (p.swan_neck / 100.0).clamp(0.0, 1.0) * rel;
    let combined_neck = (sn_s + 0.65 * sw_s).clamp(0.0, 1.3);
    if combined_neck > 1e-4 {
        push_pair(&mut ops, neck_mid, neck_half, neck_h * 0.45, 0.048, combined_neck, PROTECT_EYES);
    }
    if sw_s > 1e-4 {
        // Flatten trapezius slope cleanly downward on both sides between neck base and shoulders.
        let drop = mul(down, 0.042 * torso_h * sw_s);
        for sh_pt in [ls, rs] {
            let trap = add2(mid_sh, mul(sub(sh_pt, mid_sh), 0.55));
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: trap,
                rx: sh_w * 0.28,
                ry: torso_h * 0.18,
                dx_or_strength: drop[0],
                dy: drop[1],
                protect_mask: PROTECT_EYES,
            });
        }
    }

    // 9. Right-angle shoulders (`right_shoulder`, 0..100): lift outer shoulder tips slightly & square slope.
    let rs_s = (p.right_shoulder / 100.0).clamp(0.0, 1.0) * rel;
    if rs_s > 1e-4 {
        let trap_drop = mul(down, 0.032 * torso_h * rs_s);
        for (sh_pt, sx) in [(ls, -1.0f32), (rs, 1.0f32)] {
            let trap = add2(mid_sh, mul(sub(sh_pt, mid_sh), 0.48));
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: trap,
                rx: sh_w * 0.24,
                ry: torso_h * 0.16,
                dx_or_strength: trap_drop[0],
                dy: trap_drop[1],
                protect_mask: PROTECT_EYES,
            });
            let lift = add2(mul(down, -0.038 * torso_h * rs_s), mul(right, sx * 0.028 * sh_w * rs_s));
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: sh_pt,
                rx: sh_w * 0.26,
                ry: torso_h * 0.18,
                dx_or_strength: lift[0],
                dy: lift[1],
                protect_mask: PROTECT_EYES,
            });
        }
    }

    if ops.is_empty() {
        return Vec::new();
    }

    // Zone 0 (PROTECT_EYES bit): protect head/face during neck/shoulder/torso pulls.
    let head_zone = valid_kp(0)
        .map(|nose| [nose[0], nose[1], body_w * 0.38, body_w * 0.42])
        .unwrap_or([0.0; 4]);
    // Zone 1 (PROTECT_NOSE bit): pregnant belly protection ellipse when `pregnant_protect` is ON.
    let belly_zone = if pregnant_protect {
        [waist_mid[0], waist_mid[1], waist_half * 1.15, torso_h * 0.36]
    } else {
        [0.0; 4]
    };

    ops.chunks(PIXCAKE_MAX_OPS)
        .map(|chunk| {
            encode_pixcake_ops_table(
                chunk,
                right,
                [head_zone, belly_zone, [0.0; 4]],
                source_width,
                source_height,
            )
        })
        .collect()
}

/// Backwards-compatible wrapper for C ABI callers passing only `body_slim`.
pub fn build_body_geometry_table(
    pose: &crate::pose::PoseInstance,
    body_slim: f32,
    source_width: u32,
    source_height: u32,
) -> [[f32; 4]; 64] {
    let p = LiquifyParams {
        body_slim,
        ..LiquifyParams::default()
    };
    build_body_geometry_tables(pose, &p, source_width, source_height)
        .into_iter()
        .next()
        .unwrap_or([[0.0f32; 4]; 64])
}

