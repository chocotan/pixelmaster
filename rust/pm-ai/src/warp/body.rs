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

    // 1. Global full-body `body_slim` (+ `body_slim_inc` boost or standalone):
    //    harmoniously slims upper torso/ribcage, upper arms, waist (unless `pregnant_protect`),
    //    hips, thighs, and calves instead of only pinching the waist.
    let raw_slim = (p.body_slim / 100.0).clamp(-1.0, 1.0);
    let raw_inc = (p.body_slim_inc / 100.0).clamp(0.0, 1.0);
    let slim_s = if raw_slim.abs() > 1e-4 {
        (raw_slim * (1.0 + 0.50 * raw_inc)).clamp(-1.4, 1.4) * rel
    } else if raw_inc > 1e-4 {
        (raw_inc * 0.72) * rel
    } else {
        0.0
    };
    let waist_mid = add2(mid_sh, mul(spine, 0.62));
    let waist_half = 0.5 * (sh_w * 0.42 + hip_w * 0.58);
    if slim_s.abs() > 1e-4 {
        // Upper torso / ribcage / shoulder contour (protected from warping head/face).
        let upper_mid = add2(mid_sh, mul(spine, 0.24));
        push_pair(&mut ops, upper_mid, sh_w * 0.56, torso_h * 0.28, 0.058, slim_s, PROTECT_EYES);
        // Upper arms (when elbows are detected).
        for (sh, el_idx) in [(ls, 7usize), (rs, 8usize)] {
            if let Some(el) = valid_kp(el_idx) {
                let arm_v = sub(el, sh);
                let arm_len = len(arm_v);
                if arm_len > 10.0 {
                    let arm_dir = [arm_v[0] / arm_len, arm_v[1] / arm_len];
                    let arm_perp = [-arm_dir[1], arm_dir[0]];
                    let arm_mid = add2(sh, mul(arm_v, 0.46));
                    let half_a = (sh_w * 0.16).max(6.0);
                    for side in [-1.0f32, 1.0f32] {
                        let edge = add2(arm_mid, mul(arm_perp, side * half_a));
                        let delta = mul(arm_perp, -side * 0.038 * body_w * slim_s);
                        ops.push(WarpOp {
                            kind: PIXCAKE_OP_PUSH,
                            center: edge,
                            rx: (arm_len * 0.34).max(half_a * 1.15),
                            ry: (arm_len * 0.34).max(half_a * 1.15),
                            dx_or_strength: delta[0],
                            dy: delta[1],
                            protect_mask: PROTECT_EYES,
                        });
                    }
                }
            }
        }
        // Waist (skipped when `pregnant_protect` is ON; protects hip-resting wrists via Zone 2).
        if !pregnant_protect {
            push_pair(&mut ops, waist_mid, waist_half * 1.05, torso_h * 0.34, 0.085, slim_s, PROTECT_MOUTH);
        }
        // Hips (protects hip-resting wrists via Zone 2 and pregnant belly via Zone 1).
        push_pair(
            &mut ops,
            mid_hip,
            hip_w * 0.62,
            torso_h * 0.30,
            0.070,
            slim_s,
            PROTECT_MOUTH | if pregnant_protect { PROTECT_NOSE } else { PROTECT_NONE },
        );
        // Thighs & calves.
        if let (Some(lk), Some(rk)) = (valid_kp(13), valid_kp(14)) {
            let thigh_l = mul(add2(lh, lk), 0.5);
            let thigh_r = mul(add2(rh, rk), 0.5);
            let thigh_mid = mul(add2(thigh_l, thigh_r), 0.5);
            let thigh_half = (0.5 * len(sub(thigh_r, thigh_l))).max(hip_w * 0.36);
            let thigh_len = len(sub(thigh_mid, mid_hip)).max(torso_h * 0.35);
            push_pair(&mut ops, thigh_mid, thigh_half * 1.08, thigh_len * 0.55, 0.060, slim_s, PROTECT_NONE);
            if let (Some(la), Some(ra)) = (valid_kp(15), valid_kp(16)) {
                let calf_l = add2(lk, mul(sub(la, lk), 0.40));
                let calf_r = add2(rk, mul(sub(ra, rk), 0.40));
                let calf_mid = mul(add2(calf_l, calf_r), 0.5);
                let calf_half = (0.5 * len(sub(calf_r, calf_l))).max(hip_w * 0.28);
                let calf_len = len(sub(la, lk)).max(len(sub(ra, rk))).max(torso_h * 0.30);
                push_pair(&mut ops, calf_mid, calf_half * 1.06, calf_len * 0.42, 0.045, slim_s, PROTECT_EYES);
            }
        }
    }

    // 2. Dedicated waist slimming (`slim_waist`, 0..100) — automatically disabled by `pregnant_protect`.
    let waist_s = (p.slim_waist / 100.0).clamp(0.0, 1.0) * rel;
    if waist_s > 1e-4 && !pregnant_protect {
        push_pair(
            &mut ops,
            waist_mid,
            waist_half * 1.02,
            torso_h * 0.30,
            0.11,
            waist_s,
            PROTECT_EYES | PROTECT_MOUTH,
        );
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
                protect_mask: PROTECT_EYES | PROTECT_MOUTH,
            });
        }
    }

    // 4. Bone-aligned Thigh & Calf slimming (`thigh`, `calf`, 0..100) + smooth knee bridge.
    let thigh_s = (p.thigh / 100.0).clamp(0.0, 1.0) * rel;
    let calf_s = (p.calf / 100.0).clamp(0.0, 1.0) * rel;
    if thigh_s > 1e-4 {
        if let (Some(lk), Some(rk)) = (valid_kp(13), valid_kp(14)) {
            for (hip, knee) in [(lh, lk), (rh, rk)] {
                let seg = sub(knee, hip);
                let seg_len = len(seg).max(12.0);
                let leg_dir = [seg[0] / seg_len, seg[1] / seg_len];
                let leg_perp = [-leg_dir[1], leg_dir[0]];
                let mid = add2(hip, mul(seg, 0.46));
                let half_t = (hip_w * 0.28).max(8.0);
                for side in [-1.0f32, 1.0f32] {
                    let edge = add2(mid, mul(leg_perp, side * half_t));
                    let delta = mul(leg_perp, -side * 0.065 * body_w * thigh_s);
                    ops.push(WarpOp {
                        kind: PIXCAKE_OP_PUSH,
                        center: edge,
                        rx: (half_t * 1.25).max(seg_len * 0.22),
                        ry: seg_len * 0.46,
                        dx_or_strength: delta[0],
                        dy: delta[1],
                        protect_mask: PROTECT_EYES | PROTECT_MOUTH,
                    });
                }
            }
        }
    }
    if calf_s > 1e-4 {
        if let (Some(lk), Some(rk), Some(la), Some(ra)) = (valid_kp(13), valid_kp(14), valid_kp(15), valid_kp(16)) {
            for (knee, ankle) in [(lk, la), (rk, ra)] {
                let seg = sub(ankle, knee);
                let seg_len = len(seg).max(12.0);
                let leg_dir = [seg[0] / seg_len, seg[1] / seg_len];
                let leg_perp = [-leg_dir[1], leg_dir[0]];
                let mid = add2(knee, mul(seg, 0.40));
                let half_c = (hip_w * 0.21).max(7.0);
                for side in [-1.0f32, 1.0f32] {
                    let edge = add2(mid, mul(leg_perp, side * half_c));
                    let delta = mul(leg_perp, -side * 0.052 * body_w * calf_s);
                    ops.push(WarpOp {
                        kind: PIXCAKE_OP_PUSH,
                        center: edge,
                        rx: (half_c * 1.25).max(seg_len * 0.20),
                        ry: seg_len * 0.44,
                        dx_or_strength: delta[0],
                        dy: delta[1],
                        protect_mask: PROTECT_EYES,
                    });
                }
            }
        }
    }
    // Smooth knee continuity bridge when both thigh & calf slimming are active together.
    if thigh_s > 1e-4 && calf_s > 1e-4 {
        if let (Some(lk), Some(rk)) = (valid_kp(13), valid_kp(14)) {
            let bridge_s = 0.5 * (thigh_s + calf_s);
            let half_k = (hip_w * 0.22).max(7.0);
            for (hip, knee) in [(lh, lk), (rh, rk)] {
                let seg = sub(knee, hip);
                let seg_len = len(seg).max(12.0);
                let leg_dir = [seg[0] / seg_len, seg[1] / seg_len];
                let leg_perp = [-leg_dir[1], leg_dir[0]];
                for side in [-1.0f32, 1.0f32] {
                    let edge = add2(knee, mul(leg_perp, side * half_k));
                    let delta = mul(leg_perp, -side * 0.036 * body_w * bridge_s);
                    ops.push(WarpOp {
                        kind: PIXCAKE_OP_PUSH,
                        center: edge,
                        rx: half_k * 1.15,
                        ry: seg_len * 0.24,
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

    // 7. Neck length (`neck_len`, -100..100): calibrated gentle head lift + clavicle drop
    //    without over-distorting skull or collar contours.
    let nl_s = (p.neck_len / 100.0).clamp(-1.0, 1.0) * rel;
    if nl_s.abs() > 1e-4 {
        let shift = nl_s * 0.032 * torso_h;
        let up_d = mul(down, -shift);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: head_center,
            rx: body_w * 0.44,
            ry: neck_h * 0.78,
            dx_or_strength: up_d[0],
            dy: up_d[1],
            protect_mask: PROTECT_NONE,
        });
        let dn_d = mul(down, shift * 0.55);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: mid_sh,
            rx: sh_w * 0.58,
            ry: torso_h * 0.20,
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
        push_pair(&mut ops, neck_mid, neck_half * 1.08, neck_h * 0.42, 0.090, combined_neck, PROTECT_EYES);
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

    // 10. Extended Body Sculpting (Track B alignment):
    //     body_fluency, chest_enlarge, chest_lift, shoulder_width, waist_len,
    //     upper_body_len, long_legs_thigh, long_legs_calf.
    let bf_s = (p.body_fluency / 100.0).clamp(0.0, 1.0) * rel;
    if bf_s > 1e-4 {
        let rib_mid = add2(mid_sh, mul(spine, 0.35));
        push_pair(&mut ops, rib_mid, sh_w * 0.52, torso_h * 0.32, 0.042, bf_s, PROTECT_EYES);
        if !pregnant_protect {
            push_pair(&mut ops, waist_mid, waist_half * 1.04, torso_h * 0.30, 0.048, bf_s, PROTECT_EYES);
        }
        push_pair(&mut ops, mid_hip, hip_w * 0.62, torso_h * 0.28, 0.036, bf_s, PROTECT_EYES);
    }

    let ce_s = (p.chest_enlarge / 100.0).clamp(-1.0, 1.0) * rel;
    let cl_s = (p.chest_lift / 100.0).clamp(0.0, 1.0) * rel;
    if ce_s.abs() > 1e-4 || cl_s > 1e-4 {
        let chest_mid = add2(mid_sh, mul(spine, 0.30));
        for side in [-1.0f32, 1.0f32] {
            let chest_pt = add2(chest_mid, mul(right, side * sh_w * 0.24));
            if ce_s.abs() > 1e-4 {
                ops.push(WarpOp {
                    kind: PIXCAKE_OP_SCALE,
                    center: chest_pt,
                    rx: (sh_w * 0.28).max(10.0),
                    ry: (torso_h * 0.22).max(10.0),
                    dx_or_strength: ce_s * 0.14,
                    dy: 0.0,
                    protect_mask: PROTECT_EYES,
                });
            }
            if cl_s > 1e-4 {
                let lift = mul(down, -0.042 * torso_h * cl_s);
                ops.push(WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: chest_pt,
                    rx: (sh_w * 0.28).max(10.0),
                    ry: (torso_h * 0.20).max(10.0),
                    dx_or_strength: lift[0],
                    dy: lift[1],
                    protect_mask: PROTECT_EYES,
                });
            }
        }
    }

    let sw_w_s = (p.shoulder_width / 100.0).clamp(-1.0, 1.0) * rel;
    if sw_w_s.abs() > 1e-4 {
        for (sh_pt, sx) in [(ls, -1.0f32), (rs, 1.0f32)] {
            let delta = mul(right, sx * 0.068 * sh_w * sw_w_s);
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: sh_pt,
                rx: (sh_w * 0.30).max(10.0),
                ry: (torso_h * 0.22).max(10.0),
                dx_or_strength: delta[0],
                dy: delta[1],
                protect_mask: PROTECT_EYES,
            });
        }
    }

    let wl_s = (p.waist_len / 100.0).clamp(-1.0, 1.0) * rel;
    if wl_s.abs() > 1e-4 {
        let delta = mul(down, 0.045 * torso_h * wl_s);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: mid_hip,
            rx: (body_w * 0.78).max(16.0),
            ry: (torso_h * 0.36).max(16.0),
            dx_or_strength: delta[0],
            dy: delta[1],
            protect_mask: PROTECT_EYES,
        });
    }

    let ubl_s = (p.upper_body_len / 100.0).clamp(-1.0, 1.0) * rel;
    if ubl_s.abs() > 1e-4 {
        let delta_up = mul(down, -0.040 * torso_h * ubl_s);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: mid_sh,
            rx: (body_w * 0.78).max(16.0),
            ry: (torso_h * 0.34).max(16.0),
            dx_or_strength: delta_up[0],
            dy: delta_up[1],
            protect_mask: PROTECT_NONE,
        });
    }

    let llt_s = (p.long_legs_thigh / 100.0).clamp(-1.0, 1.0) * rel;
    if llt_s.abs() > 1e-4 {
        if let (Some(lk), Some(rk)) = (valid_kp(13), valid_kp(14)) {
            let knee_mid = mul(add2(lk, rk), 0.5);
            let thigh_len = len(sub(knee_mid, mid_hip)).max(torso_h * 0.35);
            let delta = mul(down, 0.055 * thigh_len * llt_s);
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: knee_mid,
                rx: (body_w * 0.85).max(18.0),
                ry: (thigh_len * 0.55).max(16.0),
                dx_or_strength: delta[0],
                dy: delta[1],
                protect_mask: PROTECT_EYES,
            });
        }
    }

    let llc_s = (p.long_legs_calf / 100.0).clamp(-1.0, 1.0) * rel;
    if llc_s.abs() > 1e-4 {
        if let (Some(lk), Some(rk), Some(la), Some(ra)) = (valid_kp(13), valid_kp(14), valid_kp(15), valid_kp(16)) {
            let knee_mid = mul(add2(lk, rk), 0.5);
            let ankle_mid = mul(add2(la, ra), 0.5);
            let calf_len = len(sub(ankle_mid, knee_mid)).max(torso_h * 0.30);
            let delta = mul(down, 0.055 * calf_len * llc_s);
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: ankle_mid,
                rx: (body_w * 0.85).max(18.0),
                ry: (calf_len * 0.55).max(16.0),
                dx_or_strength: delta[0],
                dy: delta[1],
                protect_mask: PROTECT_EYES,
            });
        }
    }

    if ops.is_empty() {
        return Vec::new();
    }

    // Zone 0 (PROTECT_EYES bit): protect head/face during neck/shoulder/torso pulls without
    // overlapping the mid-neck region (keeps `slim_neck` responsive while guarding chin & jaw).
    let head_zone = valid_kp(0)
        .map(|nose| {
            let hz_center = add2(nose, mul(down, -0.08 * neck_h));
            [hz_center[0], hz_center[1], body_w * 0.34, (neck_h * 0.62).min(body_w * 0.30)]
        })
        .unwrap_or([0.0; 4]);
    // Zone 1 (PROTECT_NOSE bit): pregnant belly protection ellipse when `pregnant_protect` is ON.
    let belly_zone = if pregnant_protect {
        [waist_mid[0], waist_mid[1], waist_half * 1.15, torso_h * 0.36]
    } else {
        [0.0; 4]
    };

    // Zone 2 (PROTECT_MOUTH bit): protect hip-resting wrists/hands (`LWrist=9`, `RWrist=10`)
    // when detected close to waist/hip contour so waist/hip slimming never bends hands.
    let wrist_zone = [valid_kp(9), valid_kp(10)]
        .into_iter()
        .flatten()
        .find(|&w| {
            let d_waist = len(sub(w, waist_mid));
            let d_hip = len(sub(w, mid_hip));
            d_waist.min(d_hip) < body_w * 0.95
        })
        .map(|w| [w[0], w[1], (body_w * 0.16).max(10.0), (body_w * 0.16).max(10.0)])
        .unwrap_or([0.0; 4]);

    ops.chunks(PIXCAKE_MAX_OPS)
        .map(|chunk| {
            encode_pixcake_ops_table(
                chunk,
                right,
                [head_zone, belly_zone, wrist_zone],
                source_width,
                source_height,
            )
        })
        .collect()
}

/// Computes the pregnant-belly protection ellipse `[cx, cy, rx, ry]` in source pixels
/// matching Zone 1 in [`build_body_geometry_tables`] so neural `body_slim_flow` honors
/// `pregnant_protect` identically to analytic body sculpting.
pub(crate) fn compute_pregnant_belly_ellipse(pose: &crate::pose::PoseInstance) -> Option<[f32; 4]> {
    let rel = pose.reliability.clamp(0.0, 1.0);
    if rel <= 1e-4 {
        return None;
    }
    let kp = &pose.keypoints;
    let valid_kp = |idx: usize| -> Option<[f32; 2]> {
        let k = kp[idx];
        (k[2] > 0.20 && k[0].is_finite() && k[1].is_finite()).then_some([k[0], k[1]])
    };
    let (ls, rs, lh, rh) = (valid_kp(5)?, valid_kp(6)?, valid_kp(11)?, valid_kp(12)?);
    let mid_sh = mul(add2(ls, rs), 0.5);
    let mid_hip = mul(add2(lh, rh), 0.5);
    let spine = sub(mid_hip, mid_sh);
    let torso_h = len(spine);
    let sh_w = len(sub(rs, ls));
    let hip_w = len(sub(rh, lh));
    if !torso_h.is_finite() || torso_h < 8.0 || !sh_w.is_finite() || !hip_w.is_finite() {
        return None;
    }
    let waist_mid = add2(mid_sh, mul(spine, 0.62));
    let waist_half = 0.5 * (sh_w * 0.42 + hip_w * 0.58);
    let rx = (waist_half * 1.15).max(8.0);
    let ry = (torso_h * 0.36).max(8.0);
    Some([waist_mid[0], waist_mid[1], rx, ry])
}

/// Pose-anchored C1 cubic-spline vertical elongation (`long_legs` and `body_height`),
/// dynamically anchored to detected COCO-17 hip/shoulder/ankle keypoints so waist, skirt,
/// head, and ground are never mis-stretched by a hardcoded `[0.48, 0.92]` band.
#[derive(Clone, Copy, Debug)]
pub struct PoseVerticalStretch {
    /// `(org_min, org_max, k)` in normalized `[0, 1]` Y for `long_legs` (`mid_hip -> ankle`).
    pub legs_band: Option<(f32, f32, f32)>,
    /// `(org_min, org_max, k)` in normalized `[0, 1]` Y for `body_height` (`mid_torso -> ankle`).
    pub height_band: Option<(f32, f32, f32)>,
}

/// Smooth C1 cubic vertical stretch mapping normalized output Y `v_norm` to source Y.
/// Positive `k` elongates `[org_min, org_max]` in output while keeping `mapped(0)=0`, `mapped(1)=1`.
#[inline]
pub fn eval_cubic_vertical_stretch_norm(v_norm: f32, org_min: f32, org_max: f32, k: f32) -> f32 {
    if k.abs() <= 1e-4 {
        return v_norm;
    }
    let org_min = org_min.clamp(0.10, 0.80);
    let org_max = org_max.clamp(org_min + 0.12, 0.97);
    let span = org_max - org_min;
    // Proportional shift calibrated to match legacy `[0.48, 0.92]` amplitude (`0.045/0.44 ≈ 0.102`, `0.030/0.44 ≈ 0.068`).
    let d_min = (0.102 * span * k).clamp(-0.35 * org_min, 0.32 * span);
    let d_max = (0.068 * span * k).clamp(-0.35 * (1.0 - org_max), 0.32 * span);
    let res_min = (org_min + d_min).clamp(0.02, 0.92);
    let res_max = (org_max - d_max).clamp(res_min + 0.08, 0.98);
    const STRETCH_FACTOR: f32 = 0.65;
    let len_inv = (res_max - res_min) / span;
    let start_inv = res_min / org_min;
    let end_inv = (1.0 - res_max) / (1.0 - org_max);
    let more_val = (end_inv - len_inv) - 0.25 * (len_inv - start_inv);
    let less_val = (len_inv - start_inv) - 0.25 * more_val;
    let ref_more = more_val;
    let ref_less = (STRETCH_FACTOR * 0.5 * less_val) / org_max;
    let get_cubic = |x_t: f32| (x_t * x_t - 1.0) * x_t;
    if v_norm < org_min {
        let ratio_less = v_norm / org_min;
        ratio_less * res_min
            + (org_min * org_min / STRETCH_FACTOR) * get_cubic(ratio_less) * ref_less
    } else if v_norm > org_max {
        let pad_val = 1.0 - org_max;
        let ratio_more = (v_norm - org_max) / pad_val;
        let inv_more = 1.0 - ratio_more;
        inv_more * res_max
            + ratio_more
            + (pad_val * pad_val / STRETCH_FACTOR) * get_cubic(inv_more) * ref_more
    } else {
        let ratio_mid = (v_norm - org_min) / span;
        let inv_mid = 1.0 - ratio_mid;
        inv_mid * res_min
            + ratio_mid * res_max
            + (span * span / STRETCH_FACTOR)
                * (get_cubic(inv_mid) * ref_less + get_cubic(ratio_mid) * ref_more)
    }
    .clamp(0.0, 1.0)
}

impl PoseVerticalStretch {
    #[inline]
    pub fn map_y(&self, sy: f32, sh: f32) -> f32 {
        if sh <= 1.0 {
            return sy;
        }
        let v0 = ((sy + 0.5) / sh).clamp(0.0, 1.0);
        let mut v = v0;
        if let Some((a, b, k)) = self.legs_band {
            v = eval_cubic_vertical_stretch_norm(v, a, b, k);
        }
        if let Some((a, b, k)) = self.height_band {
            v = eval_cubic_vertical_stretch_norm(v, a, b, k);
        }
        sy + (v - v0) * sh
    }
}

/// Derive a pose-anchored vertical stretch band from detected COCO-17 skeletons.
/// Returns `None` if neither `long_legs` nor `body_height` is active or no valid lower-body pose is detected.
pub fn compute_pose_vertical_stretch(
    poses: &[crate::pose::PoseInstance],
    p: &LiquifyParams,
    active_face: Option<usize>,
    source_height: u32,
) -> Option<PoseVerticalStretch> {
    let legs_raw = (p.long_legs / 100.0).clamp(-1.0, 1.0);
    let height_raw = (p.body_height / 100.0).clamp(-1.0, 1.0);
    if (legs_raw.abs() <= 1e-4 && height_raw.abs() <= 1e-4) || source_height < 16 || poses.is_empty()
    {
        return None;
    }
    let sh = source_height as f32;
    let mut hip_y_acc = 0.0f32;
    let mut torso_y_acc = 0.0f32;
    let mut ankle_y_acc = 0.0f32;
    let mut weight_acc = 0.0f32;

    for pose in poses {
        if active_face.is_some_and(|sel| pose.face_index != Some(sel)) {
            continue;
        }
        let rel = pose.reliability.clamp(0.0, 1.0);
        if rel < 0.15 {
            continue;
        }
        let kp = &pose.keypoints;
        let valid_y = |idx: usize| -> Option<f32> {
            let k = kp[idx];
            (k[2] > 0.20 && k[1].is_finite()).then_some(k[1])
        };
        let hip_y = match (valid_y(11), valid_y(12)) {
            (Some(a), Some(b)) => 0.5 * (a + b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => continue,
        };
        let knee_y = match (valid_y(13), valid_y(14)) {
            (Some(a), Some(b)) => Some(0.5 * (a + b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let ankle_y = match (valid_y(15), valid_y(16)) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => knee_y.and_then(|ky| {
                let thigh = ky - hip_y;
                (thigh > 0.06 * sh).then_some((hip_y + thigh * 1.90).min(0.96 * sh))
            }),
        };
        let Some(ankle_y) = ankle_y else {
            continue;
        };
        if ankle_y - hip_y < 0.10 * sh {
            continue;
        }
        let sh_y = match (valid_y(5), valid_y(6)) {
            (Some(a), Some(b)) => Some(0.5 * (a + b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let torso_y = sh_y
            .filter(|&sy| hip_y - sy > 0.05 * sh)
            .map_or(hip_y, |sy| 0.35 * sy + 0.65 * hip_y);

        hip_y_acc += hip_y * rel;
        torso_y_acc += torso_y * rel;
        ankle_y_acc += ankle_y * rel;
        weight_acc += rel;
    }

    if weight_acc <= 1e-4 {
        return None;
    }
    let avg_rel = (weight_acc / (poses.len() as f32).max(1.0)).clamp(0.45, 1.0);
    let hip_n = (hip_y_acc / weight_acc / sh).clamp(0.18, 0.78);
    let torso_n = (torso_y_acc / weight_acc / sh).clamp(0.14, 0.72);
    let ankle_n = (ankle_y_acc / weight_acc / sh).clamp((hip_n + 0.14).min(0.96), 0.96);

    let legs_band = (legs_raw.abs() > 1e-4 && ankle_n - hip_n >= 0.12)
        .then_some((hip_n, ankle_n, legs_raw * avg_rel));
    let height_band = (height_raw.abs() > 1e-4 && ankle_n - torso_n >= 0.14)
        .then_some((torso_n, ankle_n, height_raw * 0.68 * avg_rel));

    if legs_band.is_none() && height_band.is_none() {
        None
    } else {
        Some(PoseVerticalStretch {
            legs_band,
            height_band,
        })
    }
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

