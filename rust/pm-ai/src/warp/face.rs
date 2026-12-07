use super::*;

/// Collect Mode B (`EyeRefine_Liquid` / `Local_Warp`) analytic ops for overall scale
/// (`face_small`) and inner organs (`nose`, `mouth`, `eye`). Contour reshaping
/// (`face_slim`, `v_face`, `chin_len`, `chin_sharp`) runs via Rigid MLS Mode A
/// (`collect_mls_contour_pairs`) so cheeks slim smoothly without pinch craters.
fn collect_pixcake_ops(face: &Face, frame: &FaceFrame, p: &LiquifyParams) -> Vec<WarpOp> {
    let lm = &face.landmarks;
    let ex = frame.ex;
    let ey = frame.ey;
    let iod = frame.iod;
    let bw = frame.bw;
    let fh = frame.fh;
    let yaw_l = frame.yaw_l;
    let yaw_r = frame.yaw_r;
    let yaw_mid = frame.yaw_mid;
    let eye_mid = mul(add2(frame.le, frame.re), 0.5);

    let l_hw = (0.5 * len(sub(lm[39], lm[35]))).max(0.16 * iod);
    let r_hw = (0.5 * len(sub(lm[93], lm[89]))).max(0.16 * iod);
    let l_eh = (0.5 * dot(sub(lm[33], lm[40]), ey).abs()).max(0.06 * iod);
    let r_eh = (0.5 * dot(sub(lm[87], lm[94]), ey).abs()).max(0.06 * iod);
    let l_brow_top = mean_pts(lm, &[44, 45]);
    let r_brow_top = mean_pts(lm, &[98, 99]);
    let l_brow_gap = dot(sub(lm[40], l_brow_top), ey).max(0.10 * iod);
    let r_brow_gap = dot(sub(lm[94], r_brow_top), ey).max(0.10 * iod);
    let l_eye_brow_gap = dot(sub(frame.le, l_brow_top), ey).max(0.5 * l_hw);
    let r_eye_brow_gap = dot(sub(frame.re, r_brow_top), ey).max(0.5 * r_hw);
    let upper_lip_center = mean_pts(lm, &[63, 71, 67]);
    let nose_lip_gap = dot(sub(upper_lip_center, lm[86]), ey).max(0.18 * frame.nose_h);

    let mut ops = Vec::with_capacity(24);

    let push_op = |ops: &mut Vec<WarpOp>, op: WarpOp| {
        ops.push(op);
    };

    // `face_small` is handled natively by `SmallFaceField` (24-sector closed-contour
    // conformal similarity scale with semantic background/hand/collar protection) in
    // `dense.rs`.

    // 2. Nose size & alar slimming (`nose_size`), with proportional bridge taper.
    let nose_t = (p.nose_size / 100.0).clamp(-1.0, 1.0);
    if nose_t.abs() > 1e-4 {
        let protect = PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH;
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.nose_center,
                rx: 0.92 * frame.nose_w,
                ry: (0.62 * frame.nose_h).min(1.15 * nose_lip_gap),
                dx_or_strength: nose_t * 0.11 * yaw_mid,
                dy: 0.0,
                protect_mask: protect,
            },
        );
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: lm[74],
                rx: 0.65 * frame.nose_w,
                ry: 0.50 * frame.nose_h,
                dx_or_strength: nose_t * 0.045 * yaw_mid,
                dy: 0.0,
                protect_mask: PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_EYES,
            },
        );
        let alar_shift_l = -nose_t * 0.075 * frame.nose_w * yaw_l;
        let alar_shift_r = -nose_t * 0.075 * frame.nose_w * yaw_r;
        let dl = mul(ex, alar_shift_l);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: lm[77],
                rx: 0.65 * frame.nose_w,
                ry: 0.48 * frame.nose_w,
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: protect,
            },
        );
        let dr = mul(ex, -alar_shift_r);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: lm[83],
                rx: 0.65 * frame.nose_w,
                ry: 0.48 * frame.nose_w,
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: protect,
            },
        );
    }

    // 7. Mouth size & width (`mouth_size`, `mouth_width`) with semantic teeth & head lock.
    let hw_m = frame.mouth_half_w;
    let hh_m = frame.mouth_half_h;
    let m_size_t = (p.mouth_size / 100.0).clamp(-1.0, 1.0);
    if m_size_t.abs() > 1e-4 {
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.mouth_center,
                rx: 1.85 * hw_m,
                ry: (2.60 * hh_m).max(0.95 * hw_m),
                dx_or_strength: m_size_t * 0.19 * yaw_mid,
                dy: 0.0,
                protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD,
            },
        );
    }
    let m_width_t = (p.mouth_width / 100.0).clamp(-1.0, 1.0);
    if m_width_t.abs() > 1e-4 {
        let shift_l = m_width_t * 0.17 * hw_m * yaw_l;
        let shift_r = m_width_t * 0.17 * hw_m * yaw_r;
        let rx_m = 0.85 * hw_m;
        let ry_m = (1.60 * hh_m).max(0.62 * hw_m);
        let protect_m = PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;
        let dl = mul(ex, -shift_l);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: add2(lm[52], mul(ex, -0.14 * hw_m)),
                rx: rx_m,
                ry: ry_m,
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: protect_m,
            },
        );
        let dr = mul(ex, shift_r);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: add2(lm[61], mul(ex, 0.14 * hw_m)),
                rx: rx_m,
                ry: ry_m,
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: protect_m,
            },
        );
    }

    // 8. Eye distance (`eye_dist`): calibrated brow-cleared horizontal shift with yaw taper.
    let ed_t = (p.eye_dist / 100.0).clamp(-1.0, 1.0);
    if ed_t.abs() > 1e-4 {
        let dl = mul(ex, -ed_t * 0.038 * iod * yaw_l);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: frame.le,
                rx: 0.44 * iod,
                ry: (0.34 * iod).min(0.95 * l_eye_brow_gap),
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
            },
        );
        let dr = mul(ex, ed_t * 0.038 * iod * yaw_r);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: frame.re,
                rx: 0.44 * iod,
                ry: (0.34 * iod).min(0.95 * r_eye_brow_gap),
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
            },
        );
    }

    // Helpers for bilateral left/right independent controls (`master + side`).
    let lr_signed = |master: f32, left: f32, right: f32| -> (f32, f32) {
        (
            ((master + left) / 100.0).clamp(-1.0, 1.0),
            ((master + right) / 100.0).clamp(-1.0, 1.0),
        )
    };
    let lr_pos = |master: f32, left: f32, right: f32| -> (f32, f32) {
        (
            ((master + left) / 100.0).clamp(0.0, 1.0),
            ((master + right) / 100.0).clamp(0.0, 1.0),
        )
    };

    // 9. Eye enlargement (`eye_size` + left/right split) centered on eye midpoints with per-side yaw taper.
    let (es_l, es_r) = lr_signed(p.eye_size, p.eye_size_left, p.eye_size_right);
    if es_l.abs() > 1e-4 {
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.le,
                rx: (1.50 * l_hw).clamp(0.24 * iod, 0.44 * iod),
                ry: (1.18 * l_hw).min(1.02 * l_eye_brow_gap).clamp(0.18 * iod, 0.36 * iod),
                dx_or_strength: es_l * 0.16 * yaw_l,
                dy: 0.0,
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
            },
        );
    }
    if es_r.abs() > 1e-4 {
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.re,
                rx: (1.50 * r_hw).clamp(0.24 * iod, 0.44 * iod),
                ry: (1.18 * r_hw).min(1.02 * r_eye_brow_gap).clamp(0.18 * iod, 0.36 * iod),
                dx_or_strength: es_r * 0.16 * yaw_r,
                dy: 0.0,
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
            },
        );
    }

    // 10. Extended Eye Geometry: width, height (iris-preserving), rigid tilt, corners, lower lid (with L/R splits).
    let gap_radix_l = dot(sub(lm[72], lm[39]), ex).max(0.08 * iod);
    let gap_radix_r = dot(sub(lm[89], lm[72]), ex).max(0.08 * iod);
    let (ew_l, ew_r) = lr_signed(p.eye_width, p.eye_width_left, p.eye_width_right);
    if ew_l.abs() > 1e-4 || ew_r.abs() > 1e-4 {
        let sh_l_out = ew_l * 0.14 * l_hw * yaw_l;
        let sh_l_in = (ew_l * 0.077 * l_hw * yaw_l).clamp(-0.45 * gap_radix_l, 0.45 * gap_radix_l);
        let sh_r_in = (ew_r * 0.077 * r_hw * yaw_r).clamp(-0.45 * gap_radix_r, 0.45 * gap_radix_r);
        let sh_r_out = ew_r * 0.14 * r_hw * yaw_r;
        for (active, pt, dir, hw) in [
            (ew_l.abs() > 1e-4, lm[35], mul(ex, -sh_l_out), l_hw),
            (ew_l.abs() > 1e-4, lm[39], mul(ex, sh_l_in), l_hw),
            (ew_r.abs() > 1e-4, lm[89], mul(ex, -sh_r_in), r_hw),
            (ew_r.abs() > 1e-4, lm[93], mul(ex, sh_r_out), r_hw),
        ] {
            if !active {
                continue;
            }
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: 0.90 * hw,
                    ry: 0.80 * hw,
                    dx_or_strength: dir[0],
                    dy: dir[1],
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
                },
            );
        }
    }
    let (eh_l, eh_r) = lr_signed(p.eye_height, p.eye_height_left, p.eye_height_right);
    if eh_l.abs() > 1e-4 || eh_r.abs() > 1e-4 {
        for (eh_t, up_pt, dn_pt, pupil, hw, eh, bgap, yaw) in [
            (eh_l, lm[40], lm[33], lm[38], l_hw, l_eh, l_brow_gap, yaw_l),
            (eh_r, lm[94], lm[87], lm[88], r_hw, r_eh, r_brow_gap, yaw_r),
        ] {
            if eh_t.abs() <= 1e-4 {
                continue;
            }
            let sh = eh_t * (0.38 * eh).min(0.032 * iod) * yaw;
            let ry_up = (0.55 * bgap).clamp(0.07 * iod, 0.14 * iod);
            let ry_dn = (0.95 * eh).clamp(0.08 * iod, 0.13 * iod);
            let c_up = sub(up_pt, mul(ey, 0.35 * eh));
            let c_dn = add2(dn_pt, mul(ey, 0.35 * eh));
            let d_up = mul(ey, -sh);
            let d_dn = mul(ey, sh);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: c_up,
                    rx: 0.92 * hw,
                    ry: ry_up,
                    dx_or_strength: d_up[0],
                    dy: d_up[1],
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
                },
            );
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: c_dn,
                    rx: 0.92 * hw,
                    ry: ry_dn,
                    dx_or_strength: d_dn[0],
                    dy: d_dn[1],
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
                },
            );
            // Iris aspect-ratio counter-damping keeps the circular iris round while opening lids.
            let iris_r = (0.34 * hw).clamp(0.07 * iod, 0.14 * iod);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_ANISO_SCALE,
                    center: pupil,
                    rx: iris_r,
                    ry: iris_r,
                    dx_or_strength: 0.0,
                    dy: -0.35 * eh_t * 0.16 * yaw,
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
                },
            );
        }
    }
    let (et_l, et_r) = lr_signed(p.eye_tilt, p.eye_tilt_left, p.eye_tilt_right);
    if et_l.abs() > 1e-4 || et_r.abs() > 1e-4 {
        // Rigid local rotation (`OP_ROTATE`): +theta lifts left side (-ex) and drops right (+ex).
        // Viewer-left outer corner is -ex -> +theta lifts outer corner; viewer-right outer is +ex -> -theta.
        for (et_t, center, hw, bgap, theta) in [
            (et_l, frame.le, l_hw, l_eye_brow_gap, et_l * 0.068 * yaw_l),
            (et_r, frame.re, r_hw, r_eye_brow_gap, -et_r * 0.068 * yaw_r),
        ] {
            if et_t.abs() <= 1e-4 {
                continue;
            }
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_ROTATE,
                    center,
                    rx: (1.55 * hw).clamp(0.26 * iod, 0.44 * iod),
                    ry: (1.15 * hw).min(0.95 * bgap).clamp(0.20 * iod, 0.34 * iod),
                    dx_or_strength: theta,
                    dy: 0.0,
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
                },
            );
        }
    }
    let (eci_l, eci_r) = lr_pos(p.eye_corner_in, p.eye_corner_in_left, p.eye_corner_in_right);
    if eci_l > 1e-4 || eci_r > 1e-4 {
        for (eci_t, pt, sx, gap, yaw) in [
            (eci_l, lm[39], 1.0f32, gap_radix_l, yaw_l),
            (eci_r, lm[89], -1.0f32, gap_radix_r, yaw_r),
        ] {
            if eci_t <= 1e-4 {
                continue;
            }
            let sh = (eci_t * 0.028 * iod * yaw).min(0.35 * gap);
            let d = add2(mul(ex, sx * sh), mul(ey, 0.18 * sh));
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: (0.15 * iod).min(0.85 * gap),
                    ry: 0.14 * iod,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
                },
            );
        }
    }
    let (eco_l, eco_r) = lr_pos(p.eye_corner_out, p.eye_corner_out_left, p.eye_corner_out_right);
    if eco_l > 1e-4 || eco_r > 1e-4 {
        for (eco_t, pt, sx, yaw) in [
            (eco_l, lm[35], -1.0f32, yaw_l),
            (eco_r, lm[93], 1.0f32, yaw_r),
        ] {
            if eco_t <= 1e-4 {
                continue;
            }
            let sh = eco_t * 0.034 * iod * yaw;
            let d = mul(ex, sx * sh);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: 0.20 * iod,
                    ry: 0.16 * iod,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
                },
            );
        }
    }
    let (eld_l, eld_r) = lr_pos(p.eye_lid_down, p.eye_lid_down_left, p.eye_lid_down_right);
    if eld_l > 1e-4 || eld_r > 1e-4 {
        let l_out_lid = add2(mul(add2(lm[33], lm[35]), 0.5), mul(ey, 0.25 * l_eh));
        let r_out_lid = add2(mul(add2(lm[87], lm[93]), 0.5), mul(ey, 0.25 * r_eh));
        for (eld_t, pt, yaw) in [(eld_l, l_out_lid, yaw_l), (eld_r, r_out_lid, yaw_r)] {
            if eld_t <= 1e-4 {
                continue;
            }
            let d = mul(ey, eld_t * 0.032 * iod * yaw);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: 0.20 * iod,
                    ry: 0.12 * iod,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
                },
            );
        }
    }

    // 11. Extended Nose Geometry: length, tip size, alar wing width, bridge width, nasal root.
    let nl_t = (p.nose_len / 100.0).clamp(-1.0, 1.0);
    if nl_t.abs() > 1e-4 {
        let d = mul(ey, nl_t * 0.055 * frame.nose_h * yaw_mid);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: lm[86],
                rx: 0.80 * frame.nose_w,
                ry: (0.72 * frame.nose_h).min(0.78 * nose_lip_gap),
                dx_or_strength: d[0],
                dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH,
            },
        );
    }
    let nt_t = (p.nose_tip / 100.0).clamp(-1.0, 1.0);
    if nt_t.abs() > 1e-4 {
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: lm[86],
                rx: 0.60 * frame.nose_w,
                ry: (0.52 * frame.nose_w).min(0.85 * nose_lip_gap),
                dx_or_strength: nt_t * 0.16 * yaw_mid,
                dy: 0.0,
                protect_mask: PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH,
            },
        );
    }
    let nw_t = (p.nose_wing / 100.0).clamp(-1.0, 1.0);
    if nw_t.abs() > 1e-4 {
        for (pt, sx, yaw) in [(lm[77], -1.0f32, yaw_l), (lm[83], 1.0f32, yaw_r)] {
            let sh = nw_t * 0.078 * frame.nose_w * yaw;
            let d = mul(ex, sx * sh);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: 0.60 * frame.nose_w,
                    ry: 0.48 * frame.nose_w,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH,
                },
            );
        }
    }
    let nb_t = (p.nose_bridge / 100.0).clamp(-1.0, 1.0);
    if nb_t.abs() > 1e-4 {
        let bridge_mid = mul(add2(lm[73], lm[74]), 0.5);
        let half_b = 0.28 * frame.nose_w;
        for (sx, yaw) in [(-1.0f32, yaw_l), (1.0f32, yaw_r)] {
            let pt = add2(bridge_mid, mul(ex, sx * half_b));
            let sh = nb_t * 0.080 * frame.nose_w * yaw;
            let d = mul(ex, sx * sh);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: 0.44 * frame.nose_w,
                    ry: 0.52 * frame.nose_h,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_EYES,
                },
            );
        }
    }
    let nr_t = (p.nose_root / 100.0).clamp(-1.0, 1.0);
    if nr_t.abs() > 1e-4 {
        // Positive `nose_root` narrows the nasal radix strictly inside the clearance between
        // `lm[72]` and inner eye corners `lm[39]`/`lm[89]`, reinforced by `PROTECT_SEM_EYES`.
        for (sx, gap, yaw) in [(-1.0f32, gap_radix_l, yaw_l), (1.0f32, gap_radix_r, yaw_r)] {
            let rx = (0.48 * gap).min(0.22 * frame.nose_w).max(0.06 * iod);
            let sh = (-nr_t * 0.16 * gap * yaw).clamp(-0.30 * rx, 0.30 * rx);
            let pt = add2(lm[72], mul(ex, sx * 0.32 * gap));
            let d = mul(ex, sx * sh);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx,
                    ry: 0.30 * frame.nose_h,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: PROTECT_MOUTH | PROTECT_SEM_EYES,
                },
            );
        }
    }

    // 12. Extended Mouth & Expression: vertical pos (3-station uniform), lip plump, teeth-safe smile.
    let mouth_nose_gap = dot(sub(frame.mouth_center, lm[80]), ey).max(0.55 * hw_m);
    let mouth_chin_gap = dot(sub(lm[0], frame.mouth_center), ey).max(0.55 * hw_m);
    let mouth_apron_ry = (0.85 * mouth_nose_gap.min(mouth_chin_gap)).clamp(0.55 * hw_m, 1.35 * hw_m);
    let mp_t = (p.mouth_pos / 100.0).clamp(-1.0, 1.0);
    if mp_t.abs() > 1e-4 {
        // 3-station horizontal chain translates lips + teeth cohesively without frown bowing.
        let base_dy = -mp_t * 0.032 * fh * yaw_mid;
        for (pt, w) in [
            (lm[52], 0.85 * yaw_l),
            (frame.mouth_center, 1.0),
            (lm[61], 0.85 * yaw_r),
        ] {
            let d = mul(ey, base_dy * w);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: 1.10 * hw_m,
                    ry: mouth_apron_ry,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_HEAD,
                },
            );
        }
    }
    let ul_t = (p.upper_lip / 100.0).clamp(-1.0, 1.0);
    if ul_t.abs() > 1e-4 {
        let d = mul(ey, -ul_t * 0.34 * hh_m * yaw_mid);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: upper_lip_center,
                rx: 1.05 * hw_m,
                ry: (1.55 * hh_m).max(0.45 * hw_m),
                dx_or_strength: d[0],
                dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH,
            },
        );
    }
    let ll_t = (p.lower_lip / 100.0).clamp(-1.0, 1.0);
    if ll_t.abs() > 1e-4 {
        let d = mul(ey, ll_t * 0.38 * hh_m * yaw_mid);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: lm[53],
                rx: 1.05 * hw_m,
                ry: (2.10 * hh_m).max(0.55 * hw_m),
                dx_or_strength: d[0],
                dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD,
            },
        );
    }
    let sm_t = (p.smile / 100.0).clamp(0.0, 1.0);
    if sm_t > 1e-4 {
        // Outward-shifted commissure lifts locked away from exposed dental arch (`PROTECT_SEM_TEETH`),
        // paired with a gentle zygomatic cheek-apple follow to avoid a pinched corner hook.
        let protect_sm = PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;
        let protect_cheek =
            PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;
        for (corner, sx, yaw) in [(lm[52], -1.0f32, yaw_l), (lm[61], 1.0f32, yaw_r)] {
            let lift = sm_t * 0.105 * hw_m * yaw;
            let out = sm_t * 0.048 * hw_m * yaw;
            let c_corner = add2(corner, mul(ex, sx * 0.14 * hw_m));
            let d = add2(mul(ex, sx * out), mul(ey, -lift));
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: c_corner,
                    rx: 0.62 * hw_m,
                    ry: (1.35 * hh_m).max(0.46 * hw_m),
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: protect_sm,
                },
            );
            let c_cheek = add2(
                corner,
                add2(mul(ex, sx * 0.45 * hw_m), mul(ey, -0.38 * hw_m)),
            );
            let d_cheek = add2(mul(ex, sx * 0.22 * out), mul(ey, -0.32 * lift));
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: c_cheek,
                    rx: 0.85 * hw_m,
                    ry: 0.75 * hw_m,
                    dx_or_strength: d_cheek[0],
                    dy: d_cheek[1],
                    protect_mask: protect_cheek,
                },
            );
        }
    }

    // 13. Eyebrow Geometry: cohesive multi-station height/dist, anisotropic thickness,
    //     semantically accurate head (`brow_len`) & tangent tail (`brow_tail`), rigid tilt.
    let l_brow_mid = mean_pts(lm, &[45, 49]);
    let r_brow_mid = mean_pts(lm, &[99, 104]);
    let protect_brow = PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_EYES | PROTECT_SEM_HEAD;

    let (bh_l, bh_r) = lr_signed(p.brow_height, p.brow_height_left, p.brow_height_right);
    if bh_l.abs() > 1e-4 || bh_r.abs() > 1e-4 {
        for (bh_t, stations, yaw) in [
            (bh_l, [(lm[46], 0.85f32), (l_brow_mid, 1.0), (lm[43], 0.90)], yaw_l),
            (bh_r, [(lm[97], 0.85f32), (r_brow_mid, 1.0), (lm[101], 0.90)], yaw_r),
        ] {
            if bh_t.abs() <= 1e-4 {
                continue;
            }
            for (pt, w) in stations {
                let d = mul(ey, -bh_t * 0.052 * iod * yaw * w);
                push_op(
                    &mut ops,
                    WarpOp {
                        kind: PIXCAKE_OP_PUSH,
                        center: pt,
                        rx: 0.28 * iod,
                        ry: 0.32 * iod,
                        dx_or_strength: d[0],
                        dy: d[1],
                        protect_mask: protect_brow,
                    },
                );
            }
        }
    }
    let (bth_l, bth_r) = lr_signed(p.brow_thick, p.brow_thick_left, p.brow_thick_right);
    if bth_l.abs() > 1e-4 || bth_r.abs() > 1e-4 {
        let l_hm = mul(add2(lm[46], l_brow_mid), 0.5);
        let l_mt = mul(add2(l_brow_mid, lm[43]), 0.5);
        let r_hm = mul(add2(lm[97], r_brow_mid), 0.5);
        let r_mt = mul(add2(r_brow_mid, lm[101]), 0.5);
        for (bth_t, pt, yaw) in [
            (bth_l, l_hm, yaw_l),
            (bth_l, l_mt, yaw_l),
            (bth_r, r_hm, yaw_r),
            (bth_r, r_mt, yaw_r),
        ] {
            if bth_t.abs() <= 1e-4 {
                continue;
            }
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_ANISO_SCALE,
                    center: pt,
                    rx: 0.30 * iod,
                    ry: 0.19 * iod,
                    dx_or_strength: 0.0,
                    dy: bth_t * 0.42 * yaw,
                    protect_mask: protect_brow,
                },
            );
        }
    }
    let (bl_l, bl_r) = lr_signed(p.brow_len, p.brow_len_left, p.brow_len_right);
    if bl_l.abs() > 1e-4 || bl_r.abs() > 1e-4 {
        // `brow_len` adjusts inner brow head length toward/away from glabella.
        let glab_half = (0.5 * dot(sub(lm[97], lm[46]), ex)).max(0.10 * iod);
        for (bl_t, pt, sx, yaw) in [
            (bl_l, lm[46], 1.0f32, yaw_l),
            (bl_r, lm[97], -1.0f32, yaw_r),
        ] {
            if bl_t.abs() <= 1e-4 {
                continue;
            }
            let sh = (bl_t * 0.045 * iod * yaw).clamp(-0.38 * glab_half, 0.38 * glab_half);
            let d = mul(ex, sx * sh);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: 0.24 * iod,
                    ry: 0.14 * iod,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: protect_brow,
                },
            );
        }
    }
    let (bti_l, bti_r) = lr_signed(p.brow_tilt, p.brow_tilt_left, p.brow_tilt_right);
    if bti_l.abs() > 1e-4 || bti_r.abs() > 1e-4 {
        let l_pivot = add2(mul(lm[46], 0.65), mul(l_brow_mid, 0.35));
        let r_pivot = add2(mul(lm[97], 0.65), mul(r_brow_mid, 0.35));
        for (bti_t, pivot, theta) in [
            (bti_l, l_pivot, bti_l * 0.11 * yaw_l),
            (bti_r, r_pivot, -bti_r * 0.11 * yaw_r),
        ] {
            if bti_t.abs() <= 1e-4 {
                continue;
            }
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_ROTATE,
                    center: pivot,
                    rx: 0.46 * iod,
                    ry: 0.24 * iod,
                    dx_or_strength: theta,
                    dy: 0.0,
                    protect_mask: protect_brow,
                },
            );
        }
    }
    let (bta_l, bta_r) = lr_signed(p.brow_tail, p.brow_tail_left, p.brow_tail_right);
    if bta_l.abs() > 1e-4 || bta_r.abs() > 1e-4 {
        // `brow_tail` extends/retracts outer brow tail along its natural contour tangent,
        // clamped strictly inside the temple margin so the skull silhouette never bulges.
        let l_margin = dot(sub(lm[43], lm[1]), ex).abs().max(0.06 * iod);
        let r_margin = dot(sub(lm[17], lm[101]), ex).abs().max(0.06 * iod);
        for (bta_t, tail, prev, margin, fallback_sx, yaw) in [
            (bta_l, lm[43], lm[45], l_margin, -1.0f32, yaw_l),
            (bta_r, lm[101], lm[99], r_margin, 1.0f32, yaw_r),
        ] {
            if bta_t.abs() <= 1e-4 {
                continue;
            }
            let tv = sub(tail, prev);
            let tlen = len(tv);
            let tdir = if tlen > 1e-3 {
                mul(tv, 1.0 / tlen)
            } else {
                mul(ex, fallback_sx)
            };
            let max_step = (0.55 * margin).min(0.042 * iod);
            let sh = (bta_t * 0.042 * iod * yaw).clamp(-max_step, max_step);
            let d = mul(tdir, sh);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: tail,
                    rx: 0.22 * iod,
                    ry: 0.16 * iod,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: protect_brow,
                },
            );
        }
    }

    // 14. Hairline & Cranial Crown ("发际线", "高颅顶"): handled natively by `CranialArchField`
    // in `dense.rs` with 27-ray semantic hair/forehead/background protection.
    let _ = (p.hairline, p.hair_crown);

    // 15. Extended Face Proportions & Organ Sculpting (with L/R eye/brow splits).
    let (ps_l, ps_r) = lr_pos(p.pupil_size, p.pupil_size_left, p.pupil_size_right);
    if ps_l > 1e-4 || ps_r > 1e-4 {
        for (ps_t, pupil, hw, yaw) in [(ps_l, lm[38], l_hw, yaw_l), (ps_r, lm[88], r_hw, yaw_r)] {
            if ps_t <= 1e-4 {
                continue;
            }
            let pr = (0.45 * hw).clamp(0.11 * iod, 0.16 * iod);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_SCALE,
                    center: pupil,
                    rx: pr,
                    ry: pr,
                    dx_or_strength: ps_t * 0.20 * yaw,
                    dy: 0.0,
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
                },
            );
        }
    }
    let (ep_l, ep_r) = lr_signed(p.eye_pos, p.eye_pos_left, p.eye_pos_right);
    if ep_l.abs() > 1e-4 || ep_r.abs() > 1e-4 {
        for (ep_t, center, bgap, yaw) in [
            (ep_l, frame.le, l_eye_brow_gap, yaw_l),
            (ep_r, frame.re, r_eye_brow_gap, yaw_r),
        ] {
            if ep_t.abs() <= 1e-4 {
                continue;
            }
            let d = mul(ey, -ep_t * 0.038 * iod * yaw);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center,
                    rx: 0.42 * iod,
                    ry: (0.32 * iod).min(0.95 * bgap),
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
                },
            );
        }
    }
    let nsh_t = (p.nose_shift / 100.0).clamp(-1.0, 1.0);
    if nsh_t.abs() > 1e-4 {
        // 3-station nasal column translates radix-to-tip cohesively without bending or lip leak.
        let base_dx = nsh_t * 0.048 * iod * yaw_mid;
        let bridge_rx = (0.62 * gap_radix_l.min(gap_radix_r)).clamp(0.28 * frame.nose_w, 0.50 * frame.nose_w);
        let stations = [
            (lm[73], 0.65f32, bridge_rx, 0.42 * frame.nose_h, PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_EYES | PROTECT_SEM_TEETH),
            (lm[74], 0.90f32, 0.64 * frame.nose_w, 0.46 * frame.nose_h, PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_EYES | PROTECT_SEM_TEETH),
            (
                frame.nose_center,
                1.00f32,
                0.78 * frame.nose_w,
                (0.54 * frame.nose_h).min(0.80 * nose_lip_gap),
                PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH,
            ),
        ];
        for (pt, w, rx, ry, pmask) in stations {
            let d = mul(ex, base_dx * w);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx,
                    ry,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: pmask,
                },
            );
        }
    }
    let msh_t = (p.mouth_shift / 100.0).clamp(-1.0, 1.0);
    if msh_t.abs() > 1e-4 {
        let base_dx = msh_t * 0.052 * iod * yaw_mid;
        for (pt, w) in [
            (lm[52], 0.85 * yaw_l),
            (frame.mouth_center, 1.0),
            (lm[61], 0.85 * yaw_r),
        ] {
            let d = mul(ex, base_dx * w);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: 1.10 * hw_m,
                    ry: mouth_apron_ry,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_HEAD,
                },
            );
        }
    }
    // `mouth_m`, `philtrum`, `mid_face`, `lower_face`, `short_face` are handled natively by
    // the 526-vertex canonical UV-atlas engine (`uv_mesh.rs`) in `dense.rs`.
    let mti_t = (p.mouth_tilt / 100.0).clamp(-1.0, 1.0);
    if mti_t.abs() > 1e-4 {
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_ROTATE,
                center: frame.mouth_center,
                rx: 1.80 * hw_m,
                ry: (2.40 * hh_m).max(0.95 * hw_m),
                dx_or_strength: mti_t * 0.11 * yaw_mid,
                dy: 0.0,
                protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_HEAD,
            },
        );
    }
    let bd_t = (p.brow_dist / 100.0).clamp(-1.0, 1.0);
    if bd_t.abs() > 1e-4 {
        for (stations, sx, yaw) in [
            ([(lm[46], 1.0f32), (l_brow_mid, 0.92), (lm[43], 0.78)], -1.0f32, yaw_l),
            ([(lm[97], 1.0f32), (r_brow_mid, 0.92), (lm[101], 0.78)], 1.0f32, yaw_r),
        ] {
            for (pt, w) in stations {
                let d = mul(ex, sx * bd_t * 0.052 * iod * yaw * w);
                push_op(
                    &mut ops,
                    WarpOp {
                        kind: PIXCAKE_OP_PUSH,
                        center: pt,
                        rx: 0.26 * iod,
                        ry: 0.18 * iod,
                        dx_or_strength: d[0],
                        dy: d[1],
                        protect_mask: protect_brow,
                    },
                );
            }
        }
    }
    let (bsh_l, bsh_r) = lr_signed(p.brow_shape, p.brow_shape_left, p.brow_shape_right);
    if bsh_l.abs() > 1e-4 || bsh_r.abs() > 1e-4 {
        for (bsh_t, pt, yaw) in [(bsh_l, lm[45], yaw_l), (bsh_r, lm[99], yaw_r)] {
            if bsh_t.abs() <= 1e-4 {
                continue;
            }
            let d = mul(ey, -bsh_t * 0.045 * iod * yaw);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: 0.38 * iod,
                    ry: 0.22 * iod,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: protect_brow,
                },
            );
        }
    }

    // 16. Gum-exposure reduction (#58b `gum_reduce` + L/R): smoothly lowers upper lip vermilion
    //     over exposed upper gums while strictly locking teeth (`PROTECT_SEM_TEETH`) and gating to
    //     0.0 when the mouth is closed.
    let (gr_l, gr_r) = lr_pos(p.gum_reduce, p.gum_reduce_left, p.gum_reduce_right);
    if gr_l > 1e-4 || gr_r > 1e-4 {
        let mouth_open = dot(sub(lm[60], lm[62]), ey).max(0.0);
        let open_gate = ((mouth_open - 0.025 * iod) / (0.075 * iod)).clamp(0.0, 1.0);
        let open_w = open_gate * open_gate * (3.0 - 2.0 * open_gate);
        if open_w > 1e-4 {
            let protect_gum = PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;
            let mid_w = 0.5 * (gr_l + gr_r);
            for (g_t, pt, yaw) in [
                (gr_l, lm[55], yaw_l),
                (mid_w, lm[56], yaw_mid),
                (gr_r, lm[57], yaw_r),
            ] {
                if g_t <= 1e-4 {
                    continue;
                }
                let drop = (g_t * open_w * 0.042 * iod * yaw).min(0.45 * mouth_open);
                let c = sub(pt, mul(ey, 0.14 * hh_m));
                let d = mul(ey, drop);
                push_op(
                    &mut ops,
                    WarpOp {
                        kind: PIXCAKE_OP_PUSH,
                        center: c,
                        rx: 0.62 * hw_m,
                        ry: (0.85 * hh_m).max(0.10 * iod),
                        dx_or_strength: d[0],
                        dy: d[1],
                        protect_mask: protect_gum,
                    },
                );
            }
        }
    }

    // 17. Eye Symmetry (#68a `eye_sym`, horizontal level + aperture size harmonization with yaw guard).
    let esym_t = (p.eye_sym / 100.0).clamp(0.0, 1.0);
    if esym_t > 1e-4 {
        let nose_off = dot(sub(lm[86], eye_mid), ex).abs() / (0.5 * iod).max(1.0);
        let yaw_guard = (1.0 - ((nose_off - 0.14) / 0.24).clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let sym_w = esym_t * yaw_guard;
        if sym_w > 1e-4 {
            let ref_mode = p.eye_sym_ref.round() as i32; // 0=auto, 1=left, 2=right
            // 17a. Horizontal eye-level alignment along face vertical nose-chin axis.
            let hori_w = sym_w * (p.eye_sym_hori / 100.0).clamp(0.0, 1.0);
            if hori_w > 1e-4 {
                let axis_raw = sub(lm[0], lm[72]);
                let axis_len = len(axis_raw).max(1.0);
                let v_axis = mul(axis_raw, 1.0 / axis_len);
                // Positive dy_lr means right eye sits lower along v_axis than left eye.
                let dy_lr = dot(sub(frame.re, frame.le), v_axis).clamp(-0.08 * iod, 0.08 * iod);
                if dy_lr.abs() > 0.3 {
                    let (dl_v, dr_v) = match ref_mode {
                        1 => (0.0, -dy_lr * hori_w),       // match right eye to left
                        2 => (dy_lr * hori_w, 0.0),        // match left eye to right
                        _ => (0.5 * dy_lr * hori_w, -0.5 * dy_lr * hori_w), // meet at average
                    };
                    for (dv, center, bgap, yaw) in [
                        (dl_v, frame.le, l_eye_brow_gap, yaw_l),
                        (dr_v, frame.re, r_eye_brow_gap, yaw_r),
                    ] {
                        if dv.abs() <= 0.15 {
                            continue;
                        }
                        let d = mul(v_axis, dv * yaw);
                        push_op(
                            &mut ops,
                            WarpOp {
                                kind: PIXCAKE_OP_PUSH,
                                center,
                                rx: 0.42 * iod,
                                ry: (0.32 * iod).min(0.95 * bgap),
                                dx_or_strength: d[0],
                                dy: d[1],
                                protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
                            },
                        );
                    }
                }
            }
            // 17b. Eye aperture size symmetry (auto enlarges smaller eye toward larger eye).
            let size_w = sym_w * (p.eye_sym_size / 100.0).clamp(0.0, 1.0);
            if size_w > 1e-4 {
                let area_l = (l_hw * l_eh).max(1.0);
                let area_r = (r_hw * r_eh).max(1.0);
                let target = match ref_mode {
                    1 => area_l,
                    2 => area_r,
                    _ => area_l.max(area_r),
                };
                let sl = (((target / area_l).sqrt() - 1.0) * size_w).clamp(-0.14, 0.14);
                let sr = (((target / area_r).sqrt() - 1.0) * size_w).clamp(-0.14, 0.14);
                for (sc, center, hw, bgap, yaw) in [
                    (sl, frame.le, l_hw, l_eye_brow_gap, yaw_l),
                    (sr, frame.re, r_hw, r_eye_brow_gap, yaw_r),
                ] {
                    if sc.abs() <= 1e-3 {
                        continue;
                    }
                    push_op(
                        &mut ops,
                        WarpOp {
                            kind: PIXCAKE_OP_SCALE,
                            center,
                            rx: (1.50 * hw).clamp(0.24 * iod, 0.44 * iod),
                            ry: (1.18 * hw).min(1.02 * bgap).clamp(0.18 * iod, 0.36 * iod),
                            dx_or_strength: sc * yaw,
                            dy: 0.0,
                            protect_mask: PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
                        },
                    );
                }
            }
        }
    }
    let fhh_t = (p.forehead_height / 100.0).clamp(-1.0, 1.0);
    if fhh_t.abs() > 1e-4 {
        let fh_center = add2(eye_mid, mul(ey, -0.58 * fh));
        let d = mul(ey, -fhh_t * 0.085 * fh);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: fh_center,
                rx: 0.65 * bw,
                ry: 0.36 * fh,
                dx_or_strength: d[0],
                dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
            },
        );
    }
    let fhw_t = (p.forehead_width / 100.0).clamp(-1.0, 1.0);
    if fhw_t.abs() > 1e-4 {
        let fh_l = add2(add2(eye_mid, mul(ey, -0.45 * fh)), mul(ex, -0.46 * bw));
        let fh_r = add2(add2(eye_mid, mul(ey, -0.45 * fh)), mul(ex, 0.46 * bw));
        for (pt, sx, yaw) in [(fh_l, -1.0f32, yaw_l), (fh_r, 1.0f32, yaw_r)] {
            let sh = fhw_t * 0.048 * bw * yaw;
            let d = mul(ex, sx * sh);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: pt,
                    rx: 0.34 * bw,
                    ry: 0.28 * fh,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
                },
            );
        }
    }

    // ---- 18. #58c 3D Face Reshape (Pitch / Yaw / Roll) ----
    // Uses perspective-foreshortening coupled warp ops anchored to head center with semantic head lock.
    let f3_pitch = (p.face3d_pitch / 100.0).clamp(-1.0, 1.0);
    if f3_pitch.abs() > 1e-4 {
        // Positive pitch tilts chin slightly back/up & subtly enlarges upper face; negative tilts down
        let dy_chin = mul(ey, -f3_pitch * 0.055 * fh);
        let dy_fore = mul(ey, -f3_pitch * 0.032 * fh);
        let chin_pt = add2(eye_mid, mul(ey, 0.72 * fh));
        let fore_pt = add2(eye_mid, mul(ey, -0.32 * fh));
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: chin_pt,
                rx: 0.68 * bw,
                ry: 0.42 * fh,
                dx_or_strength: dy_chin[0],
                dy: dy_chin[1],
                protect_mask: PROTECT_SEM_HEAD,
            },
        );
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: fore_pt,
                rx: 0.72 * bw,
                ry: 0.42 * fh,
                dx_or_strength: dy_fore[0],
                dy: dy_fore[1],
                protect_mask: PROTECT_SEM_HEAD,
            },
        );
    }
    let f3_yaw = (p.face3d_yaw / 100.0).clamp(-1.0, 1.0);
    if f3_yaw.abs() > 1e-4 {
        // Horizontal 3D turn: shift facial core laterally while foreshortening the far cheek
        let face_c = add2(eye_mid, mul(ey, 0.22 * fh));
        let shift = mul(ex, f3_yaw * 0.052 * bw);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: face_c,
                rx: 0.62 * bw,
                ry: 0.65 * fh,
                dx_or_strength: shift[0],
                dy: shift[1],
                protect_mask: PROTECT_SEM_HEAD,
            },
        );
        let far_side = if f3_yaw > 0.0 { 1.0 } else { -1.0 };
        let far_cheek = add2(face_c, mul(ex, far_side * 0.44 * bw));
        let tuck = mul(ex, -far_side * f3_yaw.abs() * 0.042 * bw);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: far_cheek,
                rx: 0.36 * bw,
                ry: 0.50 * fh,
                dx_or_strength: tuck[0],
                dy: tuck[1],
                protect_mask: PROTECT_EYES | PROTECT_SEM_HEAD,
            },
        );
    }
    let f3_roll = (p.face3d_roll / 100.0).clamp(-1.0, 1.0);
    if f3_roll.abs() > 1e-4 {
        let face_c = add2(eye_mid, mul(ey, 0.16 * fh));
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_ROTATE,
                center: face_c,
                rx: 0.78 * bw,
                ry: 0.85 * fh,
                dx_or_strength: f3_roll * 0.105, // up to ~6 deg smooth head roll
                dy: 0.0,
                protect_mask: PROTECT_SEM_HEAD,
            },
        );
    }

    // ---- 19. #62d 3D Smile (Volumetric commissure + apple-cheek lift, teeth strictly locked) ----
    let s3d = (p.smile_3d / 100.0).clamp(0.0, 1.0);
    if s3d > 1e-4 {
        let protect_s3d = PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;
        for (corner_lm, sx, yaw) in [(lm[52], -1.0f32, yaw_l), (lm[61], 1.0f32, yaw_r)] {
            // Outward-shifted mouth corner upward + slight lateral volumetric pull
            let corner = add2(corner_lm, mul(ex, sx * 0.16 * hw_m));
            let d_corner = add2(
                mul(ey, -s3d * 0.125 * hw_m * yaw),
                mul(ex, sx * s3d * 0.065 * hw_m * yaw),
            );
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: corner,
                    rx: 0.64 * hw_m,
                    ry: (1.40 * hh_m).max(0.48 * hw_m),
                    dx_or_strength: d_corner[0],
                    dy: d_corner[1],
                    protect_mask: protect_s3d,
                },
            );
            // Volumetric apple-cheek upward lift for natural 3D smile expression
            let apple = add2(add2(eye_mid, mul(ey, 0.36 * fh)), mul(ex, sx * 0.34 * bw));
            let d_apple = mul(ey, -s3d * 0.028 * fh * yaw);
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center: apple,
                    rx: 0.28 * bw,
                    ry: 0.24 * fh,
                    dx_or_strength: d_apple[0],
                    dy: d_apple[1],
                    protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD,
                },
            );
        }
    }

    ops
}

pub(super) fn encode_pixcake_ops_table(
    ops: &[WarpOp],
    ex: [f32; 2],
    zones: [[f32; 4]; 3],
    source_width: u32,
    source_height: u32,
) -> [[f32; 4]; 64] {
    let mut table = [[0.0f32; 4]; 64];
    if ops.is_empty() || source_width == 0 || source_height == 0 {
        return table;
    }
    let sw = source_width as f32;
    let sh = source_height as f32;
    let min_ext = sw.min(sh).max(1.0);

    table[0] = [
        PIXCAKE_MODE_SENTINEL,
        ops.len().min(PIXCAKE_MAX_OPS) as f32,
        ex[0],
        ex[1],
    ];
    for (slot, zone) in zones.into_iter().enumerate() {
        table[1 + slot] = [
            zone[0] / sw,
            zone[1] / sh,
            zone[2] / min_ext,
            zone[3] / min_ext,
        ];
    }

    for (idx, op) in ops.iter().take(PIXCAKE_MAX_OPS).enumerate() {
        let row = PIXCAKE_HEADER_ROWS + idx * 2;
        table[row] = [
            op.kind,
            op.center[0] / sw,
            op.center[1] / sh,
            op.protect_mask as f32,
        ];
        if (op.kind - PIXCAKE_OP_PUSH).abs() < 0.5 {
            table[row + 1] = [
                op.rx / min_ext,
                op.ry / min_ext,
                op.dx_or_strength / min_ext,
                op.dy / min_ext,
            ];
        } else {
            // `OP_SCALE` (strength, 0), `OP_ROTATE` (theta_rad, 0), and
            // `OP_ANISO_SCALE` (sx, sy) carry dimensionless parameters.
            table[row + 1] = [
                op.rx / min_ext,
                op.ry / min_ext,
                op.dx_or_strength,
                op.dy,
            ];
        }
    }
    table
}

/// Collect smooth, locally-supported Mode B (`Local_WarpTranslate` `OP_PUSH`)
/// facial contour ops (`face_slim`, `v_face`, `chin_len`, `chin_sharp`, `quangu`,
/// `hegu`, `face_width`, `temple`, `dianxiaba`, `shouxiaba`, `sym_liquify`) with
/// built-in two-sided eye/nose/mouth organ protection (`USE_MASK_SRC_PROTECT`).
///
/// Using overlapping vertically-elongated push kernels instead of Rigid MLS allows
/// true non-rigid horizontal cheek/jaw compression with zero background warping,
/// zero rigid-length-lock bulging, and full organ protection.
fn collect_contour_push_ops(face: &Face, frame: &FaceFrame, p: &LiquifyParams) -> Vec<WarpOp> {
    if !p.contour_active() {
        return Vec::new();
    }
    let lm = &face.landmarks;
    let ex = frame.ex;
    let ey = frame.ey;
    let bw = frame.bw;
    let fh = frame.fh;

    let slim_t = (p.face_slim / 100.0).clamp(-1.0, 1.0);
    let small_t = (p.face_small / 100.0).clamp(-1.0, 1.0);
    let v_t = (p.v_face / 100.0).clamp(-1.0, 1.0);
    let cl_t = (p.chin_len / 100.0).clamp(-1.0, 1.0);
    let cs_t = (p.chin_sharp / 100.0).clamp(-1.0, 1.0);
    let qg_t = (p.quangu / 100.0).clamp(-1.0, 1.0);
    let hg_t = (p.hegu / 100.0).clamp(-1.0, 1.0);
    let fw_t = (p.face_width / 100.0).clamp(-1.0, 1.0);
    let tp_t = (p.temple / 100.0).clamp(-1.0, 1.0);
    let dxb_t = (p.dianxiaba / 100.0).clamp(-1.0, 1.0);
    let sxb_t = (p.shouxiaba / 100.0).clamp(-1.0, 1.0);
    let sym_t = (p.sym_liquify / 100.0).clamp(0.0, 1.0);

    // Calibrated amplitudes account for smooth constructive overlap across adjacent contour
    // stations while keeping the displacement Jacobian strictly fold-free (det(J) > 0.55)
    // and preserving a smooth convex oval jawline even at full slider extent (100).
    let slim_amp = slim_t * 0.024 * bw;
    let small_in_amp = small_t * 0.017 * bw;
    let v_amp = v_t * 0.025 * bw;
    let cl_amp = cl_t * 0.032 * fh;
    let cs_amp = cs_t * 0.024 * bw;
    let qg_amp = qg_t * 0.026 * bw;
    let hg_amp = hg_t * 0.025 * bw;
    let fw_amp = -fw_t * 0.028 * bw; // +face_width widens outward => negative inward
    let tp_amp = -tp_t * 0.032 * bw; // +temple fills sunken temple outward => negative inward
    let dxb_amp = dxb_t * 0.034 * fh; // +dianxiaba projects chin downward
    let sxb_amp = sxb_t * 0.028 * bw; // +shouxiaba slims chin width inward

    let inner_mid = mul(add2(lm[39], lm[89]), 0.5);
    let midline = add2(mul(inner_mid, 0.6), mul(lm[73], 0.4));
    let protect = PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH;

    // Anatomical temple lies above lm[1]/lm[17] at outer brow tail height (lm[43]/lm[101]).
    let l_brow_dy = dot(sub(lm[1], lm[43]), ey).max(0.06 * fh);
    let r_brow_dy = dot(sub(lm[17], lm[101]), ey).max(0.06 * fh);
    let temple_l = add2(lm[1], mul(ey, -0.95 * l_brow_dy));
    let temple_r = add2(lm[17], mul(ey, -0.95 * r_brow_dy));

    struct Station {
        pt_l: [f32; 2],
        pt_r: [f32; 2],
        sym_l: [usize; 2],
        sym_r: [usize; 2],
        l_prev: usize,
        l_next: usize,
        r_prev: usize,
        r_next: usize,
        rx_bw: f32,
        ry_fh: f32,
        normal_blend: f32, // 0 = pure horizontal inward (ex); subtle upward blend along lower jaw
        w_slim: f32,
        w_v: f32,
        w_small: f32,
        w_cs: f32,
        w_qg: f32,
        w_hg: f32,
        w_fw: f32,
        w_tp: f32,
        w_sxb: f32,
        w_cl: f32,
    }

    // 7 anatomically aligned stations along the 106-point face contour (top -> chin):
    // 0: Temple (above lm[1]/lm[17], brow tail level)
    // 1: Cheekbone / zygomatic arch ([9,10] / [25,26])
    // 2: Lower cheekbone / upper cheek ([11,12] / [27,28])
    // 3: Mid-cheek / upper masseter ([13,14] / [29,30])
    // 4: Jaw angle / mandibular corner ([15,16] / [31,32])
    // 5: Upper-mid mandible ([2,3] / [18,19])
    // 6: Lower mandible / chin side ([4,5,6] / [20,21,22])
    // Horizontal radii (`rx_bw = 0.25..0.26`) decay smoothly before reaching mouth/nose/eyes
    // so contour sculpting never slams into the organ protection boundary.
    let stations: [Station; 7] = [
        Station {
            pt_l: temple_l, pt_r: temple_r,
            sym_l: [1, 1], sym_r: [17, 17],
            l_prev: 1, l_next: 9, r_prev: 17, r_next: 25,
            rx_bw: 0.25, ry_fh: 0.19, normal_blend: 0.00,
            w_slim: 0.00, w_v: 0.00, w_small: 0.40, w_cs: 0.00, w_qg: 0.05, w_hg: 0.00, w_fw: 0.35, w_tp: 1.00, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            pt_l: mean_pts(lm, &[9, 10]), pt_r: mean_pts(lm, &[25, 26]),
            sym_l: [9, 10], sym_r: [25, 26],
            l_prev: 1, l_next: 11, r_prev: 17, r_next: 27,
            rx_bw: 0.25, ry_fh: 0.19, normal_blend: 0.00,
            w_slim: 0.06, w_v: 0.00, w_small: 0.65, w_cs: 0.00, w_qg: 1.00, w_hg: 0.00, w_fw: 0.72, w_tp: 0.25, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            pt_l: mean_pts(lm, &[11, 12]), pt_r: mean_pts(lm, &[27, 28]),
            sym_l: [11, 12], sym_r: [27, 28],
            l_prev: 10, l_next: 13, r_prev: 26, r_next: 29,
            rx_bw: 0.25, ry_fh: 0.20, normal_blend: 0.05,
            w_slim: 0.26, w_v: 0.04, w_small: 0.85, w_cs: 0.00, w_qg: 0.62, w_hg: 0.05, w_fw: 0.90, w_tp: 0.00, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            pt_l: mean_pts(lm, &[13, 14]), pt_r: mean_pts(lm, &[29, 30]),
            sym_l: [13, 14], sym_r: [29, 30],
            l_prev: 12, l_next: 15, r_prev: 28, r_next: 31,
            rx_bw: 0.26, ry_fh: 0.21, normal_blend: 0.12,
            w_slim: 0.62, w_v: 0.22, w_small: 0.95, w_cs: 0.00, w_qg: 0.15, w_hg: 0.38, w_fw: 0.95, w_tp: 0.00, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            pt_l: mean_pts(lm, &[15, 16]), pt_r: mean_pts(lm, &[31, 32]),
            sym_l: [15, 16], sym_r: [31, 32],
            l_prev: 14, l_next: 2, r_prev: 30, r_next: 18,
            rx_bw: 0.26, ry_fh: 0.22, normal_blend: 0.20,
            w_slim: 0.96, w_v: 0.60, w_small: 1.00, w_cs: 0.00, w_qg: 0.00, w_hg: 1.00, w_fw: 0.80, w_tp: 0.00, w_sxb: 0.05, w_cl: 0.06,
        },
        Station {
            pt_l: mean_pts(lm, &[2, 3]), pt_r: mean_pts(lm, &[18, 19]),
            sym_l: [2, 3], sym_r: [18, 19],
            l_prev: 16, l_next: 4, r_prev: 32, r_next: 20,
            rx_bw: 0.26, ry_fh: 0.22, normal_blend: 0.24,
            w_slim: 1.00, w_v: 0.95, w_small: 0.90, w_cs: 0.22, w_qg: 0.00, w_hg: 0.82, w_fw: 0.55, w_tp: 0.00, w_sxb: 0.35, w_cl: 0.22,
        },
        Station {
            pt_l: mean_pts(lm, &[4, 5, 6]), pt_r: mean_pts(lm, &[20, 21, 22]),
            sym_l: [4, 6], sym_r: [20, 22],
            l_prev: 3, l_next: 7, r_prev: 19, r_next: 23,
            rx_bw: 0.26, ry_fh: 0.20, normal_blend: 0.22,
            w_slim: 0.56, w_v: 0.88, w_small: 0.68, w_cs: 0.92, w_qg: 0.00, w_hg: 0.24, w_fw: 0.25, w_tp: 0.00, w_sxb: 0.95, w_cl: 0.52,
        },
    ];

    let contour_normal = |p_prev: [f32; 2], p_next: [f32; 2], is_left: bool, blend: f32| -> [f32; 2] {
        let base = if is_left { ex } else { mul(ex, -1.0) };
        if blend <= 1e-4 {
            return base;
        }
        let t = sub(p_next, p_prev);
        let tlen = len(t);
        if !tlen.is_finite() || tlen < 1e-3 {
            return base;
        }
        let tx = t[0] / tlen;
        let ty = t[1] / tlen;
        // Image coords (+x right, +y down): tangent goes top->bottom along contour.
        // Left contour inward normal is (+ty, -tx); right contour inward normal is (-ty, +tx).
        let n_raw = if is_left { [ty, -tx] } else { [-ty, tx] };
        // Keep sculpting predominantly horizontal inward with gentle upward lift so lower jaw
        // stays smoothly convex instead of pinching upward into a concave beak chin.
        let n_in = dot(n_raw, base).max(0.55);
        let n_up = (-dot(n_raw, ey)).clamp(0.0, 0.42);
        let dir = add2(mul(base, n_in), mul(ey, -n_up));
        let blended = add2(mul(base, 1.0 - blend), mul(dir, blend));
        let blen = len(blended);
        if blen > 1e-4 {
            mul(blended, 1.0 / blen)
        } else {
            base
        }
    };

    let mut ops = Vec::with_capacity(16);
    for st in &stations {
        let (sym_in_l, sym_in_r) = if sym_t > 1e-4 {
            let d_l = dot(sub(midline, lm[st.sym_l[0]]), ex)
                .max(dot(sub(midline, lm[st.sym_l[1]]), ex));
            let d_r = dot(sub(lm[st.sym_r[0]], midline), ex)
                .max(dot(sub(lm[st.sym_r[1]], midline), ex));
            let target_d = 0.5 * (d_l + d_r);
            let max_shift = 0.06 * bw;
            (
                ((d_l - target_d) * sym_t).clamp(-max_shift, max_shift),
                ((d_r - target_d) * sym_t).clamp(-max_shift, max_shift),
            )
        } else {
            (0.0, 0.0)
        };

        let base_in = slim_amp * st.w_slim
            + v_amp * st.w_v
            + small_in_amp * st.w_small
            + cs_amp * st.w_cs
            + qg_amp * st.w_qg
            + hg_amp * st.w_hg
            + fw_amp * st.w_fw
            + tp_amp * st.w_tp
            + sxb_amp * st.w_sxb;
        let in_l = base_in * frame.left_scale + sym_in_l;
        let in_r = base_in * frame.right_scale + sym_in_r;

        let dy_chin = (cl_amp + dxb_amp * 0.90) * st.w_cl - small_t * 0.015 * fh * (st.w_cl * 1.4);
        let dir_l = contour_normal(lm[st.l_prev], lm[st.l_next], true, st.normal_blend);
        let dir_r = contour_normal(lm[st.r_prev], lm[st.r_next], false, st.normal_blend);

        let dl = add2(mul(dir_l, in_l), mul(ey, dy_chin));
        if dl[0].hypot(dl[1]) > 0.25 {
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: st.pt_l,
                rx: st.rx_bw * bw,
                ry: st.ry_fh * fh,
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: protect,
            });
        }

        let dr = add2(mul(dir_r, in_r), mul(ey, dy_chin));
        if dr[0].hypot(dr[1]) > 0.25 {
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: st.pt_r,
                rx: st.rx_bw * bw,
                ry: st.ry_fh * fh,
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: protect,
            });
        }
    }

    // Center chin tip (`lm[0]`): broad smooth arch for `chin_len`, `dianxiaba`, `face_small`,
    // and gentle contour follow-up during `face_slim`/`v_face`/`chin_sharp`.
    let chin_dy = cl_amp + dxb_amp - small_t * 0.022 * fh - slim_t * 0.008 * fh
        + v_t * 0.004 * fh
        + cs_t * 0.014 * fh;
    if chin_dy.abs() > 0.25 {
        let dc = mul(ey, chin_dy);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: lm[0],
            rx: 0.44 * bw,
            ry: 0.30 * fh,
            dx_or_strength: dc[0],
            dy: dc[1],
            protect_mask: protect,
        });
    }

    // Submental double-chin contour tuck (`double_chin`, 0..100):
    // Gently lifts sagging submental fullness directly beneath the lower jawline & chin tip
    // upward toward the mandible while strictly locking mouth/lips via `PROTECT_MOUTH`.
    let dc_t = (p.double_chin / 100.0).clamp(0.0, 1.0);
    if dc_t > 1e-4 {
        let lift_c = dc_t * 0.062 * fh;
        let sub_c = add2(lm[0], mul(ey, 0.12 * fh));
        let dc_center = mul(ey, -lift_c);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: sub_c,
            rx: 0.36 * bw,
            ry: 0.24 * fh,
            dx_or_strength: dc_center[0],
            dy: dc_center[1],
            protect_mask: protect,
        });
        let sub_l = add2(mul(add2(lm[5], lm[7]), 0.5), mul(ey, 0.09 * fh));
        let sub_r = add2(mul(add2(lm[21], lm[23]), 0.5), mul(ey, 0.09 * fh));
        let dl_sub = add2(mul(ey, -lift_c * 0.78), mul(ex, dc_t * 0.020 * bw));
        let dr_sub = add2(mul(ey, -lift_c * 0.78), mul(ex, -dc_t * 0.020 * bw));
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: sub_l,
            rx: 0.28 * bw,
            ry: 0.20 * fh,
            dx_or_strength: dl_sub[0],
            dy: dl_sub[1],
            protect_mask: protect,
        });
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: sub_r,
            rx: 0.28 * bw,
            ry: 0.20 * fh,
            dx_or_strength: dr_sub[0],
            dy: dr_sub[1],
            protect_mask: protect,
        });
    }

    ops
}

/// Build 64-row geometry sidecar blocks for inner organ / hair ops only (excluding contour pushes).
/// Used by `warp::dense` so contour reshaping runs on the smooth canonical/neural field without
/// double-applying legacy push circles.
pub(crate) fn build_organ_geometry_tables(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> Vec<[[f32; 4]; 64]> {
    if !p.organ_active() || source_width == 0 || source_height == 0 {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let ops = collect_pixcake_ops(face, &frame, p);
    if ops.is_empty() {
        return Vec::new();
    }
    let mut tables = Vec::with_capacity((ops.len() + PIXCAKE_MAX_OPS - 1) / PIXCAKE_MAX_OPS);
    for chunk in ops.chunks(PIXCAKE_MAX_OPS) {
        tables.push(encode_pixcake_ops_table(
            chunk,
            frame.ex,
            [frame.prot_eyes, frame.prot_nose, frame.prot_mouth],
            source_width,
            source_height,
        ));
    }
    tables
}

/// Build all 64-row Halide geometry sidecar blocks for one face using Mode B
/// (`EyeRefine_Liquid` / `Local_WarpTranslate` + two-sided organ protection).
pub fn build_geometry_tables(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> Vec<[[f32; 4]; 64]> {
    if !p.any_active() || source_width == 0 || source_height == 0 {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let mut ops = collect_contour_push_ops(face, &frame, p);
    ops.extend(collect_pixcake_ops(face, &frame, p));
    if ops.is_empty() {
        return Vec::new();
    }
    let mut tables = Vec::with_capacity((ops.len() + PIXCAKE_MAX_OPS - 1) / PIXCAKE_MAX_OPS);
    for chunk in ops.chunks(PIXCAKE_MAX_OPS) {
        tables.push(encode_pixcake_ops_table(
            chunk,
            frame.ex,
            [frame.prot_eyes, frame.prot_nose, frame.prot_mouth],
            source_width,
            source_height,
        ));
    }
    tables
}

/// Build the primary 64-row Halide geometry sidecar block (`[f32; 4] x 64`) for one face.
pub fn build_geometry_table(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> [[f32; 4]; 64] {
    build_geometry_tables(face, p, source_width, source_height)
        .into_iter()
        .next()
        .unwrap_or([[0.0f32; 4]; 64])
}

/// Build all 64-row Halide body-contour warp blocks from `PoseInstance` COCO-17
/// keypoints covering full-body slimming (with optional pregnant belly protection),
/// head size, neck length/slimming/swan-neck, right-angle shoulders, arms, waist,
/// hips, thighs, and calves.

pub fn build_anchors(face: &Face, p: &LiquifyParams) -> Vec<([f32; 2], [f32; 2])> {
    if !p.any_active() {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let mut ops = collect_contour_push_ops(face, &frame, p);
    ops.extend(collect_pixcake_ops(face, &frame, p));
    if ops.is_empty() {
        return Vec::new();
    }

    let lm = &face.landmarks;
    let mut disp = [[0.0f32; 2]; 106];

    let protect_keep = |pt: [f32; 2], mask: u32| -> f32 {
        if mask == 0 {
            return 1.0;
        }
        let mut raw_keep = 1.0f32;
        for (bit, zone) in [
            (PROTECT_EYES, frame.prot_eyes),
            (PROTECT_NOSE, frame.prot_nose),
            (PROTECT_MOUTH, frame.prot_mouth),
        ] {
            if mask & bit == 0 {
                continue;
            }
            let dvec = sub(pt, [zone[0], zone[1]]);
            let lx = dot(dvec, frame.ex);
            let ly = dot(dvec, frame.ey);
            let d2 = (lx / zone[2].max(1e-3)).powi(2) + (ly / zone[3].max(1e-3)).powi(2);
            let t = ((d2 - 0.8464) / (2.0164 - 0.8464)).clamp(0.0, 1.0);
            raw_keep *= t * t * (3.0 - 2.0 * t);
        }
        let strength = if mask & PROTECT_SOFT_65 != 0 { 0.65 } else { 1.0 };
        1.0 - strength * (1.0 - raw_keep)
    };

    for i in 0..106 {
        let pt = add2(lm[i], disp[i]);
        let mut shifted = pt;
        for op in &ops {
            let dvec = sub(shifted, op.center);
            let lx = dot(dvec, frame.ex);
            let ly = dot(dvec, frame.ey);
            let u = lx / op.rx.max(1e-3);
            let v = ly / op.ry.max(1e-3);
            let r2 = u * u + v * v;
            if r2 >= 1.0 {
                continue;
            }
            let keep = protect_keep(shifted, op.protect_mask);
            let edge = 1.0 - r2;
            if (op.kind - PIXCAKE_OP_SCALE).abs() < 0.5 {
                let forward_s = op.dx_or_strength * edge * edge * keep;
                shifted = add2(shifted, mul(dvec, forward_s));
            } else if (op.kind - PIXCAKE_OP_ROTATE).abs() < 0.5 {
                let ang = op.dx_or_strength.clamp(-0.22, 0.22) * edge * edge * keep;
                let (sa, ca) = ang.sin_cos();
                let rlx = lx * ca - ly * sa - lx;
                let rly = lx * sa + ly * ca - ly;
                shifted = add2(shifted, add2(mul(frame.ex, rlx), mul(frame.ey, rly)));
            } else if (op.kind - PIXCAKE_OP_ANISO_SCALE).abs() < 0.5 {
                let w = edge * edge * keep;
                let dlx = lx * op.dx_or_strength.clamp(-0.32, 0.32) * w;
                let dly = ly * op.dy.clamp(-0.32, 0.32) * w;
                shifted = add2(shifted, add2(mul(frame.ex, dlx), mul(frame.ey, dly)));
            } else {
                let d_local = [
                    dot([op.dx_or_strength, op.dy], frame.ex) / op.rx.max(1e-3),
                    dot([op.dx_or_strength, op.dy], frame.ey) / op.ry.max(1e-3),
                ];
                let msq = (u - d_local[0]).powi(2) + (v - d_local[1]).powi(2);
                let factor = (edge / (msq + edge + 1e-6)).powi(2) * keep;
                shifted = add2(shifted, mul([op.dx_or_strength, op.dy], factor));
            }
        }
        disp[i] = sub(shifted, lm[i]);
    }

    let mut pairs = Vec::with_capacity(106);
    for (i, &origin) in lm.iter().enumerate() {
        let d = disp[i];
        if d[0].hypot(d[1]) > 1e-4 {
            pairs.push((origin, add2(origin, d)));
        }
    }
    if pairs.is_empty() {
        pairs.push((frame.face_center, frame.face_center));
    }
    pairs
}

