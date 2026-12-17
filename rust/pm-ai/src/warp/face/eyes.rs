//! Eye, pupil, and eye-symmetry Mode B warp op builders.

use super::encode::{
    lr_pos, lr_signed, op_aniso_scale, op_push, op_rotate, op_scale, FaceMetrics, LM_CHIN_TIP,
    LM_L_EYE_BOT, LM_L_EYE_INNER, LM_L_EYE_OUTER, LM_L_EYE_PUPIL, LM_L_EYE_TOP, LM_NOSE_ROOT,
    LM_NOSE_TIP, LM_R_EYE_BOT, LM_R_EYE_INNER, LM_R_EYE_OUTER, LM_R_EYE_PUPIL, LM_R_EYE_TOP,
};
use crate::warp::{
    add2, dot, len, mul, sub, LiquifyParams, WarpOp, PROTECT_MOUTH, PROTECT_NOSE, PROTECT_SEM_HEAD,
};

/// Sections 8–10: `eye_dist`, `eye_size`, `eye_width`, `eye_height`, `eye_tilt`,
/// `eye_corner_in`, `eye_corner_out`, and `eye_lid_down` (with L/R splits).
pub(super) fn collect_eye_core_ops(m: &FaceMetrics<'_>, p: &LiquifyParams, ops: &mut Vec<WarpOp>) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ex = frame.ex;
    let ey = frame.ey;
    let iod = frame.iod;
    let yaw_l = frame.yaw_l;
    let yaw_r = frame.yaw_r;
    let protect_eye = PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD;

    // 8. Eye distance (`eye_dist`): calibrated brow & nasal-radix cleared horizontal shift with yaw taper.
    let ed_t = (p.eye_dist / 100.0).clamp(-1.0, 1.0);
    if ed_t.abs() > 1e-4 {
        let dl_amp = if ed_t < 0.0 {
            (-ed_t * 0.038 * iod * yaw_l).min(0.65 * m.gap_radix_l)
        } else {
            -ed_t * 0.038 * iod * yaw_l
        };
        let dr_amp = if ed_t < 0.0 {
            -((-ed_t * 0.038 * iod * yaw_r).min(0.65 * m.gap_radix_r))
        } else {
            ed_t * 0.038 * iod * yaw_r
        };
        ops.push(op_push(
            frame.le,
            0.44 * iod,
            (0.34 * iod).min(0.95 * m.l_eye_brow_gap),
            mul(ex, dl_amp),
            protect_eye,
        ));
        ops.push(op_push(
            frame.re,
            0.44 * iod,
            (0.34 * iod).min(0.95 * m.r_eye_brow_gap),
            mul(ex, dr_amp),
            protect_eye,
        ));
    }

    // 9. Eye enlargement (`eye_size` + left/right split) centered on eye midpoints with per-side yaw taper.
    let (es_l, es_r) = lr_signed(p.eye_size, p.eye_size_left, p.eye_size_right);
    if es_l.abs() > 1e-4 {
        ops.push(op_scale(
            frame.le,
            (1.50 * m.l_hw).clamp(0.24 * iod, 0.44 * iod),
            (1.18 * m.l_hw).min(1.02 * m.l_eye_brow_gap).clamp(0.18 * iod, 0.36 * iod),
            es_l * 0.16 * yaw_l,
            protect_eye,
        ));
    }
    if es_r.abs() > 1e-4 {
        ops.push(op_scale(
            frame.re,
            (1.50 * m.r_hw).clamp(0.24 * iod, 0.44 * iod),
            (1.18 * m.r_hw).min(1.02 * m.r_eye_brow_gap).clamp(0.18 * iod, 0.36 * iod),
            es_r * 0.16 * yaw_r,
            protect_eye,
        ));
    }

    // 10. Extended Eye Geometry: width, height (iris-preserving), rigid tilt, corners, lower lid (with L/R splits).
    let (ew_l, ew_r) = lr_signed(p.eye_width, p.eye_width_left, p.eye_width_right);
    if ew_l.abs() > 1e-4 || ew_r.abs() > 1e-4 {
        let sh_l_out = ew_l * 0.14 * m.l_hw * yaw_l;
        let sh_l_in = (ew_l * 0.077 * m.l_hw * yaw_l).clamp(-0.45 * m.gap_radix_l, 0.45 * m.gap_radix_l);
        let sh_r_in = (ew_r * 0.077 * m.r_hw * yaw_r).clamp(-0.45 * m.gap_radix_r, 0.45 * m.gap_radix_r);
        let sh_r_out = ew_r * 0.14 * m.r_hw * yaw_r;
        for (active, pt, dir, hw) in [
            (ew_l.abs() > 1e-4, lm[LM_L_EYE_OUTER], mul(ex, -sh_l_out), m.l_hw),
            (ew_l.abs() > 1e-4, lm[LM_L_EYE_INNER], mul(ex, sh_l_in), m.l_hw),
            (ew_r.abs() > 1e-4, lm[LM_R_EYE_INNER], mul(ex, -sh_r_in), m.r_hw),
            (ew_r.abs() > 1e-4, lm[LM_R_EYE_OUTER], mul(ex, sh_r_out), m.r_hw),
        ] {
            if !active {
                continue;
            }
            ops.push(op_push(pt, 0.90 * hw, 0.80 * hw, dir, protect_eye));
        }
    }

    let (eh_l, eh_r) = lr_signed(p.eye_height, p.eye_height_left, p.eye_height_right);
    if eh_l.abs() > 1e-4 || eh_r.abs() > 1e-4 {
        for (eh_t, up_pt, dn_pt, pupil, hw, eh, bgap, yaw) in [
            (eh_l, lm[LM_L_EYE_TOP], lm[LM_L_EYE_BOT], lm[LM_L_EYE_PUPIL], m.l_hw, m.l_eh, m.l_brow_gap, yaw_l),
            (eh_r, lm[LM_R_EYE_TOP], lm[LM_R_EYE_BOT], lm[LM_R_EYE_PUPIL], m.r_hw, m.r_eh, m.r_brow_gap, yaw_r),
        ] {
            if eh_t.abs() <= 1e-4 {
                continue;
            }
            let sh = eh_t * (0.38 * eh).min(0.032 * iod) * yaw;
            let ry_up = (0.55 * bgap).clamp(0.07 * iod, 0.14 * iod);
            let ry_dn = (0.95 * eh).clamp(0.08 * iod, 0.13 * iod);
            let c_up = sub(up_pt, mul(ey, 0.35 * eh));
            let c_dn = add2(dn_pt, mul(ey, 0.35 * eh));
            ops.push(op_push(c_up, 0.92 * hw, ry_up, mul(ey, -sh), protect_eye));
            ops.push(op_push(c_dn, 0.92 * hw, ry_dn, mul(ey, sh), protect_eye));
            // Iris aspect-ratio counter-damping keeps the circular iris round while opening lids.
            let iris_r = (0.34 * hw).clamp(0.07 * iod, 0.14 * iod);
            ops.push(op_aniso_scale(
                pupil,
                iris_r,
                iris_r,
                0.0,
                -0.35 * eh_t * 0.16 * yaw,
                PROTECT_NOSE | PROTECT_MOUTH,
            ));
        }
    }

    let (et_l, et_r) = lr_signed(p.eye_tilt, p.eye_tilt_left, p.eye_tilt_right);
    if et_l.abs() > 1e-4 || et_r.abs() > 1e-4 {
        // Rigid local rotation (`OP_ROTATE`): +theta lifts left side (-ex) and drops right (+ex).
        // Viewer-left outer corner is -ex -> +theta lifts outer corner; viewer-right outer is +ex -> -theta.
        for (et_t, center, hw, bgap, theta) in [
            (et_l, frame.le, m.l_hw, m.l_eye_brow_gap, et_l * 0.068 * yaw_l),
            (et_r, frame.re, m.r_hw, m.r_eye_brow_gap, -et_r * 0.068 * yaw_r),
        ] {
            if et_t.abs() <= 1e-4 {
                continue;
            }
            ops.push(op_rotate(
                center,
                (1.55 * hw).clamp(0.26 * iod, 0.44 * iod),
                (1.15 * hw).min(0.95 * bgap).clamp(0.20 * iod, 0.34 * iod),
                theta,
                protect_eye,
            ));
        }
    }

    let (eci_l, eci_r) = lr_signed(p.eye_corner_in, p.eye_corner_in_left, p.eye_corner_in_right);
    if eci_l.abs() > 1e-4 || eci_r.abs() > 1e-4 {
        for (eci_t, pt, sx, gap, yaw) in [
            (eci_l, lm[LM_L_EYE_INNER], 1.0f32, m.gap_radix_l, yaw_l),
            (eci_r, lm[LM_R_EYE_INNER], -1.0f32, m.gap_radix_r, yaw_r),
        ] {
            if eci_t.abs() <= 1e-4 {
                continue;
            }
            let sh = eci_t.signum() * (eci_t.abs() * 0.028 * iod * yaw).min(0.35 * gap);
            let d = add2(mul(ex, sx * sh), mul(ey, 0.18 * sh));
            ops.push(op_push(
                pt,
                (0.15 * iod).min(0.85 * gap),
                0.14 * iod,
                d,
                PROTECT_NOSE | PROTECT_MOUTH,
            ));
        }
    }

    let (eco_l, eco_r) = lr_signed(p.eye_corner_out, p.eye_corner_out_left, p.eye_corner_out_right);
    if eco_l.abs() > 1e-4 || eco_r.abs() > 1e-4 {
        for (eco_t, pt, sx, yaw) in [
            (eco_l, lm[LM_L_EYE_OUTER], -1.0f32, yaw_l),
            (eco_r, lm[LM_R_EYE_OUTER], 1.0f32, yaw_r),
        ] {
            if eco_t.abs() <= 1e-4 {
                continue;
            }
            let sh = eco_t * 0.034 * iod * yaw;
            ops.push(op_push(pt, 0.20 * iod, 0.16 * iod, mul(ex, sx * sh), protect_eye));
        }
    }

    let (eld_l, eld_r) = lr_signed(p.eye_lid_down, p.eye_lid_down_left, p.eye_lid_down_right);
    if eld_l.abs() > 1e-4 || eld_r.abs() > 1e-4 {
        let l_out_lid = add2(
            mul(add2(lm[LM_L_EYE_BOT], lm[LM_L_EYE_OUTER]), 0.5),
            mul(ey, 0.25 * m.l_eh),
        );
        let r_out_lid = add2(
            mul(add2(lm[LM_R_EYE_BOT], lm[LM_R_EYE_OUTER]), 0.5),
            mul(ey, 0.25 * m.r_eh),
        );
        for (eld_t, pt, yaw) in [(eld_l, l_out_lid, yaw_l), (eld_r, r_out_lid, yaw_r)] {
            if eld_t.abs() <= 1e-4 {
                continue;
            }
            ops.push(op_push(
                pt,
                0.20 * iod,
                0.12 * iod,
                mul(ey, eld_t * 0.032 * iod * yaw),
                protect_eye,
            ));
        }
    }
}

/// Section 15a: `pupil_size` and `eye_pos` (with L/R splits).
pub(super) fn collect_eye_position_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ey = frame.ey;
    let iod = frame.iod;

    let (ps_l, ps_r) = lr_pos(p.pupil_size, p.pupil_size_left, p.pupil_size_right);
    if ps_l > 1e-4 || ps_r > 1e-4 {
        for (ps_t, pupil, hw, yaw) in [
            (ps_l, lm[LM_L_EYE_PUPIL], m.l_hw, frame.yaw_l),
            (ps_r, lm[LM_R_EYE_PUPIL], m.r_hw, frame.yaw_r),
        ] {
            if ps_t <= 1e-4 {
                continue;
            }
            let pr = (0.45 * hw).clamp(0.11 * iod, 0.16 * iod);
            ops.push(op_scale(
                pupil,
                pr,
                pr,
                ps_t * 0.20 * yaw,
                PROTECT_NOSE | PROTECT_MOUTH,
            ));
        }
    }

    let (ep_l, ep_r) = lr_signed(p.eye_pos, p.eye_pos_left, p.eye_pos_right);
    if ep_l.abs() > 1e-4 || ep_r.abs() > 1e-4 {
        for (ep_t, center, bgap, yaw) in [
            (ep_l, frame.le, m.l_eye_brow_gap, frame.yaw_l),
            (ep_r, frame.re, m.r_eye_brow_gap, frame.yaw_r),
        ] {
            if ep_t.abs() <= 1e-4 {
                continue;
            }
            ops.push(op_push(
                center,
                0.42 * iod,
                (0.32 * iod).min(0.95 * bgap),
                mul(ey, -ep_t * 0.038 * iod * yaw),
                PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD,
            ));
        }
    }
}

/// Section 17a: Eye Symmetry (`eye_sym`, horizontal level + aperture size harmonization with yaw guard).
pub(super) fn collect_eye_symmetry_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let esym_t = (p.eye_sym / 100.0).clamp(0.0, 1.0);
    if esym_t <= 1e-4 {
        return;
    }
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let iod = frame.iod;
    let nose_off = dot(sub(lm[LM_NOSE_TIP], m.eye_mid), frame.ex).abs() / (0.5 * iod).max(1.0);
    let yaw_guard = (1.0 - ((nose_off - 0.14) / 0.24).clamp(0.0, 1.0)).clamp(0.0, 1.0);
    let sym_w = esym_t * yaw_guard;
    if sym_w <= 1e-4 {
        return;
    }

    let ref_mode = p.eye_sym_ref.round() as i32; // 0=auto, 1=left, 2=right
    let protect_eye = PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD;

    // 17a. Horizontal eye-level alignment along face vertical nose-chin axis.
    let hori_w = sym_w * (p.eye_sym_hori / 100.0).clamp(0.0, 1.0);
    if hori_w > 1e-4 {
        let axis_raw = sub(lm[LM_CHIN_TIP], lm[LM_NOSE_ROOT]);
        let axis_len = len(axis_raw).max(1.0);
        let v_axis = mul(axis_raw, 1.0 / axis_len);
        // Positive dy_lr means right eye sits lower along v_axis than left eye.
        let dy_lr = dot(sub(frame.re, frame.le), v_axis).clamp(-0.08 * iod, 0.08 * iod);
        if dy_lr.abs() > 0.3 {
            let (dl_v, dr_v) = match ref_mode {
                1 => (0.0, -dy_lr * hori_w),                         // match right eye to left
                2 => (dy_lr * hori_w, 0.0),                          // match left eye to right
                _ => (0.5 * dy_lr * hori_w, -0.5 * dy_lr * hori_w), // meet at average
            };
            for (dv, center, bgap, yaw) in [
                (dl_v, frame.le, m.l_eye_brow_gap, frame.yaw_l),
                (dr_v, frame.re, m.r_eye_brow_gap, frame.yaw_r),
            ] {
                if dv.abs() <= 0.15 {
                    continue;
                }
                ops.push(op_push(
                    center,
                    0.42 * iod,
                    (0.32 * iod).min(0.95 * bgap),
                    mul(v_axis, dv * yaw),
                    protect_eye,
                ));
            }
        }
    }

    // 17b. Eye aperture size symmetry (auto enlarges smaller eye toward larger eye).
    let size_w = sym_w * (p.eye_sym_size / 100.0).clamp(0.0, 1.0);
    if size_w > 1e-4 {
        let area_l = (m.l_hw * m.l_eh).max(1.0);
        let area_r = (m.r_hw * m.r_eh).max(1.0);
        let target = match ref_mode {
            1 => area_l,
            2 => area_r,
            _ => area_l.max(area_r),
        };
        let sl = (((target / area_l).sqrt() - 1.0) * size_w).clamp(-0.14, 0.14);
        let sr = (((target / area_r).sqrt() - 1.0) * size_w).clamp(-0.14, 0.14);
        for (sc, center, hw, bgap, yaw) in [
            (sl, frame.le, m.l_hw, m.l_eye_brow_gap, frame.yaw_l),
            (sr, frame.re, m.r_hw, m.r_eye_brow_gap, frame.yaw_r),
        ] {
            if sc.abs() <= 1e-3 {
                continue;
            }
            ops.push(op_scale(
                center,
                (1.50 * hw).clamp(0.24 * iod, 0.44 * iod),
                (1.18 * hw).min(1.02 * bgap).clamp(0.18 * iod, 0.36 * iod),
                sc * yaw,
                protect_eye,
            ));
        }
    }
}
