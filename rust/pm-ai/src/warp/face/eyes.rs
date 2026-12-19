//! Eye, pupil, and eye-symmetry Mode B warp op builders.

use super::encode::{
    lr_pos, lr_signed, op_aniso_scale, op_push, op_rotate, op_scale, FaceMetrics,
    LM_CONTOUR_L_TEMPLE, LM_CONTOUR_R_TEMPLE, LM_L_BROW_HEAD, LM_L_BROW_PEAK, LM_L_EYE_BOT,
    LM_L_EYE_INNER, LM_L_EYE_OUTER, LM_L_EYE_PUPIL, LM_L_EYE_TOP, LM_MOUTH_CORNER_L,
    LM_MOUTH_CORNER_R, LM_NOSE_ALAR_L, LM_NOSE_ALAR_R, LM_NOSE_TIP, LM_R_BROW_HEAD,
    LM_R_BROW_PEAK, LM_R_EYE_BOT, LM_R_EYE_INNER, LM_R_EYE_OUTER, LM_R_EYE_PUPIL, LM_R_EYE_TOP,
};
use crate::anatomy::lm194;
use crate::warp::dense::EyeSymSemanticStats;
use crate::warp::{
    add2, dot, len, mul, sub, FaceFrame, LiquifyParams, WarpOp, PROTECT_MOUTH, PROTECT_NOSE,
    PROTECT_SEM_BG, PROTECT_SEM_BROWS, PROTECT_SEM_GLASSES, PROTECT_SEM_HEAD,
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

#[inline]
fn smoothstep01(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    c * c * (3.0 - 2.0 * c)
}

/// Yaw-invariant facial horizontal & vertical axes from coplanar bilateral horizontal chords.
///
/// Under 3D yaw, vertical nose-root/chin vectors shear by `atan((dz/dy)*sin(yaw))` (up to 12 deg),
/// whereas symmetric horizontal pairs (alar wings, mouth corners, brows, temples) have `dz == 0`
/// and stay parallel to the true anatomical horizontal axis across frontal and 3/4 poses.
fn compute_yaw_invariant_chord_axes(
    lm: &[[f32; 2]],
    lm194: Option<&[[f32; 2]]>,
    frame: &FaceFrame,
) -> ([f32; 2], [f32; 2]) {
    let (chords, eye_dir) = if let Some(p194) = lm194 {
        let brow_l = mul(add2(p194[2], p194[4]), 0.5);
        let brow_r = mul(add2(p194[11], p194[13]), 0.5);
        (
            [
                (sub(p194[70], p194[63]), 1.5f32),    // alar wings
                (sub(p194[83], p194[73]), 1.0),       // mouth corners
                (sub(brow_r, brow_l), 1.2),           // inner/peak brows
                (sub(p194[141], p194[109]), 0.8),     // temples
            ],
            sub(p194[lm194::RIGHT_PUPIL], p194[lm194::LEFT_PUPIL]),
        )
    } else {
        let brow_l = mul(add2(lm[LM_L_BROW_HEAD], lm[LM_L_BROW_PEAK]), 0.5);
        let brow_r = mul(add2(lm[LM_R_BROW_HEAD], lm[LM_R_BROW_PEAK]), 0.5);
        (
            [
                (sub(lm[LM_NOSE_ALAR_R], lm[LM_NOSE_ALAR_L]), 1.5f32),
                (sub(lm[LM_MOUTH_CORNER_R], lm[LM_MOUTH_CORNER_L]), 1.0),
                (sub(brow_r, brow_l), 1.2),
                (sub(lm[LM_CONTOUR_R_TEMPLE], lm[LM_CONTOUR_L_TEMPLE]), 0.8),
            ],
            sub(lm[LM_R_EYE_PUPIL], lm[LM_L_EYE_PUPIL]),
        )
    };

    let mut vx = [0.0f64; 2];
    for (chord, weight) in chords {
        let nrm = (chord[0] as f64).hypot(chord[1] as f64);
        if nrm > 1e-3 {
            vx[0] += (chord[0] as f64 / nrm) * weight as f64;
            vx[1] += (chord[1] as f64 / nrm) * weight as f64;
        }
    }
    let nrm_v = vx[0].hypot(vx[1]);
    let mut ex = if nrm_v > 1e-6 {
        [(vx[0] / nrm_v) as f32, (vx[1] / nrm_v) as f32]
    } else {
        let ed_len = len(eye_dir);
        if ed_len > 1e-4 {
            [eye_dir[0] / ed_len, eye_dir[1] / ed_len]
        } else {
            frame.ex
        }
    };
    if dot(ex, eye_dir) < 0.0 {
        ex = [-ex[0], -ex[1]];
    }
    let ey = [-ex[1], ex[0]];
    (ex, ey)
}

/// Section 17a: Eye Symmetry (`eye_sym`) — 3D yaw, border-margin, wink/occlusion, and eyewear
/// gated horizontal level + eye-tilt + anisotropic vertical-aperture harmonization.
pub(super) fn collect_eye_symmetry_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
    sem_stats: Option<EyeSymSemanticStats>,
    ops: &mut Vec<WarpOp>,
) {
    let esym_t = (p.eye_sym / 100.0).clamp(0.0, 1.0);
    if esym_t <= 1e-4 {
        return;
    }
    let lm = &m.face.landmarks;
    let frame = m.frame;

    // 1. 3D head-pose yaw guard (`<= 25 deg -> 1.0`, smooth fade `25..34 deg -> 0.0`),
    //    with relaxed 2D nose-offset fallback when 3D pose_euler is absent.
    let yaw_guard = if let Some(euler) = m.face.pose_euler {
        if euler[1].is_finite() {
            1.0 - smoothstep01((euler[1].abs() - 25.0) / (34.0 - 25.0))
        } else {
            0.0
        }
    } else {
        let nose_off =
            dot(sub(lm[LM_NOSE_TIP], m.eye_mid), frame.ex).abs() / (0.5 * frame.iod).max(1.0);
        1.0 - smoothstep01((nose_off - 0.32) / (0.56 - 0.32))
    };
    if yaw_guard <= 1e-4 {
        return;
    }

    let lm194 = m
        .face
        .landmarks_194
        .as_deref()
        .filter(|pts| pts.len() == lm194::TOTAL && pts.iter().flatten().all(|v| v.is_finite()));

    // 2. Image border margin guard: outer eye corners must clear edges by >= 0.2 * max_eye_w.
    let (p_outer_l, p_outer_r, ew_l_raw, ew_r_raw) = if let Some(p194) = lm194 {
        (
            p194[18],
            p194[36],
            len(sub(p194[18], p194[22])),
            len(sub(p194[36], p194[40])),
        )
    } else {
        (
            lm[LM_L_EYE_OUTER],
            lm[LM_R_EYE_OUTER],
            len(sub(lm[LM_L_EYE_INNER], lm[LM_L_EYE_OUTER])),
            len(sub(lm[LM_R_EYE_OUTER], lm[LM_R_EYE_INNER])),
        )
    };
    if source_width > 0 && source_height > 0 {
        let sw = source_width as f32;
        let sh = source_height as f32;
        let margin = 0.2 * ew_l_raw.max(ew_r_raw);
        let in_bounds = |pt: [f32; 2]| {
            pt[0] >= margin && pt[0] <= sw - margin && pt[1] >= margin && pt[1] <= sh - margin
        };
        if !in_bounds(p_outer_l) || !in_bounds(p_outer_r) {
            return;
        }
    }

    // 3. Yaw-invariant coplanar bilateral horizontal-chord frame + high-sensitivity 194-pt eye geometry.
    let (ex_ch, ey_ch) = compute_yaw_invariant_chord_axes(lm, lm194, frame);
    let (le, re, eh_l_raw, eh_r_raw, vl, vr) = if let Some(p194) = lm194 {
        let le_c = add2(
            mul(p194[lm194::LEFT_PUPIL], 0.5),
            mul(
                add2(mul(add2(p194[18], p194[22]), 0.5), mul(add2(p194[20], p194[24]), 0.5)),
                0.25,
            ),
        );
        let re_c = add2(
            mul(p194[lm194::RIGHT_PUPIL], 0.5),
            mul(
                add2(mul(add2(p194[36], p194[40]), 0.5), mul(add2(p194[38], p194[42]), 0.5)),
                0.25,
            ),
        );
        (
            le_c,
            re_c,
            len(sub(p194[20], p194[24])),
            len(sub(p194[38], p194[42])),
            sub(p194[22], p194[18]),
            sub(p194[40], p194[36]),
        )
    } else {
        (
            frame.le,
            frame.re,
            dot(sub(lm[LM_L_EYE_BOT], lm[LM_L_EYE_TOP]), ey_ch).abs(),
            dot(sub(lm[LM_R_EYE_BOT], lm[LM_R_EYE_TOP]), ey_ch).abs(),
            sub(lm[LM_L_EYE_INNER], lm[LM_L_EYE_OUTER]),
            sub(lm[LM_R_EYE_INNER], lm[LM_R_EYE_OUTER]),
        )
    };

    // 4. Wink, closed-eye, single-eye occlusion, and false-detection guard combining eyelid
    //    aperture ratio (`>= 0.42`) and canonical 768x768 eye-mask area (`>= 10000`, ratio `<= 5.0`).
    let h_ratio_raw = eh_l_raw.min(eh_r_raw) / eh_l_raw.max(eh_r_raw).max(1e-3);
    let wink_h_keep = smoothstep01((h_ratio_raw - 0.42) / (0.60 - 0.42));
    let (wink_m_keep, wink_a_keep, has_glass_overlap) = if let Some(st) = sem_stats {
        let min_mask = st.sum_l_768.min(st.sum_r_768);
        let max_mask = st.sum_l_768.max(st.sum_r_768);
        let mask_ratio = max_mask / min_mask.max(1.0);
        let m_keep = 1.0 - smoothstep01((mask_ratio - 3.2) / (5.0 - 3.2));
        let a_keep = smoothstep01((min_mask - 10000.0) / (18000.0 - 10000.0));
        (m_keep, a_keep, st.glass_overlap)
    } else {
        (1.0, 1.0, false)
    };
    let wink_guard = wink_h_keep * wink_m_keep * wink_a_keep;

    let sym_w = esym_t * yaw_guard * wink_guard;
    if sym_w <= 1e-4 {
        return;
    }

    let iod = len(sub(re, le)).max(2.0);
    let ref_mode = p.eye_sym_ref.round() as i32; // 0=auto, 1=left, 2=right
    // Drop `PROTECT_SEM_HEAD` (avoids hair-gate cliffs across bangs near eyelids); protect nose,
    // mouth, eyebrows, pure background, and overlapping eyewear rims/lenses.
    let mut protect_eye = PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_BROWS | PROTECT_SEM_BG;
    if has_glass_overlap {
        protect_eye |= PROTECT_SEM_GLASSES;
    }

    // 17a. Horizontal eye-level & eye-tilt alignment along the yaw-invariant chord frame.
    let hori_w = sym_w * (p.eye_sym_hori / 100.0).clamp(0.0, 1.0);
    if hori_w > 1e-4 {
        // Positive dy_lr means viewer-right eye sits lower along ey_ch than viewer-left eye.
        let dy_lr = dot(sub(re, le), ey_ch).clamp(-0.08 * iod, 0.08 * iod);
        if dy_lr.abs() > 0.25 {
            let (dl_v, dr_v) = match ref_mode {
                1 => (0.0, -dy_lr * hori_w),                         // match right eye to left
                2 => (dy_lr * hori_w, 0.0),                          // match left eye to right
                _ => (0.5 * dy_lr * hori_w, -0.5 * dy_lr * hori_w), // meet at average
            };
            for (dv, center, bgap) in [
                (dl_v, le, m.l_eye_brow_gap),
                (dr_v, re, m.r_eye_brow_gap),
            ] {
                if dv.abs() <= 0.15 {
                    continue;
                }
                ops.push(op_push(
                    center,
                    0.40 * iod,
                    (0.26 * iod).min(0.72 * bgap),
                    mul(ey_ch, dv),
                    protect_eye,
                ));
            }
        }

        // Eye corner-axis tilt harmonization via rigid local rotation (`OP_ROTATE`).
        let ang_l = dot(vl, ey_ch).atan2(dot(vl, ex_ch).max(1e-4));
        let ang_r = dot(vr, ey_ch).atan2(dot(vr, mul(ex_ch, -1.0)).max(1e-4));
        let diff_ang = ang_l - ang_r;
        if diff_ang.to_degrees().abs() > 1.2 {
            let (tl, tr) = match ref_mode {
                1 => (0.0, (-diff_ang * hori_w).clamp(-0.12, 0.12)),
                2 => ((-diff_ang * hori_w).clamp(-0.12, 0.12), 0.0),
                _ => (
                    (-0.5 * diff_ang * hori_w).clamp(-0.10, 0.10),
                    (-0.5 * diff_ang * hori_w).clamp(-0.10, 0.10),
                ),
            };
            for (theta, center, hw, bgap) in [
                (tl, le, 0.5 * ew_l_raw, m.l_eye_brow_gap),
                (tr, re, 0.5 * ew_r_raw, m.r_eye_brow_gap),
            ] {
                if theta.abs() <= 0.01 {
                    continue;
                }
                ops.push(op_rotate(
                    center,
                    (1.42 * hw).clamp(0.22 * iod, 0.40 * iod),
                    (1.00 * hw).min(0.74 * bgap).clamp(0.15 * iod, 0.28 * iod),
                    theta,
                    protect_eye,
                ));
            }
        }
    }

    // 17b. Anisotropic eye aperture harmonization (`OP_ANISO_SCALE`) driven by eyelid openness.
    //      Decouples vertical lid opening (`±0.24`) from gentle horizontal width (`±0.08`) so the
    //      circular iris remains natural and vertical support stops strictly below the eyebrow arch.
    let size_w = sym_w * (p.eye_sym_size / 100.0).clamp(0.0, 1.0);
    if size_w > 1e-4 {
        let eh_l = eh_l_raw.max(0.06 * iod);
        let eh_r = eh_r_raw.max(0.06 * iod);
        let ew_l = ew_l_raw.max(0.24 * iod);
        let ew_r = ew_r_raw.max(0.24 * iod);
        let (tgt_h, tgt_w) = match ref_mode {
            1 => (eh_l, ew_l),
            2 => (eh_r, ew_r),
            _ => (eh_l.max(eh_r), ew_l.max(ew_r)),
        };
        let sy_l = (((tgt_h / eh_l) - 1.0) * 1.05 * size_w).clamp(-0.24, 0.24);
        let sy_r = (((tgt_h / eh_r) - 1.0) * 1.05 * size_w).clamp(-0.24, 0.24);
        let sx_l = (((tgt_w / ew_l) - 1.0) * 0.50 * size_w).clamp(-0.08, 0.08);
        let sx_r = (((tgt_w / ew_r) - 1.0) * 0.50 * size_w).clamp(-0.08, 0.08);

        for (sx, sy, center, hw, bgap) in [
            (sx_l, sy_l, le, 0.5 * ew_l, m.l_eye_brow_gap),
            (sx_r, sy_r, re, 0.5 * ew_r, m.r_eye_brow_gap),
        ] {
            if sx.abs() <= 1e-3 && sy.abs() <= 1e-3 {
                continue;
            }
            let rx = (1.40 * hw).clamp(0.22 * iod, 0.38 * iod);
            let ry = (0.98 * hw).min(0.72 * bgap).clamp(0.14 * iod, 0.27 * iod);
            ops.push(op_aniso_scale(center, rx, ry, sx, sy, protect_eye));
        }
    }
}
