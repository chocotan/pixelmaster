//! Eyebrow and upper-face (forehead) Mode B warp op builders.

use super::encode::{
    feature_rotate, lr_signed, op_aniso_scale, op_push, signed_gain, FaceMetrics, LM194_FOREHEAD_LEFT,
    LM194_FOREHEAD_RIGHT, LM194_FOREHEAD_TOP, LM_CONTOUR_L_TEMPLE, LM_CONTOUR_R_TEMPLE,
    LM_L_BROW_HEAD, LM_L_BROW_PEAK, LM_L_BROW_TAIL, LM_R_BROW_HEAD, LM_R_BROW_PEAK, LM_R_BROW_TAIL,
};
use crate::warp::{
    add2, dot, len, mul, sub, LiquifyParams, WarpOp, PROTECT_EYES, PROTECT_MOUTH, PROTECT_NOSE,
    PROTECT_SEM_EYES, PROTECT_SEM_HEAD,
};

const PROTECT_BROW: u32 = PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_EYES | PROTECT_SEM_HEAD;

/// Section 13: Eyebrow Geometry (`brow_height`, `brow_thick`, `brow_len`, `brow_tilt`, `brow_tail`).
pub(super) fn collect_brow_core_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ex = frame.ex;
    let ey = frame.ey;
    let iod = frame.iod;
    let yaw_l = frame.yaw_l;
    let yaw_r = frame.yaw_r;

    let (bh_l, bh_r) = lr_signed(p.brow_height, p.brow_height_left, p.brow_height_right);
    if bh_l.abs() > 1e-4 || bh_r.abs() > 1e-4 {
        for (bh_t, stations, gap, yaw) in [
            (
                bh_l,
                [(lm[LM_L_BROW_HEAD], 0.85f32), (m.l_brow_mid, 1.0), (lm[LM_L_BROW_TAIL], 0.90)],
                m.l_brow_gap, yaw_l,
            ),
            (
                bh_r,
                [(lm[LM_R_BROW_HEAD], 0.85f32), (m.r_brow_mid, 1.0), (lm[LM_R_BROW_TAIL], 0.90)],
                m.r_brow_gap, yaw_r,
            ),
        ] {
            if bh_t.abs() <= 1e-4 {
                continue;
            }
            for (pt, w) in stations {
                ops.push(op_push(
                    pt,
                    0.28 * iod,
                    0.32 * iod,
                    mul(ey, -bh_t * 0.5 * gap * yaw * w),
                    PROTECT_BROW,
                ));
            }
        }
    }

    let (bth_l, bth_r) = lr_signed(p.brow_thick, p.brow_thick_left, p.brow_thick_right);
    if bth_l.abs() > 1e-4 || bth_r.abs() > 1e-4 {
        let l_hm = mul(add2(lm[LM_L_BROW_HEAD], m.l_brow_mid), 0.5);
        let l_mt = mul(add2(m.l_brow_mid, lm[LM_L_BROW_TAIL]), 0.5);
        let r_hm = mul(add2(lm[LM_R_BROW_HEAD], m.r_brow_mid), 0.5);
        let r_mt = mul(add2(m.r_brow_mid, lm[LM_R_BROW_TAIL]), 0.5);
        for (bth_t, pt, yaw) in [
            (bth_l, l_hm, yaw_l),
            (bth_l, l_mt, yaw_l),
            (bth_r, r_hm, yaw_r),
            (bth_r, r_mt, yaw_r),
        ] {
            if bth_t.abs() <= 1e-4 {
                continue;
            }
            ops.push(op_aniso_scale(
                pt,
                0.30 * iod,
                0.19 * iod,
                0.0,
                bth_t * 0.400000989 * yaw,
                PROTECT_BROW,
            ));
        }
    }

    let (bl_l, bl_r) = lr_signed(p.brow_len, p.brow_len_left, p.brow_len_right);
    if bl_l.abs() > 1e-4 || bl_r.abs() > 1e-4 {
        // `brow_len` adjusts inner brow head length toward/away from glabella.
        let glab_half = (0.5 * dot(sub(lm[LM_R_BROW_HEAD], lm[LM_L_BROW_HEAD]), ex)).max(0.10 * iod);
        for (bl_t, pt, sx, yaw) in [
            (bl_l, lm[LM_L_BROW_HEAD], 1.0f32, yaw_l),
            (bl_r, lm[LM_R_BROW_HEAD], -1.0f32, yaw_r),
        ] {
            if bl_t.abs() <= 1e-4 {
                continue;
            }
            let d = signed_gain(bl_t, 1.0, 1.100000024);
            let sh = (d * 0.045 * iod * yaw).clamp(-0.38 * glab_half, 0.38 * glab_half);
            ops.push(op_push(pt, 0.24 * iod, 0.14 * iod, mul(ex, sx * sh), PROTECT_BROW));
        }
    }

    let (bti_l, bti_r) = lr_signed(p.brow_tilt, p.brow_tilt_left, p.brow_tilt_right);
    if bti_l.abs() > 1e-4 || bti_r.abs() > 1e-4 {
        let l_pivot = add2(mul(lm[LM_L_BROW_HEAD], 0.65), mul(m.l_brow_mid, 0.35));
        let r_pivot = add2(mul(lm[LM_R_BROW_HEAD], 0.65), mul(m.r_brow_mid, 0.35));
        for (bti_t, pivot, theta) in [
            (bti_l, l_pivot, -bti_l * 0.080000103 * yaw_l),
            (bti_r, r_pivot, bti_r * 0.080000103 * yaw_r),
        ] {
            if bti_t.abs() <= 1e-4 {
                continue;
            }
            ops.push(feature_rotate(pivot, 0.46 * iod, 0.24 * iod, theta, PROTECT_BROW));
        }
    }

    let (bta_l, bta_r) = lr_signed(p.brow_tail, p.brow_tail_left, p.brow_tail_right);
    if bta_l.abs() > 1e-4 || bta_r.abs() > 1e-4 {
        // `brow_tail` extends/retracts outer brow tail along its natural contour tangent,
        // clamped strictly inside the temple margin so the skull silhouette never bulges.
        let l_margin = dot(sub(lm[LM_L_BROW_TAIL], lm[LM_CONTOUR_L_TEMPLE]), ex)
            .abs()
            .max(0.06 * iod);
        let r_margin = dot(sub(lm[LM_CONTOUR_R_TEMPLE], lm[LM_R_BROW_TAIL]), ex)
            .abs()
            .max(0.06 * iod);
        for (bta_t, head, tail, prev, margin, fallback_sx, yaw) in [
            (bta_l, lm[LM_L_BROW_HEAD], lm[LM_L_BROW_TAIL], lm[LM_L_BROW_PEAK], l_margin, -1.0f32, yaw_l),
            (bta_r, lm[LM_R_BROW_HEAD], lm[LM_R_BROW_TAIL], lm[LM_R_BROW_PEAK], r_margin, 1.0f32, yaw_r),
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
            // Approximate the 1018 clearance with the available 106-point temple margin.
            let length = len(sub(tail, head));
            let gate = if length > 0.001 { ((margin / length - 0.15) / 0.35).clamp(0.0, 1.0) } else { 1.0 };
            let max_step = 0.55 * margin;
            let sh = (signed_gain(bta_t, 1.6, 1.8) * gate * 0.042 * iod * yaw).clamp(-max_step, max_step);
            ops.push(op_push(tail, 0.22 * iod, 0.16 * iod, mul(tdir, sh), PROTECT_BROW));
        }
    }
}

/// Section 15d: Eyebrow distance (`brow_dist`) and arch peak (`brow_shape` + L/R).
pub(super) fn collect_brow_extended_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let iod = frame.iod;

    let bd_t = (p.brow_dist / 100.0).clamp(-1.0, 1.0);
    if bd_t.abs() > 1e-4 {
        let gap = m.gap_radix_l.min(m.gap_radix_r);
        for (stations, sx, yaw) in [
            (
                [(lm[LM_L_BROW_HEAD], 1.0f32), (m.l_brow_mid, 0.92), (lm[LM_L_BROW_TAIL], 0.78)],
                -1.0f32,
                frame.yaw_l,
            ),
            (
                [(lm[LM_R_BROW_HEAD], 1.0f32), (m.r_brow_mid, 0.92), (lm[LM_R_BROW_TAIL], 0.78)],
                1.0f32,
                frame.yaw_r,
            ),
        ] {
            for (pt, w) in stations {
                ops.push(op_push(
                    pt,
                    0.26 * iod,
                    0.18 * iod,
                    mul(frame.ex, bd_t * 0.350000113 * sx * gap * yaw * w),
                    PROTECT_BROW,
                ));
            }
        }
    }

    let (bsh_l, bsh_r) = lr_signed(p.brow_shape, p.brow_shape_left, p.brow_shape_right);
    if bsh_l.abs() > 1e-4 || bsh_r.abs() > 1e-4 {
        for (bsh_t, pt, yaw) in [
            (bsh_l, lm[LM_L_BROW_PEAK], frame.yaw_l),
            (bsh_r, lm[LM_R_BROW_PEAK], frame.yaw_r),
        ] {
            if bsh_t.abs() <= 1e-4 {
                continue;
            }
            ops.push(op_push(
                pt,
                0.38 * iod,
                0.22 * iod,
                mul(frame.ey, -signed_gain(bsh_t, 0.650009990, 1.100000978) * 0.045 * iod * yaw),
                PROTECT_BROW,
            ));
        }
    }
}

/// Section 17b: Forehead height (`forehead_height`) and width (`forehead_width`).
pub(super) fn collect_forehead_ops(m: &FaceMetrics<'_>, p: &LiquifyParams, ops: &mut Vec<WarpOp>) {
    let frame = m.frame;
    let ex = frame.ex;
    let ey = frame.ey;
    let bw = frame.bw;
    let fh = frame.fh;
    let protect_fh = PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_HEAD;

    let lm194 = m
        .face
        .landmarks_194
        .as_deref()
        .filter(|pts| pts.len() == 194 && pts.iter().flatten().all(|v| v.is_finite()));

    let fhh_t = (p.forehead_height / 100.0).clamp(-1.0, 1.0);
    if fhh_t.abs() > 1e-4 {
        let fh_center = lm194
            .map(|pts| pts[LM194_FOREHEAD_TOP])
            .unwrap_or_else(|| add2(m.eye_mid, mul(ey, -0.58 * fh)));
        ops.push(op_push(
            fh_center,
            0.65 * bw,
            0.36 * fh,
            mul(ey, -fhh_t * 0.085 * fh),
            protect_fh,
        ));
    }

    let fhw_t = (p.forehead_width / 100.0).clamp(-1.0, 1.0);
    if fhw_t.abs() > 1e-4 {
        let fh_l = lm194
            .map(|pts| pts[LM194_FOREHEAD_LEFT])
            .unwrap_or_else(|| add2(add2(m.eye_mid, mul(ey, -0.45 * fh)), mul(ex, -0.46 * bw)));
        let fh_r = lm194
            .map(|pts| pts[LM194_FOREHEAD_RIGHT])
            .unwrap_or_else(|| add2(add2(m.eye_mid, mul(ey, -0.45 * fh)), mul(ex, 0.46 * bw)));
        for (pt, sx, yaw) in [(fh_l, -1.0f32, frame.yaw_l), (fh_r, 1.0f32, frame.yaw_r)] {
            let sh = fhw_t * 0.048 * bw * yaw;
            ops.push(op_push(
                pt,
                0.34 * bw,
                0.28 * fh,
                mul(ex, sx * sh),
                protect_fh,
            ));
        }
    }
}
