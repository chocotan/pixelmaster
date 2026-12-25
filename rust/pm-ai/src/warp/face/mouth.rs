//! Mouth, lips, smile, and 3D smile Mode B warp op builders.

use super::encode::{
    feature_rotate, op_push, op_scale, signed_gain, FaceMetrics, LM_MOUTH_CORNER_L, LM_MOUTH_CORNER_R,
    LM_MOUTH_LOWER_CENTER,
};
use crate::warp::{
    add2, len, mul, sub, LiquifyParams, WarpOp, PROTECT_EYES, PROTECT_MOUTH, PROTECT_NOSE,
    PROTECT_SEM_HEAD, PROTECT_SEM_TEETH,
};

/// Section 7: Mouth size & width (`mouth_size`, `mouth_width`) with semantic teeth & head lock.
pub(super) fn collect_mouth_basic_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let hw_m = frame.mouth_half_w;
    let hh_m = frame.mouth_half_h;
    let protect_m = PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;

    let m_size_t = (p.mouth_size / 100.0).clamp(-1.0, 1.0);
    if m_size_t.abs() > 1e-4 {
        ops.push(op_scale(
            frame.mouth_center,
            1.85 * hw_m,
            (2.60 * hh_m).max(0.95 * hw_m),
            signed_gain(m_size_t, 1.0, 0.600000978) * 0.09 * frame.yaw_mid,
            protect_m,
        ));
    }

    let m_width_t = (p.mouth_width / 100.0).clamp(-1.0, 1.0);
    if m_width_t.abs() > 1e-4 {
        let ex = frame.ex;
        // The corner push uses the lip pair weight; support rings require 1003.
        let d = m_width_t * 0.400000989;
        let shift_l = d * 0.5 * hw_m * frame.yaw_l;
        let shift_r = d * 0.5 * hw_m * frame.yaw_r;
        let rx_m = 0.85 * hw_m;
        let ry_m = (1.60 * hh_m).max(0.62 * hw_m);
        ops.push(op_push(
            add2(lm[LM_MOUTH_CORNER_L], mul(ex, -0.14 * hw_m)),
            rx_m,
            ry_m,
            mul(ex, -shift_l),
            protect_m,
        ));
        ops.push(op_push(
            add2(lm[LM_MOUTH_CORNER_R], mul(ex, 0.14 * hw_m)),
            rx_m,
            ry_m,
            mul(ex, shift_r),
            protect_m,
        ));
    }
}

/// Section 12: Extended Mouth & Expression (`mouth_pos`, `upper_lip`, `lower_lip`, `smile`).
pub(super) fn collect_mouth_extended_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ex = frame.ex;
    let ey = frame.ey;
    let hw_m = frame.mouth_half_w;
    let hh_m = frame.mouth_half_h;

    let mp_t = (p.mouth_pos / 100.0).clamp(-1.0, 1.0);
    if mp_t.abs() > 1e-4 {
        // The nose-to-upper-lip clearance approximates |a₀|; a₀ points up.
        let base_dy = -mp_t * 0.150000095 * m.nose_lip_gap * frame.yaw_mid;
        for (pt, w) in [
            (lm[LM_MOUTH_CORNER_L], 0.5 * frame.yaw_l),
            (frame.mouth_center, 0.8),
            (lm[LM_MOUTH_CORNER_R], 0.5 * frame.yaw_r),
        ] {
            ops.push(op_push(
                pt,
                1.10 * hw_m,
                m.mouth_apron_ry,
                mul(ey, base_dy * w),
                PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_HEAD,
            ));
        }
    }

    let ul_t = (p.upper_lip / 100.0).clamp(-1.0, 1.0);
    if ul_t.abs() > 1e-4 {
        ops.push(op_push(
            m.upper_lip_center,
            1.05 * hw_m,
            (1.55 * hh_m).max(0.45 * hw_m),
            mul(ey, -signed_gain(ul_t, 0.28, 0.12) * hh_m * frame.yaw_mid),
            PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH,
        ));
    }

    let ll_t = (p.lower_lip / 100.0).clamp(-1.0, 1.0);
    if ll_t.abs() > 1e-4 {
        ops.push(op_push(
            lm[LM_MOUTH_LOWER_CENTER],
            1.05 * hw_m,
            (2.10 * hh_m).max(0.55 * hw_m),
            mul(ey, signed_gain(ll_t, 0.26, 0.18) * hh_m * frame.yaw_mid),
            PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD,
        ));
    }

    let sm_t = (p.smile / 100.0).clamp(0.0, 1.0);
    if sm_t > 1e-4 {
        // Outward-shifted commissure lifts locked away from exposed dental arch (`PROTECT_SEM_TEETH`),
        // paired with a gentle zygomatic cheek-apple follow to avoid a pinched corner hook.
        let protect_sm = PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;
        let protect_cheek =
            PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;
        for (corner, sx, yaw) in [
            (lm[LM_MOUTH_CORNER_L], -1.0f32, frame.yaw_l),
            (lm[LM_MOUTH_CORNER_R], 1.0f32, frame.yaw_r),
        ] {
            let lift = sm_t * 0.105 * hw_m * yaw;
            let out = sm_t * 0.048 * hw_m * yaw;
            let c_corner = add2(corner, mul(ex, sx * 0.14 * hw_m));
            let d = add2(mul(ex, sx * out), mul(ey, -lift));
            ops.push(op_push(
                c_corner,
                0.62 * hw_m,
                (1.35 * hh_m).max(0.46 * hw_m),
                d,
                protect_sm,
            ));
            let c_cheek = add2(
                corner,
                add2(mul(ex, sx * 0.45 * hw_m), mul(ey, -0.38 * hw_m)),
            );
            let d_cheek = add2(mul(ex, sx * 0.22 * out), mul(ey, -0.32 * lift));
            ops.push(op_push(c_cheek, 0.85 * hw_m, 0.75 * hw_m, d_cheek, protect_cheek));
        }
    }
}

/// F40 uses upper-lip thickness, independent of the positive UV field.
pub(super) fn collect_negative_m_ops(m: &FaceMetrics<'_>, p: &LiquifyParams, ops: &mut Vec<WarpOp>) {
    let weight = (-p.mouth_m / 100.0).clamp(0.0, 1.0) * 1.5;
    if weight == 0.0 {
        return;
    }
    let protect = PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;
    if let Some(pts) = m.face.landmarks_194.as_deref().filter(|pts| {
        pts.len() == crate::anatomy::lm194::TOTAL && pts.iter().flatten().all(|x| x.is_finite())
    }) {
        // Prepared Q74..107 correspond to raw points 73..106.
        let thickness = sub(pts[98], pts[78]);
        let h = len(thickness);
        let width = len(sub(pts[83], pts[73]));
        let gap = (0.5 * (h + len(sub(pts[89], pts[104])))).min(width / 4.50001);
        if gap > 0.0 {
            let open = len(sub(pts[98], pts[104])) > 0.05 * gap;
            let delta = mul(thickness, weight / 6.0);
            // Use F40 weights at the native lip anchors. Closed lips share the seam.
            for (i, gain) in [(74, -0.25), (75, -0.32), (77, 0.22), (78, -0.25),
                (79, 0.22), (81, -0.32), (82, -0.25)]
            {
                let rx = len(sub(pts[i + 1], pts[i - 1])) * 0.5;
                ops.push(op_push(pts[i], rx, h, mul(delta, gain), protect));
            }
            for (i, gain) in [(96, 0.12), (97, -0.2), (98, -0.22), (99, -0.2), (100, 0.12)] {
                let center = if open { pts[i] } else { mul(add2(pts[i], pts[202 - i]), 0.5) };
                let ry = if open { h.min(len(sub(pts[i], pts[202 - i]))) } else { h };
                let rx = len(sub(pts[i + 1], pts[i - 1])) * 0.5;
                ops.push(op_push(center, rx, ry, mul(delta, gain), protect));
            }
            for (corner, jaw, wing) in [(73, 116, 63), (83, 134, 70)] {
                // Q188/208 are the second thirds from the jaw to the nasolabial arc.
                let support = mul(add2(pts[jaw], add2(pts[corner], pts[wing])), 1.0 / 3.0);
                let shift = mul(sub(support, pts[corner]), weight * 0.1 / 9.0);
                ops.push(op_push(pts[corner], len(sub(pts[corner], pts[corner + 1])), h, shift, protect));
            }
            return;
        }
    }
    let frame = m.frame;
    let hw = frame.mouth_half_w;
    let hh = frame.mouth_half_h;
    let delta = mul(frame.ey, weight * hh / 6.0);
    for (offset, gain) in [(0.0, -frame.yaw_mid), (-0.36, frame.yaw_l), (0.36, frame.yaw_r)] {
        ops.push(op_push(
            add2(m.upper_lip_center, mul(frame.ex, offset * hw)),
            0.36 * hw,
            hh,
            mul(delta, gain),
            PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD,
        ));
    }
}

/// Section 15c: Horizontal `mouth_shift` and rotational `mouth_tilt`.
pub(super) fn collect_mouth_shift_tilt_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let hw_m = frame.mouth_half_w;
    let hh_m = frame.mouth_half_h;
    let protect_m = PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_HEAD;

    let msh_t = (p.mouth_shift / 100.0).clamp(-1.0, 1.0);
    if msh_t.abs() > 1e-4 {
        let base_dx = msh_t * 0.150000095 * m.nose_lip_gap * frame.yaw_mid;
        for (pt, w) in [
            (lm[LM_MOUTH_CORNER_L], 1.2 * frame.yaw_l),
            (frame.mouth_center, 1.2),
            (lm[LM_MOUTH_CORNER_R], 1.2 * frame.yaw_r),
        ] {
            ops.push(op_push(
                pt,
                1.10 * hw_m,
                m.mouth_apron_ry,
                mul(frame.ex, base_dx * w),
                protect_m,
            ));
        }
    }

    let mti_t = (p.mouth_tilt / 100.0).clamp(-1.0, 1.0);
    if mti_t.abs() > 1e-4 {
        ops.push(feature_rotate(
            frame.mouth_center,
            1.80 * hw_m,
            (2.40 * hh_m).max(0.95 * hw_m),
            -mti_t * 0.192499995 * frame.yaw_mid,
            protect_m,
        ));
    }
}

/// Section 19: 3D Smile (`smile_3d`), volumetric commissure + apple-cheek lift, teeth strictly locked.
pub(super) fn collect_smile_3d_ops(m: &FaceMetrics<'_>, p: &LiquifyParams, ops: &mut Vec<WarpOp>) {
    let s3d = (p.smile_3d / 100.0).clamp(0.0, 1.0);
    if s3d <= 1e-4 {
        return;
    }
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ex = frame.ex;
    let ey = frame.ey;
    let hw_m = frame.mouth_half_w;
    let hh_m = frame.mouth_half_h;
    let protect_s3d = PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;
    let protect_apple =
        PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;

    for (corner_lm, sx, yaw) in [
        (lm[LM_MOUTH_CORNER_L], -1.0f32, frame.yaw_l),
        (lm[LM_MOUTH_CORNER_R], 1.0f32, frame.yaw_r),
    ] {
        // Outward-shifted mouth corner upward + slight lateral volumetric pull.
        let corner = add2(corner_lm, mul(ex, sx * 0.16 * hw_m));
        let d_corner = add2(
            mul(ey, -s3d * 0.125 * hw_m * yaw),
            mul(ex, sx * s3d * 0.065 * hw_m * yaw),
        );
        ops.push(op_push(
            corner,
            0.64 * hw_m,
            (1.40 * hh_m).max(0.48 * hw_m),
            d_corner,
            protect_s3d,
        ));
        // Volumetric apple-cheek upward lift for natural 3D smile expression.
        let apple = add2(
            add2(m.eye_mid, mul(ey, 0.36 * frame.fh)),
            mul(ex, sx * 0.34 * frame.bw),
        );
        ops.push(op_push(
            apple,
            0.28 * frame.bw,
            0.24 * frame.fh,
            mul(ey, -s3d * 0.028 * frame.fh * yaw),
            protect_apple,
        ));
    }
}
