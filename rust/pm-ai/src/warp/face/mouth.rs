//! Mouth, lips, smile, gum reduction, and 3D smile Mode B warp op builders.

use super::encode::{
    lr_pos, op_push, op_rotate, op_scale, FaceMetrics, LM_MOUTH_CORNER_L, LM_MOUTH_CORNER_R,
    LM_MOUTH_INNER_BOT, LM_MOUTH_INNER_TOP, LM_MOUTH_LOWER_CENTER, LM_MOUTH_UPPER_INNER_C,
    LM_MOUTH_UPPER_INNER_L, LM_MOUTH_UPPER_INNER_R,
};
use crate::warp::{
    add2, dot, mul, sub, LiquifyParams, WarpOp, PROTECT_EYES, PROTECT_MOUTH, PROTECT_NOSE,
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
            m_size_t * 0.19 * frame.yaw_mid,
            protect_m,
        ));
    }

    let m_width_t = (p.mouth_width / 100.0).clamp(-1.0, 1.0);
    if m_width_t.abs() > 1e-4 {
        let ex = frame.ex;
        let shift_l = m_width_t * 0.17 * hw_m * frame.yaw_l;
        let shift_r = m_width_t * 0.17 * hw_m * frame.yaw_r;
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
        // 3-station horizontal chain translates lips + teeth cohesively without frown bowing.
        let base_dy = -mp_t * 0.032 * frame.fh * frame.yaw_mid;
        for (pt, w) in [
            (lm[LM_MOUTH_CORNER_L], 0.85 * frame.yaw_l),
            (frame.mouth_center, 1.0),
            (lm[LM_MOUTH_CORNER_R], 0.85 * frame.yaw_r),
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
            mul(ey, -ul_t * 0.34 * hh_m * frame.yaw_mid),
            PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH,
        ));
    }

    let ll_t = (p.lower_lip / 100.0).clamp(-1.0, 1.0);
    if ll_t.abs() > 1e-4 {
        ops.push(op_push(
            lm[LM_MOUTH_LOWER_CENTER],
            1.05 * hw_m,
            (2.10 * hh_m).max(0.55 * hw_m),
            mul(ey, ll_t * 0.38 * hh_m * frame.yaw_mid),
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

/// Section 15c: Horizontal `mouth_shift` and rotational `mouth_tilt`.
/// (`mouth_m`, `philtrum`, `mid_face`, `lower_face`, `short_face` run via `uv_mesh.rs`.)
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
        let base_dx = msh_t * 0.052 * frame.iod * frame.yaw_mid;
        for (pt, w) in [
            (lm[LM_MOUTH_CORNER_L], 0.85 * frame.yaw_l),
            (frame.mouth_center, 1.0),
            (lm[LM_MOUTH_CORNER_R], 0.85 * frame.yaw_r),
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
        ops.push(op_rotate(
            frame.mouth_center,
            1.80 * hw_m,
            (2.40 * hh_m).max(0.95 * hw_m),
            mti_t * 0.11 * frame.yaw_mid,
            protect_m,
        ));
    }
}

/// Section 16: Gum-exposure reduction (`gum_reduce` + L/R), smoothly gated off when mouth is closed.
pub(super) fn collect_gum_reduce_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let (gr_l, gr_r) = lr_pos(p.gum_reduce, p.gum_reduce_left, p.gum_reduce_right);
    if gr_l <= 1e-4 && gr_r <= 1e-4 {
        return;
    }
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ey = frame.ey;
    let iod = frame.iod;
    let mouth_open = dot(sub(lm[LM_MOUTH_INNER_BOT], lm[LM_MOUTH_INNER_TOP]), ey).max(0.0);
    let open_gate = ((mouth_open - 0.025 * iod) / (0.075 * iod)).clamp(0.0, 1.0);
    let open_w = open_gate * open_gate * (3.0 - 2.0 * open_gate);
    if open_w <= 1e-4 {
        return;
    }

    let protect_gum = PROTECT_EYES | PROTECT_NOSE | PROTECT_SEM_TEETH | PROTECT_SEM_HEAD;
    let mid_w = 0.5 * (gr_l + gr_r);
    for (g_t, pt, yaw) in [
        (gr_l, lm[LM_MOUTH_UPPER_INNER_L], frame.yaw_l),
        (mid_w, lm[LM_MOUTH_UPPER_INNER_C], frame.yaw_mid),
        (gr_r, lm[LM_MOUTH_UPPER_INNER_R], frame.yaw_r),
    ] {
        if g_t <= 1e-4 {
            continue;
        }
        let drop = (g_t * open_w * 0.042 * iod * yaw).min(0.45 * mouth_open);
        let c = sub(pt, mul(ey, 0.14 * frame.mouth_half_h));
        ops.push(op_push(
            c,
            0.62 * frame.mouth_half_w,
            (0.85 * frame.mouth_half_h).max(0.10 * iod),
            mul(ey, drop),
            protect_gum,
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
