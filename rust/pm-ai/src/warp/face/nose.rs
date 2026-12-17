//! Nose sculpting Mode B warp op builders.

use super::encode::{
    op_push, op_scale, FaceMetrics, LM_NOSE_ALAR_L, LM_NOSE_ALAR_R, LM_NOSE_BRIDGE_LOWER,
    LM_NOSE_BRIDGE_UPPER, LM_NOSE_ROOT, LM_NOSE_TIP,
};
use crate::warp::{
    add2, mul, LiquifyParams, WarpOp, PROTECT_EYES, PROTECT_MOUTH, PROTECT_SEM_EYES,
    PROTECT_SEM_TEETH,
};

/// Section 2: Nose size & alar slimming (`nose_size`), with proportional bridge taper.
pub(super) fn collect_nose_size_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let nose_t = (p.nose_size / 100.0).clamp(-1.0, 1.0);
    if nose_t.abs() <= 1e-4 {
        return;
    }
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ex = frame.ex;
    let protect = PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH;

    ops.push(op_scale(
        frame.nose_center,
        0.92 * frame.nose_w,
        (0.62 * frame.nose_h).min(1.15 * m.nose_lip_gap),
        nose_t * 0.11 * frame.yaw_mid,
        protect,
    ));
    ops.push(op_scale(
        lm[LM_NOSE_BRIDGE_LOWER],
        0.65 * frame.nose_w,
        0.50 * frame.nose_h,
        nose_t * 0.045 * frame.yaw_mid,
        PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_EYES,
    ));

    let alar_shift_l = -nose_t * 0.075 * frame.nose_w * frame.yaw_l;
    let alar_shift_r = -nose_t * 0.075 * frame.nose_w * frame.yaw_r;
    ops.push(op_push(
        lm[LM_NOSE_ALAR_L],
        0.65 * frame.nose_w,
        0.48 * frame.nose_w,
        mul(ex, alar_shift_l),
        protect,
    ));
    ops.push(op_push(
        lm[LM_NOSE_ALAR_R],
        0.65 * frame.nose_w,
        0.48 * frame.nose_w,
        mul(ex, -alar_shift_r),
        protect,
    ));
}

/// Section 11: Extended Nose Geometry (`nose_len`, `nose_tip`, `nose_wing`, `nose_bridge`, `nose_root`).
pub(super) fn collect_nose_extended_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let lm = &m.face.landmarks;
    let frame = m.frame;
    let ex = frame.ex;
    let ey = frame.ey;
    let protect = PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH;

    let nl_t = (p.nose_len / 100.0).clamp(-1.0, 1.0);
    if nl_t.abs() > 1e-4 {
        ops.push(op_push(
            lm[LM_NOSE_TIP],
            0.80 * frame.nose_w,
            (0.72 * frame.nose_h).min(0.78 * m.nose_lip_gap),
            mul(ey, nl_t * 0.055 * frame.nose_h * frame.yaw_mid),
            protect,
        ));
    }

    let nt_t = (p.nose_tip / 100.0).clamp(-1.0, 1.0);
    if nt_t.abs() > 1e-4 {
        ops.push(op_scale(
            lm[LM_NOSE_TIP],
            0.60 * frame.nose_w,
            (0.52 * frame.nose_w).min(0.85 * m.nose_lip_gap),
            nt_t * 0.16 * frame.yaw_mid,
            protect,
        ));
    }

    let nw_t = (p.nose_wing / 100.0).clamp(-1.0, 1.0);
    if nw_t.abs() > 1e-4 {
        for (pt, sx, yaw) in [
            (lm[LM_NOSE_ALAR_L], -1.0f32, frame.yaw_l),
            (lm[LM_NOSE_ALAR_R], 1.0f32, frame.yaw_r),
        ] {
            let sh = nw_t * 0.078 * frame.nose_w * yaw;
            ops.push(op_push(
                pt,
                0.60 * frame.nose_w,
                0.48 * frame.nose_w,
                mul(ex, sx * sh),
                protect,
            ));
        }
    }

    let nb_t = (p.nose_bridge / 100.0).clamp(-1.0, 1.0);
    if nb_t.abs() > 1e-4 {
        let bridge_mid = mul(add2(lm[LM_NOSE_BRIDGE_UPPER], lm[LM_NOSE_BRIDGE_LOWER]), 0.5);
        let half_b = 0.28 * frame.nose_w;
        for (sx, yaw) in [(-1.0f32, frame.yaw_l), (1.0f32, frame.yaw_r)] {
            let pt = add2(bridge_mid, mul(ex, sx * half_b));
            let sh = nb_t * 0.080 * frame.nose_w * yaw;
            ops.push(op_push(
                pt,
                0.44 * frame.nose_w,
                0.52 * frame.nose_h,
                mul(ex, sx * sh),
                PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_EYES,
            ));
        }
    }

    let nr_t = (p.nose_root / 100.0).clamp(-1.0, 1.0);
    if nr_t.abs() > 1e-4 {
        // Positive `nose_root` narrows the nasal radix strictly inside the clearance between
        // `lm[72]` and inner eye corners `lm[39]`/`lm[89]`, reinforced by `PROTECT_SEM_EYES`.
        for (sx, gap, yaw) in [
            (-1.0f32, m.gap_radix_l, frame.yaw_l),
            (1.0f32, m.gap_radix_r, frame.yaw_r),
        ] {
            let rx = (0.48 * gap).min(0.22 * frame.nose_w).max(0.06 * frame.iod);
            let sh = (-nr_t * 0.16 * gap * yaw).clamp(-0.30 * rx, 0.30 * rx);
            let pt = add2(lm[LM_NOSE_ROOT], mul(ex, sx * 0.32 * gap));
            ops.push(op_push(
                pt,
                rx,
                0.30 * frame.nose_h,
                mul(ex, sx * sh),
                PROTECT_MOUTH | PROTECT_SEM_EYES,
            ));
        }
    }
}

/// Section 15b: Horizontal nasal column shift (`nose_shift`).
pub(super) fn collect_nose_shift_ops(
    m: &FaceMetrics<'_>,
    p: &LiquifyParams,
    ops: &mut Vec<WarpOp>,
) {
    let nsh_t = (p.nose_shift / 100.0).clamp(-1.0, 1.0);
    if nsh_t.abs() <= 1e-4 {
        return;
    }
    let lm = &m.face.landmarks;
    let frame = m.frame;
    // 3-station nasal column translates radix-to-tip cohesively without bending or lip leak.
    let base_dx = nsh_t * 0.048 * frame.iod * frame.yaw_mid;
    let bridge_rx =
        (0.62 * m.gap_radix_l.min(m.gap_radix_r)).clamp(0.28 * frame.nose_w, 0.50 * frame.nose_w);
    let stations = [
        (
            lm[LM_NOSE_BRIDGE_UPPER],
            0.65f32,
            bridge_rx,
            0.42 * frame.nose_h,
            PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_EYES | PROTECT_SEM_TEETH,
        ),
        (
            lm[LM_NOSE_BRIDGE_LOWER],
            0.90f32,
            0.64 * frame.nose_w,
            0.46 * frame.nose_h,
            PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_EYES | PROTECT_SEM_TEETH,
        ),
        (
            frame.nose_center,
            1.00f32,
            0.78 * frame.nose_w,
            (0.54 * frame.nose_h).min(0.80 * m.nose_lip_gap),
            PROTECT_EYES | PROTECT_MOUTH | PROTECT_SEM_TEETH,
        ),
    ];
    for (pt, w, rx, ry, pmask) in stations {
        ops.push(op_push(pt, rx, ry, mul(frame.ex, base_dx * w), pmask));
    }
}
