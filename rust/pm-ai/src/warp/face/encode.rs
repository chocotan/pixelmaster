//! Shared Mode B op encoding, anatomical landmark indices, and precomputed face metrics.

use crate::warp::{
    add2, dot, len, mean_pts, mul, sub, FaceFrame, WarpOp, NATIVE_HEADER_ROWS, NATIVE_MAX_OPS,
    NATIVE_MODE_SENTINEL, NATIVE_OP_ANISO_SCALE, NATIVE_OP_PUSH, NATIVE_OP_ROTATE, NATIVE_OP_SCALE,
};
use crate::Face;

// Local InsightFace 2D-106 landmark indices (kept self-contained per Wave-1 boundary).
pub(super) const LM_CHIN_TIP: usize = 0;
pub(super) const LM_CONTOUR_L_TEMPLE: usize = 1;
pub(super) const LM_CONTOUR_L_CHIN_2: usize = 5;
pub(super) const LM_CONTOUR_L_CHIN_4: usize = 7;
pub(super) const LM_CONTOUR_R_TEMPLE: usize = 17;
pub(super) const LM_CONTOUR_R_CHIN_2: usize = 21;
pub(super) const LM_CONTOUR_R_CHIN_4: usize = 23;

pub(super) const LM_L_EYE_BOT: usize = 33;
pub(super) const LM_L_EYE_OUTER: usize = 35;
pub(super) const LM_L_EYE_PUPIL: usize = 38;
pub(super) const LM_L_EYE_INNER: usize = 39;
pub(super) const LM_L_EYE_TOP: usize = 40;

pub(super) const LM_L_BROW_TAIL: usize = 43;
pub(super) const LM_L_BROW_OUTER_TOP: usize = 44;
pub(super) const LM_L_BROW_PEAK: usize = 45;
pub(super) const LM_L_BROW_HEAD: usize = 46;
pub(super) const LM_L_BROW_MID_BOT: usize = 49;

pub(super) const LM_MOUTH_CORNER_L: usize = 52;
pub(super) const LM_MOUTH_LOWER_CENTER: usize = 53;
pub(super) const LM_MOUTH_UPPER_INNER_L: usize = 55;
pub(super) const LM_MOUTH_UPPER_INNER_C: usize = 56;
pub(super) const LM_MOUTH_UPPER_INNER_R: usize = 57;
pub(super) const LM_MOUTH_INNER_BOT: usize = 60;
pub(super) const LM_MOUTH_CORNER_R: usize = 61;
pub(super) const LM_MOUTH_INNER_TOP: usize = 62;
pub(super) const LM_MOUTH_UPPER_OUTER_L: usize = 63;
pub(super) const LM_MOUTH_UPPER_OUTER_R: usize = 67;
pub(super) const LM_MOUTH_UPPER_OUTER_C: usize = 71;

pub(super) const LM_NOSE_ROOT: usize = 72;
pub(super) const LM_NOSE_BRIDGE_UPPER: usize = 73;
pub(super) const LM_NOSE_BRIDGE_LOWER: usize = 74;
pub(super) const LM_NOSE_ALAR_L: usize = 77;
pub(super) const LM_NOSE_SUBNASALE: usize = 80;
pub(super) const LM_NOSE_ALAR_R: usize = 83;
pub(super) const LM_NOSE_TIP: usize = 86;

pub(super) const LM_R_EYE_BOT: usize = 87;
pub(super) const LM_R_EYE_PUPIL: usize = 88;
pub(super) const LM_R_EYE_INNER: usize = 89;
pub(super) const LM_R_EYE_OUTER: usize = 93;
pub(super) const LM_R_EYE_TOP: usize = 94;

pub(super) const LM_R_BROW_HEAD: usize = 97;
pub(super) const LM_R_BROW_INNER_TOP: usize = 98;
pub(super) const LM_R_BROW_PEAK: usize = 99;
pub(super) const LM_R_BROW_TAIL: usize = 101;
pub(super) const LM_R_BROW_MID_BOT: usize = 104;

// Dense 194-point forehead arch anchors.
pub(super) const LM194_FOREHEAD_RIGHT: usize = 148;
pub(super) const LM194_FOREHEAD_TOP: usize = 153;
pub(super) const LM194_FOREHEAD_LEFT: usize = 158;

/// Precomputed anatomical clearances and midpoints shared across organ op builders.
pub(super) struct FaceMetrics<'a> {
    pub(super) face: &'a Face,
    pub(super) frame: &'a FaceFrame,
    pub(super) eye_mid: [f32; 2],
    pub(super) l_hw: f32,
    pub(super) r_hw: f32,
    pub(super) l_eh: f32,
    pub(super) r_eh: f32,
    pub(super) l_brow_gap: f32,
    pub(super) r_brow_gap: f32,
    pub(super) l_eye_brow_gap: f32,
    pub(super) r_eye_brow_gap: f32,
    pub(super) upper_lip_center: [f32; 2],
    pub(super) nose_lip_gap: f32,
    pub(super) gap_radix_l: f32,
    pub(super) gap_radix_r: f32,
    pub(super) mouth_apron_ry: f32,
    pub(super) l_brow_mid: [f32; 2],
    pub(super) r_brow_mid: [f32; 2],
}

impl<'a> FaceMetrics<'a> {
    pub(super) fn new(face: &'a Face, frame: &'a FaceFrame) -> Self {
        let lm = &face.landmarks;
        let ex = frame.ex;
        let ey = frame.ey;
        let iod = frame.iod;
        let hw_m = frame.mouth_half_w;

        let eye_mid = mul(add2(frame.le, frame.re), 0.5);
        let l_hw = (0.5 * len(sub(lm[LM_L_EYE_INNER], lm[LM_L_EYE_OUTER]))).max(0.16 * iod);
        let r_hw = (0.5 * len(sub(lm[LM_R_EYE_OUTER], lm[LM_R_EYE_INNER]))).max(0.16 * iod);
        let l_eh = (0.5 * dot(sub(lm[LM_L_EYE_BOT], lm[LM_L_EYE_TOP]), ey).abs()).max(0.06 * iod);
        let r_eh = (0.5 * dot(sub(lm[LM_R_EYE_BOT], lm[LM_R_EYE_TOP]), ey).abs()).max(0.06 * iod);

        let l_brow_top = mean_pts(lm, &[LM_L_BROW_OUTER_TOP, LM_L_BROW_PEAK]);
        let r_brow_top = mean_pts(lm, &[LM_R_BROW_INNER_TOP, LM_R_BROW_PEAK]);
        let l_brow_gap = dot(sub(lm[LM_L_EYE_TOP], l_brow_top), ey).max(0.10 * iod);
        let r_brow_gap = dot(sub(lm[LM_R_EYE_TOP], r_brow_top), ey).max(0.10 * iod);
        let l_eye_brow_gap = dot(sub(frame.le, l_brow_top), ey).max(0.5 * l_hw);
        let r_eye_brow_gap = dot(sub(frame.re, r_brow_top), ey).max(0.5 * r_hw);

        let upper_lip_center = mean_pts(
            lm,
            &[LM_MOUTH_UPPER_OUTER_L, LM_MOUTH_UPPER_OUTER_C, LM_MOUTH_UPPER_OUTER_R],
        );
        let nose_lip_gap = dot(sub(upper_lip_center, lm[LM_NOSE_TIP]), ey).max(0.18 * frame.nose_h);
        let gap_radix_l = dot(sub(lm[LM_NOSE_ROOT], lm[LM_L_EYE_INNER]), ex).max(0.08 * iod);
        let gap_radix_r = dot(sub(lm[LM_R_EYE_INNER], lm[LM_NOSE_ROOT]), ex).max(0.08 * iod);

        let mouth_nose_gap = dot(sub(frame.mouth_center, lm[LM_NOSE_SUBNASALE]), ey).max(0.55 * hw_m);
        let mouth_chin_gap = dot(sub(lm[LM_CHIN_TIP], frame.mouth_center), ey).max(0.55 * hw_m);
        let mouth_apron_ry =
            (0.85 * mouth_nose_gap.min(mouth_chin_gap)).clamp(0.55 * hw_m, 1.35 * hw_m);

        let l_brow_mid = mean_pts(lm, &[LM_L_BROW_PEAK, LM_L_BROW_MID_BOT]);
        let r_brow_mid = mean_pts(lm, &[LM_R_BROW_PEAK, LM_R_BROW_MID_BOT]);

        Self {
            face,
            frame,
            eye_mid,
            l_hw,
            r_hw,
            l_eh,
            r_eh,
            l_brow_gap,
            r_brow_gap,
            l_eye_brow_gap,
            r_eye_brow_gap,
            upper_lip_center,
            nose_lip_gap,
            gap_radix_l,
            gap_radix_r,
            mouth_apron_ry,
            l_brow_mid,
            r_brow_mid,
        }
    }
}

/// Bilateral left/right independent signed control (`(master + side) / 100` clamped to `[-1, 1]`).
#[inline]
pub(super) fn lr_signed(master: f32, left: f32, right: f32) -> (f32, f32) {
    (
        ((master + left) / 100.0).clamp(-1.0, 1.0),
        ((master + right) / 100.0).clamp(-1.0, 1.0),
    )
}

/// Bilateral left/right independent positive control (`(master + side) / 100` clamped to `[0, 1]`).
#[inline]
pub(super) fn lr_pos(master: f32, left: f32, right: f32) -> (f32, f32) {
    (
        ((master + left) / 100.0).clamp(0.0, 1.0),
        ((master + right) / 100.0).clamp(0.0, 1.0),
    )
}

#[inline]
pub(super) fn op_push(
    center: [f32; 2],
    rx: f32,
    ry: f32,
    delta: [f32; 2],
    protect_mask: u32,
) -> WarpOp {
    WarpOp {
        kind: NATIVE_OP_PUSH,
        center,
        rx,
        ry,
        dx_or_strength: delta[0],
        dy: delta[1],
        protect_mask,
    }
}

#[inline]
pub(super) fn op_scale(
    center: [f32; 2],
    rx: f32,
    ry: f32,
    strength: f32,
    protect_mask: u32,
) -> WarpOp {
    WarpOp {
        kind: NATIVE_OP_SCALE,
        center,
        rx,
        ry,
        dx_or_strength: strength,
        dy: 0.0,
        protect_mask,
    }
}

#[inline]
pub(super) fn op_rotate(
    center: [f32; 2],
    rx: f32,
    ry: f32,
    theta: f32,
    protect_mask: u32,
) -> WarpOp {
    WarpOp {
        kind: NATIVE_OP_ROTATE,
        center,
        rx,
        ry,
        dx_or_strength: theta,
        dy: 0.0,
        protect_mask,
    }
}

#[inline]
pub(super) fn op_aniso_scale(
    center: [f32; 2],
    rx: f32,
    ry: f32,
    sx: f32,
    sy: f32,
    protect_mask: u32,
) -> WarpOp {
    WarpOp {
        kind: NATIVE_OP_ANISO_SCALE,
        center,
        rx,
        ry,
        dx_or_strength: sx,
        dy: sy,
        protect_mask,
    }
}

pub(in crate::warp) fn encode_native_ops_table(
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
        NATIVE_MODE_SENTINEL,
        ops.len().min(NATIVE_MAX_OPS) as f32,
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

    for (idx, op) in ops.iter().take(NATIVE_MAX_OPS).enumerate() {
        let row = NATIVE_HEADER_ROWS + idx * 2;
        table[row] = [
            op.kind,
            op.center[0] / sw,
            op.center[1] / sh,
            op.protect_mask as f32,
        ];
        if (op.kind - NATIVE_OP_PUSH).abs() < 0.5 {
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
