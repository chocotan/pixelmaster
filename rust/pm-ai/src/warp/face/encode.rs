//! Shared Mode B op encoding, anatomical landmark indices, and precomputed face metrics.

use crate::warp::{add2, dot, len, mean_pts, mul, sub, FaceFrame, Motion, Protect, WarpOp};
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
pub(super) const LM_MOUTH_CORNER_R: usize = 61;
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

/// §1.1 gains are ordered negative, positive and applied before spatial weights.
#[inline]
pub(super) fn signed_gain(x: f32, negative: f32, positive: f32) -> f32 {
    x * if x < 0.0 { negative } else { positive }
}

#[inline]
pub(super) fn op_push(
    center: [f32; 2],
    rx: f32,
    ry: f32,
    delta: [f32; 2],
    protect: Protect,
) -> WarpOp {
    WarpOp::new(center, rx, ry, Motion::Push(delta), protect)
}

#[inline]
pub(super) fn op_scale(
    center: [f32; 2],
    rx: f32,
    ry: f32,
    strength: f32,
    protect: Protect,
) -> WarpOp {
    WarpOp::new(center, rx, ry, Motion::Scale(strength), protect)
}

/// §1.3 uses (x cos + y sin, -x sin + y cos), opposite Mode B's forward angle.
#[inline]
pub(super) fn feature_rotate(
    center: [f32; 2], rx: f32, ry: f32, angle: f32, protect: Protect,
) -> WarpOp {
    op_rotate(center, rx, ry, -angle, protect)
}

#[inline]
pub(super) fn op_rotate(
    center: [f32; 2],
    rx: f32,
    ry: f32,
    theta: f32,
    protect: Protect,
) -> WarpOp {
    WarpOp::new(center, rx, ry, Motion::Rotate(theta), protect)
}

#[inline]
pub(super) fn op_aniso_scale(
    center: [f32; 2],
    rx: f32,
    ry: f32,
    sx: f32,
    sy: f32,
    protect: Protect,
) -> WarpOp {
    WarpOp::new(center, rx, ry, Motion::Stretch([sx, sy]), protect)
}
