//! Locally-supported Mode B facial contour and submental push op builders.

use super::encode::{
    op_push, LM_CHIN_TIP, LM_CONTOUR_L_CHIN_2, LM_CONTOUR_L_CHIN_4, LM_CONTOUR_L_TEMPLE,
    LM_CONTOUR_R_CHIN_2, LM_CONTOUR_R_CHIN_4, LM_CONTOUR_R_TEMPLE, LM_L_BROW_TAIL, LM_L_EYE_INNER,
    LM_NOSE_BRIDGE_UPPER, LM_R_BROW_TAIL, LM_R_EYE_INNER,
};
use crate::warp::{
    add2, chin_sharp_pushes, dot, len, mean_pts, mul, split_strength_pair, sub, FaceFrame,
    LiquifyParams, WarpOp, PROTECT_EYES, PROTECT_MOUTH, PROTECT_NOSE,
};
use crate::Face;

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
    w_qg: f32,
    w_hg: f32,
    w_fw: f32,
    w_tp: f32,
    w_sxb: f32,
    w_cl: f32,
}

fn contour_normal(
    ex: [f32; 2],
    ey: [f32; 2],
    p_prev: [f32; 2],
    p_next: [f32; 2],
    is_left: bool,
    blend: f32,
) -> [f32; 2] {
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
}

/// Collect smooth, locally-supported Mode B (`Local_WarpTranslate` `OP_PUSH`)
/// facial contour ops (`face_slim`, `v_face`, `chin_len`, `chin_sharp`, `quangu`,
/// `hegu`, `face_width`, `temple`, `dianxiaba`, `shouxiaba`, `sym_liquify`) with
/// built-in two-sided eye/nose/mouth organ protection (`USE_MASK_SRC_PROTECT`).
///
/// Using overlapping vertically-elongated push kernels instead of Rigid MLS allows
/// true non-rigid horizontal cheek/jaw compression with zero background warping,
/// zero rigid-length-lock bulging, and full organ protection.
pub(super) fn collect_contour_push_ops(
    face: &Face,
    frame: &FaceFrame,
    p: &LiquifyParams,
) -> Vec<WarpOp> {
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
    let (v_l, v_r) = split_strength_pair(p.v_face, p.v_face_left, p.v_face_right);
    let cl_t = (p.chin_len / 100.0).clamp(-1.0, 1.0);
    let (qg_l, qg_r) = split_strength_pair(p.quangu, p.quangu_left, p.quangu_right);
    let (hg_l, hg_r) = split_strength_pair(p.hegu, p.hegu_left, p.hegu_right);
    let (fw_l, fw_r) = split_strength_pair(p.face_width, p.face_width_left, p.face_width_right);
    let (tp_l, tp_r) = split_strength_pair(p.temple, p.temple_left, p.temple_right);
    let sym_t = (p.sym_liquify / 100.0).clamp(0.0, 1.0);

    // Calibrated amplitudes account for smooth constructive overlap across adjacent contour
    // stations while keeping the displacement Jacobian strictly fold-free (det(J) > 0.55)
    // and preserving a smooth convex oval jawline even at full slider extent (100).
    let slim_amp = slim_t * 0.024 * bw;
    let small_in_amp = small_t * 0.017 * bw;
    let cl_amp = cl_t * 0.032 * fh;
    let mut chin_amp = cl_amp;
    let mut side_chin_amp = cl_amp;
    if p.dianxiaba != 0.0 {
        let dxb_amp = (p.dianxiaba / 100.0).clamp(-1.0, 1.0) * 0.034 * fh;
        chin_amp += dxb_amp;
        side_chin_amp += dxb_amp * 0.90;
    }

    let inner_mid = mul(add2(lm[LM_L_EYE_INNER], lm[LM_R_EYE_INNER]), 0.5);
    let midline = add2(mul(inner_mid, 0.6), mul(lm[LM_NOSE_BRIDGE_UPPER], 0.4));
    let protect = PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH;

    // Anatomical temple lies above lm[1]/lm[17] at outer brow tail height (lm[43]/lm[101]).
    let l_brow_dy = dot(sub(lm[LM_CONTOUR_L_TEMPLE], lm[LM_L_BROW_TAIL]), ey).max(0.06 * fh);
    let r_brow_dy = dot(sub(lm[LM_CONTOUR_R_TEMPLE], lm[LM_R_BROW_TAIL]), ey).max(0.06 * fh);
    let temple_l = add2(lm[LM_CONTOUR_L_TEMPLE], mul(ey, -0.95 * l_brow_dy));
    let temple_r = add2(lm[LM_CONTOUR_R_TEMPLE], mul(ey, -0.95 * r_brow_dy));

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
            w_slim: 0.00, w_v: 0.00, w_small: 0.40, w_qg: 0.05, w_hg: 0.00, w_fw: 0.35, w_tp: 1.00, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            pt_l: mean_pts(lm, &[9, 10]), pt_r: mean_pts(lm, &[25, 26]),
            sym_l: [9, 10], sym_r: [25, 26],
            l_prev: 1, l_next: 11, r_prev: 17, r_next: 27,
            rx_bw: 0.25, ry_fh: 0.19, normal_blend: 0.00,
            w_slim: 0.06, w_v: 0.00, w_small: 0.65, w_qg: 1.00, w_hg: 0.00, w_fw: 0.72, w_tp: 0.25, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            pt_l: mean_pts(lm, &[11, 12]), pt_r: mean_pts(lm, &[27, 28]),
            sym_l: [11, 12], sym_r: [27, 28],
            l_prev: 10, l_next: 13, r_prev: 26, r_next: 29,
            rx_bw: 0.25, ry_fh: 0.20, normal_blend: 0.05,
            w_slim: 0.26, w_v: 0.04, w_small: 0.85, w_qg: 0.62, w_hg: 0.05, w_fw: 0.90, w_tp: 0.00, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            pt_l: mean_pts(lm, &[13, 14]), pt_r: mean_pts(lm, &[29, 30]),
            sym_l: [13, 14], sym_r: [29, 30],
            l_prev: 12, l_next: 15, r_prev: 28, r_next: 31,
            rx_bw: 0.26, ry_fh: 0.21, normal_blend: 0.12,
            w_slim: 0.62, w_v: 0.22, w_small: 0.95, w_qg: 0.15, w_hg: 0.38, w_fw: 0.95, w_tp: 0.00, w_sxb: 0.00, w_cl: 0.00,
        },
        Station {
            pt_l: mean_pts(lm, &[15, 16]), pt_r: mean_pts(lm, &[31, 32]),
            sym_l: [15, 16], sym_r: [31, 32],
            l_prev: 14, l_next: 2, r_prev: 30, r_next: 18,
            rx_bw: 0.26, ry_fh: 0.22, normal_blend: 0.20,
            w_slim: 0.96, w_v: 0.60, w_small: 1.00, w_qg: 0.00, w_hg: 1.00, w_fw: 0.80, w_tp: 0.00, w_sxb: 0.05, w_cl: 0.06,
        },
        Station {
            pt_l: mean_pts(lm, &[2, 3]), pt_r: mean_pts(lm, &[18, 19]),
            sym_l: [2, 3], sym_r: [18, 19],
            l_prev: 16, l_next: 4, r_prev: 32, r_next: 20,
            rx_bw: 0.26, ry_fh: 0.22, normal_blend: 0.24,
            w_slim: 1.00, w_v: 0.95, w_small: 0.90, w_qg: 0.00, w_hg: 0.82, w_fw: 0.55, w_tp: 0.00, w_sxb: 0.35, w_cl: 0.22,
        },
        Station {
            pt_l: mean_pts(lm, &[4, 5, 6]), pt_r: mean_pts(lm, &[20, 21, 22]),
            sym_l: [4, 6], sym_r: [20, 22],
            l_prev: 3, l_next: 7, r_prev: 19, r_next: 23,
            rx_bw: 0.26, ry_fh: 0.20, normal_blend: 0.22,
            w_slim: 0.56, w_v: 0.88, w_small: 0.68, w_qg: 0.00, w_hg: 0.24, w_fw: 0.25, w_tp: 0.00, w_sxb: 0.95, w_cl: 0.52,
        },
    ];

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

        let mut base_in = slim_amp * st.w_slim + small_in_amp * st.w_small;
        if p.shouxiaba != 0.0 {
            base_in += (p.shouxiaba / 100.0).clamp(-1.0, 1.0) * 0.028 * bw * st.w_sxb;
        }
        let inward = |v: f32, qg: f32, hg: f32, fw: f32, tp: f32| {
            base_in + v * 0.025 * bw * st.w_v
                - qg * 0.026 * bw * st.w_qg
                - hg * 0.025 * bw * st.w_hg
                - fw * 0.028 * bw * st.w_fw
                - tp * 0.032 * bw * st.w_tp
        };
        let in_l = inward(v_l, qg_l, hg_l, fw_l, tp_l) * frame.left_scale + sym_in_l;
        let in_r = inward(v_r, qg_r, hg_r, fw_r, tp_r) * frame.right_scale + sym_in_r;

        let dy_chin = side_chin_amp * st.w_cl - small_t * 0.015 * fh * (st.w_cl * 1.4);
        let dir_l = contour_normal(ex, ey, lm[st.l_prev], lm[st.l_next], true, st.normal_blend);
        let dir_r = contour_normal(ex, ey, lm[st.r_prev], lm[st.r_next], false, st.normal_blend);

        let dl = add2(mul(dir_l, in_l), mul(ey, dy_chin));
        if dl[0].hypot(dl[1]) > 0.25 {
            ops.push(op_push(st.pt_l, st.rx_bw * bw, st.ry_fh * fh, dl, protect));
        }

        let dr = add2(mul(dir_r, in_r), mul(ey, dy_chin));
        if dr[0].hypot(dr[1]) > 0.25 {
            ops.push(op_push(st.pt_r, st.rx_bw * bw, st.ry_fh * fh, dr, protect));
        }
    }

    for push in chin_sharp_pushes(face, frame, p) {
        ops.push(op_push(push.center, push.radius, push.radius, push.delta, protect));
    }

    let chin_dy = chin_amp - small_t * 0.022 * fh - slim_t * 0.008 * fh;
    if chin_dy.abs() > 0.25 {
        ops.push(op_push(lm[LM_CHIN_TIP], 0.44 * bw, 0.30 * fh, mul(ey, chin_dy), protect));
    }

    // Submental double-chin contour tuck (`double_chin`, 0..100):
    // Gently lifts sagging submental fullness directly beneath the lower jawline & chin tip
    // upward toward the mandible while strictly locking mouth/lips via `PROTECT_MOUTH`.
    let dc_t = (p.double_chin / 100.0).clamp(0.0, 1.0);
    if dc_t > 1e-4 {
        let lift_c = dc_t * 0.062 * fh;
        let sub_c = add2(lm[LM_CHIN_TIP], mul(ey, 0.12 * fh));
        ops.push(op_push(sub_c, 0.36 * bw, 0.24 * fh, mul(ey, -lift_c), protect));
        let sub_l = add2(
            mul(add2(lm[LM_CONTOUR_L_CHIN_2], lm[LM_CONTOUR_L_CHIN_4]), 0.5),
            mul(ey, 0.09 * fh),
        );
        let sub_r = add2(
            mul(add2(lm[LM_CONTOUR_R_CHIN_2], lm[LM_CONTOUR_R_CHIN_4]), 0.5),
            mul(ey, 0.09 * fh),
        );
        let dl_sub = add2(mul(ey, -lift_c * 0.78), mul(ex, dc_t * 0.020 * bw));
        let dr_sub = add2(mul(ey, -lift_c * 0.78), mul(ex, -dc_t * 0.020 * bw));
        ops.push(op_push(sub_l, 0.28 * bw, 0.20 * fh, dl_sub, protect));
        ops.push(op_push(sub_r, 0.28 * bw, 0.20 * fh, dr_sub, protect));
    }

    ops
}
