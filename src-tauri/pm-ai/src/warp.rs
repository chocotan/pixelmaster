//! Landmark-derived facial reshape kernels for the GPU/CPU warp pipeline.
//! Uses InsightFace 2D-106 topology and an eye-aligned face coordinate frame,
//! porting PixCake's `EyeRefine_Liquid`, `Local_Warp` (Scale & Translate),
//! and `USE_MASK_SRC_PROTECT` anatomical feature protection.

use crate::Face;
use anyhow::{bail, Result};
use pm_render_contract::MAX_WARP_ANCHORS;

/// Sentinel stored in `row[0]` of a 64-row face slot to select PixCake
/// analytic multi-stage deformation in `pm_u4_warp_build`. Any test passing
/// raw `[dst_u, dst_v, src_u, src_v]` UV pairs (`>= 0.0`) keeps MLS mode.
pub const PIXCAKE_MODE_SENTINEL: f32 = -10.0;
pub const PIXCAKE_HEADER_ROWS: usize = 4;
pub const PIXCAKE_MAX_OPS: usize = 28;
pub const PIXCAKE_OP_SCALE: f32 = 1.0;
pub const PIXCAKE_OP_PUSH: f32 = 2.0;

pub const PROTECT_NONE: u32 = 0;
pub const PROTECT_EYES: u32 = 1 << 0;
pub const PROTECT_NOSE: u32 = 1 << 1;
pub const PROTECT_MOUTH: u32 = 1 << 2;
pub const PROTECT_SOFT_65: u32 = 1 << 3;

/// Fixed-layout metadata passed to the worker. `anchor_count` remains the actual
/// number of rows; the native bridge pads this table to Halide's 4x512 input.
#[derive(Clone, Debug, PartialEq)]
pub struct WarpAnchorTable {
    pub anchor_count: u32,
    pub rgba_f32: Vec<u8>,
}

impl WarpAnchorTable {
    pub fn from_anchors<I>(anchors: I) -> Result<Self>
    where
        I: IntoIterator<Item = ([f32; 2], [f32; 2])>,
    {
        let mut rgba_f32 = Vec::new();
        let mut anchor_count = 0u32;
        for (origin, target) in anchors {
            if anchor_count >= MAX_WARP_ANCHORS {
                bail!("warp anchor capacity exceeds {MAX_WARP_ANCHORS}");
            }
            let row = [origin[0], origin[1], target[0], target[1]];
            if !row.into_iter().all(f32::is_finite) {
                bail!("warp anchor metadata contains a non-finite coordinate");
            }
            for value in row {
                rgba_f32.extend_from_slice(&value.to_le_bytes());
            }
            anchor_count += 1;
        }
        Ok(Self {
            anchor_count,
            rgba_f32,
        })
    }
}

/// Facial reshape params (all -100..100), matching `PmReshape` layout order.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LiquifyParams {
    pub face_slim: f32,
    pub face_small: f32,
    pub v_face: f32,
    pub chin_len: f32,
    pub chin_sharp: f32,
    pub eye_size: f32,
    pub eye_dist: f32,
    pub nose_size: f32,
    pub mouth_size: f32,
    pub mouth_width: f32,
    pub body_slim: f32,
}

impl LiquifyParams {
    pub fn any_active(&self) -> bool {
        [
            self.face_slim,
            self.face_small,
            self.v_face,
            self.chin_len,
            self.chin_sharp,
            self.eye_size,
            self.eye_dist,
            self.nose_size,
            self.mouth_size,
            self.mouth_width,
            self.body_slim,
        ]
        .iter()
        .any(|v| v.abs() > 0.01)
    }
}

fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

fn sub(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn add2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn mul(a: [f32; 2], s: f32) -> [f32; 2] {
    [a[0] * s, a[1] * s]
}

fn len(v: [f32; 2]) -> f32 {
    v[0].hypot(v[1])
}

fn mean_pts(lm: &[[f32; 2]], indices: &[usize]) -> [f32; 2] {
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let n = indices.len().max(1) as f32;
    for &i in indices {
        sx += lm[i][0];
        sy += lm[i][1];
    }
    [sx / n, sy / n]
}

#[derive(Clone, Copy, Debug)]
struct FaceFrame {
    ex: [f32; 2],
    ey: [f32; 2],
    le: [f32; 2],
    re: [f32; 2],
    iod: f32,
    bw: f32,
    fh: f32,
    left_scale: f32,
    right_scale: f32,
    chin_tip: [f32; 2],
    mouth_center: [f32; 2],
    mouth_half_w: f32,
    mouth_half_h: f32,
    nose_center: [f32; 2],
    nose_w: f32,
    nose_h: f32,
    face_center: [f32; 2],
    prot_eyes: [f32; 4],  // [cx_px, cy_px, rx_px, ry_px]
    prot_nose: [f32; 4],
    prot_mouth: [f32; 4],
}

impl FaceFrame {
    fn from_face(face: &Face) -> Option<Self> {
        if face.landmarks.len() != 106
            || !face
                .landmarks
                .iter()
                .flatten()
                .chain(face.kps.iter().flatten())
                .all(|v| v.is_finite())
        {
            return None;
        }
        let lm = &face.landmarks;

        let l_corners = mul(add2(lm[35], lm[39]), 0.5);
        let l_lids = mul(add2(lm[40], lm[33]), 0.5);
        let le = add2(mul(lm[38], 0.5), mul(add2(l_corners, l_lids), 0.25));

        let r_corners = mul(add2(lm[89], lm[93]), 0.5);
        let r_lids = mul(add2(lm[94], lm[87]), 0.5);
        let re = add2(mul(lm[88], 0.5), mul(add2(r_corners, r_lids), 0.25));

        let eye_vec = sub(re, le);
        let iod = len(eye_vec);
        if !iod.is_finite() || iod < 2.0 {
            return None;
        }
        let ex = [eye_vec[0] / iod, eye_vec[1] / iod];
        let ey = [-ex[1], ex[0]];

        let eye_mid = mul(add2(le, re), 0.5);
        let to_local = |p: [f32; 2]| -> [f32; 2] {
            let d = sub(p, eye_mid);
            [dot(d, ex), dot(d, ey)]
        };
        let to_world = |lx: f32, ly: f32| -> [f32; 2] {
            add2(eye_mid, add2(mul(ex, lx), mul(ey, ly)))
        };

        let inner_mid = mul(add2(lm[39], lm[89]), 0.5);
        let midline = add2(mul(inner_mid, 0.6), mul(lm[73], 0.4));

        const LEFT_CONTOUR: [usize; 11] = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3];
        const RIGHT_CONTOUR: [usize; 11] = [17, 25, 26, 27, 28, 29, 30, 31, 32, 18, 19];

        let mut w_left = 0.5 * iod;
        for i in LEFT_CONTOUR {
            w_left = w_left.max(dot(sub(midline, lm[i]), ex));
        }
        let mut w_right = 0.5 * iod;
        for i in RIGHT_CONTOUR {
            w_right = w_right.max(dot(sub(lm[i], midline), ex));
        }
        let bw = (w_left + w_right).max(1.4 * iod);
        if !bw.is_finite() || bw < 4.0 {
            return None;
        }
        let half_bw = 0.5 * bw;
        let left_scale = (w_left / half_bw).clamp(0.45, 1.35);
        let right_scale = (w_right / half_bw).clamp(0.45, 1.35);

        let chin_tip = mean_pts(lm, &[8, 0, 24]);
        let fh_eyes_chin = dot(sub(chin_tip, eye_mid), ey).max(0.75 * iod);
        let fh = (fh_eyes_chin * 1.38).max(bw * 0.95);

        let mouth_center = mean_pts(lm, &[52, 61, 66, 62]);
        let mouth_half_w = (0.5 * len(sub(lm[61], lm[52]))).max(0.22 * iod);
        let mouth_half_h = (0.5 * dot(sub(lm[53], lm[63]), ey).abs()).max(0.08 * iod);

        let nose_center = mul(add2(lm[86], mul(add2(lm[78], lm[84]), 0.5)), 0.5);
        let nose_w = len(sub(lm[83], lm[77])).max(0.28 * iod);
        let nose_h = dot(sub(lm[80], lm[72]), ey).abs().max(0.35 * iod);

        let face_center = add2(mul(lm[73], 0.45), mul(lm[86], 0.55));

        // Protect zone 0: both eyes, eyebrows, and upper nasal radix.
        let (mut ex0, mut ex1, mut ey0, mut ey1) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for i in (33..=51).chain([72, 75, 81]).chain(87..=105) {
            let [lx, ly] = to_local(lm[i]);
            ex0 = ex0.min(lx);
            ex1 = ex1.max(lx);
            ey0 = ey0.min(ly);
            ey1 = ey1.max(ly);
        }
        let pe_c = to_world(0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1));
        let pe_rx = (0.5 * (ex1 - ex0) * 1.14).clamp(0.45 * iod, 0.44 * bw);
        let pe_ry = (0.5 * (ey1 - ey0) * 1.16).clamp(0.14 * fh, 0.26 * fh);

        // Protect zone 1: nose bridge, tip, and alar wings, ending safely above upper lip.
        let (mut nx0, mut nx1, mut ny0, mut ny1) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for i in [73, 74, 76, 77, 78, 79, 80, 82, 83, 84, 85, 86] {
            let [lx, ly] = to_local(lm[i]);
            nx0 = nx0.min(lx);
            nx1 = nx1.max(lx);
            ny0 = ny0.min(ly);
            ny1 = ny1.max(ly);
        }
        let upper_lip_y = to_local(mean_pts(lm, &[63, 71, 67]))[1];
        let pn_cy_l = 0.5 * (ny0 + ny1);
        let gap_to_lip = (upper_lip_y - pn_cy_l).max(0.25 * nose_h);
        let pn_c = to_world(0.5 * (nx0 + nx1), pn_cy_l);
        let pn_rx = (0.5 * (nx1 - nx0) * 1.15).clamp(0.45 * nose_w, 0.32 * bw);
        let pn_ry = (0.5 * (ny1 - ny0) * 1.14)
            .min(0.84 * gap_to_lip)
            .clamp(0.25 * nose_h, 0.30 * fh);

        // Protect zone 2: mouth and lips, capped inside jaw contour and below septum.
        let (mut mx0, mut mx1, mut my0, mut my1) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for i in 52..=71 {
            let [lx, ly] = to_local(lm[i]);
            mx0 = mx0.min(lx);
            mx1 = mx1.max(lx);
            my0 = my0.min(ly);
            my1 = my1.max(ly);
        }
        let mc_l = [0.5 * (mx0 + mx1), 0.5 * (my0 + my1)];
        let cheek_clear_l = dot(sub(to_world(mc_l[0], mc_l[1]), mean_pts(lm, &[15, 16])), ex).abs();
        let cheek_clear_r = dot(sub(mean_pts(lm, &[31, 32]), to_world(mc_l[0], mc_l[1])), ex).abs();
        let cheek_clear = cheek_clear_l.min(cheek_clear_r).max(mouth_half_w);
        let nose_bottom_y = to_local(lm[80])[1];
        let up_clear = (mc_l[1] - nose_bottom_y).max(mouth_half_h);
        let pm_c = to_world(mc_l[0], mc_l[1]);
        let pm_rx = (0.5 * (mx1 - mx0) * 1.18)
            .min(0.68 * cheek_clear)
            .max(0.88 * mouth_half_w);
        let pm_ry = (0.5 * (my1 - my0) * 1.24)
            .min(0.82 * up_clear)
            .max(1.05 * mouth_half_h);

        Some(Self {
            ex,
            ey,
            le,
            re,
            iod,
            bw,
            fh,
            left_scale,
            right_scale,
            chin_tip,
            mouth_center,
            mouth_half_w,
            mouth_half_h,
            nose_center,
            nose_w,
            nose_h,
            face_center,
            prot_eyes: [pe_c[0], pe_c[1], pe_rx, pe_ry],
            prot_nose: [pn_c[0], pn_c[1], pn_rx, pn_ry],
            prot_mouth: [pm_c[0], pm_c[1], pm_rx, pm_ry],
        })
    }
}

#[derive(Clone, Copy)]
struct WarpOp {
    kind: f32,
    center: [f32; 2],
    rx: f32,
    ry: f32,
    dx_or_strength: f32,
    dy: f32,
    protect_mask: u32,
}

fn collect_pixcake_ops(face: &Face, frame: &FaceFrame, p: &LiquifyParams) -> Vec<WarpOp> {
    let lm = &face.landmarks;
    let ex = frame.ex;
    let ey = frame.ey;
    let bw = frame.bw;
    let fh = frame.fh;
    let iod = frame.iod;
    let mut ops = Vec::with_capacity(26);

    let push_op = |ops: &mut Vec<WarpOp>, op: WarpOp| {
        if ops.len() < PIXCAKE_MAX_OPS {
            ops.push(op);
        }
    };

    // Order in BACKWARD lookup evaluation:
    // 1. Global `face_small` first so downstream local ops evaluate near unshifted landmarks.
    let small_t = (p.face_small / 100.0).clamp(-1.0, 1.0);
    if small_t.abs() > 1e-4 {
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.face_center,
                rx: 0.78 * bw,
                ry: 0.72 * fh,
                dx_or_strength: -small_t * 0.135,
                dy: 0.0,
                protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SOFT_65,
            },
        );
    }

    // 2. Cheek & masseter slimming (`face_slim`) along left & right jawlines.
    let slim_t = (p.face_slim / 100.0).clamp(-1.0, 1.0);
    if slim_t.abs() > 1e-4 {
        let base = slim_t * 0.032 * bw;
        let rx_l = 0.32 * bw * frame.left_scale;
        let rx_r = 0.32 * bw * frame.right_scale;
        let protect = PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH;
        let left_nodes = [
            (mean_pts(lm, &[12, 13]), 0.55f32, -0.10f32, 0.22 * fh),
            (mean_pts(lm, &[15, 16]), 1.00f32, -0.18f32, 0.25 * fh),
            (mean_pts(lm, &[2, 3]), 0.65f32, -0.12f32, 0.22 * fh),
        ];
        for (center, wx, wy, ry) in left_nodes {
            let d = add2(mul(ex, base * frame.left_scale * wx), mul(ey, base * wy));
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center,
                    rx: rx_l,
                    ry,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: protect,
                },
            );
        }
        let right_nodes = [
            (mean_pts(lm, &[28, 29]), 0.55f32, -0.10f32, 0.22 * fh),
            (mean_pts(lm, &[31, 32]), 1.00f32, -0.18f32, 0.25 * fh),
            (mean_pts(lm, &[19, 20]), 0.65f32, -0.12f32, 0.22 * fh),
        ];
        for (center, wx, wy, ry) in right_nodes {
            let d = add2(mul(ex, -base * frame.right_scale * wx), mul(ey, base * wy));
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center,
                    rx: rx_r,
                    ry,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: protect,
                },
            );
        }
    }

    // 3. Lower jaw tapering (`v_face`) from jaw angle toward chin flank.
    let v_t = (p.v_face / 100.0).clamp(-1.0, 1.0);
    if v_t.abs() > 1e-4 {
        let base = v_t * 0.032 * bw;
        let rx_l = 0.28 * bw * frame.left_scale;
        let rx_r = 0.28 * bw * frame.right_scale;
        let protect = PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH;
        let left_v = [
            (mean_pts(lm, &[2, 3]), 0.80f32, -0.22f32),
            (mean_pts(lm, &[4, 5]), 0.85f32, -0.18f32),
        ];
        for (center, wx, wy) in left_v {
            let d = add2(mul(ex, base * frame.left_scale * wx), mul(ey, base * wy));
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center,
                    rx: rx_l,
                    ry: 0.20 * fh,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: protect,
                },
            );
        }
        let right_v = [
            (mean_pts(lm, &[19, 20]), 0.80f32, -0.22f32),
            (mean_pts(lm, &[21, 22]), 0.85f32, -0.18f32),
        ];
        for (center, wx, wy) in right_v {
            let d = add2(mul(ex, -base * frame.right_scale * wx), mul(ey, base * wy));
            push_op(
                &mut ops,
                WarpOp {
                    kind: PIXCAKE_OP_PUSH,
                    center,
                    rx: rx_r,
                    ry: 0.20 * fh,
                    dx_or_strength: d[0],
                    dy: d[1],
                    protect_mask: protect,
                },
            );
        }
    }

    // 4. Chin length (`chin_len`).
    let chin_len_t = (p.chin_len / 100.0).clamp(-1.0, 1.0);
    if chin_len_t.abs() > 1e-4 {
        let center = add2(mul(frame.chin_tip, 0.78), mul(lm[53], 0.22));
        let d = mul(ey, chin_len_t * 0.055 * fh);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center,
                rx: 0.42 * bw,
                ry: 0.28 * fh,
                dx_or_strength: d[0],
                dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH,
            },
        );
    }

    // 5. Chin sharpness (`chin_sharp`): narrow flanks & subtly sculpt chin tip.
    let sharp_t = (p.chin_sharp / 100.0).clamp(-1.0, 1.0);
    if sharp_t.abs() > 1e-4 {
        let base_w = sharp_t * 0.036 * bw;
        let protect = PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH;
        let dl = mul(ex, base_w * frame.left_scale);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: mean_pts(lm, &[5, 6]),
                rx: 0.24 * bw,
                ry: 0.18 * fh,
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: protect,
            },
        );
        let dr = mul(ex, -base_w * frame.right_scale);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: mean_pts(lm, &[21, 22]),
                rx: 0.24 * bw,
                ry: 0.18 * fh,
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: protect,
            },
        );
        let dt = mul(ey, sharp_t * 0.025 * fh);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: frame.chin_tip,
                rx: 0.24 * bw,
                ry: 0.16 * fh,
                dx_or_strength: dt[0],
                dy: dt[1],
                protect_mask: protect,
            },
        );
    }

    // 6. Nose size & alar slimming (`nose_size`).
    let nose_t = (p.nose_size / 100.0).clamp(-1.0, 1.0);
    if nose_t.abs() > 1e-4 {
        let protect = PROTECT_EYES | PROTECT_MOUTH;
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.nose_center,
                rx: 0.92 * frame.nose_w,
                ry: 0.62 * frame.nose_h,
                dx_or_strength: nose_t * 0.14,
                dy: 0.0,
                protect_mask: protect,
            },
        );
        let alar_shift = -nose_t * 0.075 * frame.nose_w;
        let dl = mul(ex, alar_shift);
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
        let dr = mul(ex, -alar_shift);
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

    // 7. Mouth size & width (`mouth_size`, `mouth_width`).
    let m_size_t = (p.mouth_size / 100.0).clamp(-1.0, 1.0);
    if m_size_t.abs() > 1e-4 {
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.mouth_center,
                rx: 1.45 * frame.mouth_half_w,
                ry: (2.10 * frame.mouth_half_h).max(0.65 * frame.mouth_half_w),
                dx_or_strength: m_size_t * 0.16,
                dy: 0.0,
                protect_mask: PROTECT_EYES | PROTECT_NOSE,
            },
        );
    }
    let m_width_t = (p.mouth_width / 100.0).clamp(-1.0, 1.0);
    if m_width_t.abs() > 1e-4 {
        let shift = m_width_t * 0.14 * frame.mouth_half_w;
        let rx_m = 0.85 * frame.mouth_half_w;
        let ry_m = (1.50 * frame.mouth_half_h).max(0.55 * frame.mouth_half_w);
        let dl = mul(ex, -shift);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: lm[52],
                rx: rx_m,
                ry: ry_m,
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: PROTECT_EYES | PROTECT_NOSE,
            },
        );
        let dr = mul(ex, shift);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: lm[61],
                rx: rx_m,
                ry: ry_m,
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: PROTECT_EYES | PROTECT_NOSE,
            },
        );
    }

    // 8. Eye distance (`eye_dist`): move eyeball & lids smoothly before eye magnification.
    let ed_t = (p.eye_dist / 100.0).clamp(-1.0, 1.0);
    if ed_t.abs() > 1e-4 {
        let shift = ed_t * 0.055 * iod;
        let dl = mul(ex, -shift);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: frame.le,
                rx: 0.48 * iod,
                ry: 0.38 * iod,
                dx_or_strength: dl[0],
                dy: dl[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            },
        );
        let dr = mul(ex, shift);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: frame.re,
                rx: 0.48 * iod,
                ry: 0.38 * iod,
                dx_or_strength: dr[0],
                dy: dr[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            },
        );
    }

    // 9. Eye enlargement (`eye_size`, `EyeRefine_Liquid.frag`) centered on original pupils.
    let es_t = (p.eye_size / 100.0).clamp(-1.0, 1.0);
    if es_t.abs() > 1e-4 {
        let l_hw = 0.5 * len(sub(lm[39], lm[35]));
        let l_brow = mean_pts(lm, &[44, 45]);
        let l_gap = dot(sub(frame.le, l_brow), ey).max(0.5 * l_hw);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.le,
                rx: (1.50 * l_hw).clamp(0.24 * iod, 0.44 * iod),
                ry: (1.18 * l_hw).min(1.02 * l_gap).clamp(0.18 * iod, 0.36 * iod),
                dx_or_strength: es_t * 0.16,
                dy: 0.0,
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            },
        );

        let r_hw = 0.5 * len(sub(lm[93], lm[89]));
        let r_brow = mean_pts(lm, &[98, 99]);
        let r_gap = dot(sub(frame.re, r_brow), ey).max(0.5 * r_hw);
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.re,
                rx: (1.50 * r_hw).clamp(0.24 * iod, 0.44 * iod),
                ry: (1.18 * r_hw).min(1.02 * r_gap).clamp(0.18 * iod, 0.36 * iod),
                dx_or_strength: es_t * 0.16,
                dy: 0.0,
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            },
        );
    }

    ops
}

fn encode_pixcake_ops_table(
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
        if op.kind < 1.5 {
            table[row + 1] = [
                op.rx / min_ext,
                op.ry / min_ext,
                op.dx_or_strength,
                0.0,
            ];
        } else {
            table[row + 1] = [
                op.rx / min_ext,
                op.ry / min_ext,
                op.dx_or_strength / min_ext,
                op.dy / min_ext,
            ];
        }
    }
    table
}

/// Build the 64-row Halide geometry sidecar block (`[f32; 4] x 64`) for one face
/// using PixCake `EyeRefine_Liquid` + `Local_Warp` kernels and protection zones.
pub fn build_geometry_table(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> [[f32; 4]; 64] {
    if !p.any_active() || source_width == 0 || source_height == 0 {
        return [[0.0f32; 4]; 64];
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return [[0.0f32; 4]; 64];
    };
    let ops = collect_pixcake_ops(face, &frame, p);
    encode_pixcake_ops_table(
        &ops,
        frame.ex,
        [frame.prot_eyes, frame.prot_nose, frame.prot_mouth],
        source_width,
        source_height,
    )
}

/// Build a 64-row Halide body-contour warp block from `PoseInstance` COCO-17
/// keypoints (`Sapiens2` / `YOLOv8` open pose producer) driving smooth
/// `PIXCAKE_OP_PUSH` waist/hip/thigh sculpting (`-100..100`).
pub fn build_body_geometry_table(
    pose: &crate::pose::PoseInstance,
    body_slim: f32,
    source_width: u32,
    source_height: u32,
) -> [[f32; 4]; 64] {
    let strength = (body_slim / 100.0).clamp(-1.0, 1.0) * pose.reliability.clamp(0.0, 1.0);
    if strength.abs() <= 1e-4 || source_width == 0 || source_height == 0 {
        return [[0.0f32; 4]; 64];
    }
    let kp = &pose.keypoints;
    // COCO-17 indices: 5=LShoulder, 6=RShoulder, 11=LHip, 12=RHip, 13=LKnee, 14=RKnee.
    let valid_kp = |idx: usize| -> Option<[f32; 2]> {
        let k = kp[idx];
        (k[2] > 0.20 && k[0].is_finite() && k[1].is_finite()).then_some([k[0], k[1]])
    };
    let (Some(ls), Some(rs), Some(lh), Some(rh)) =
        (valid_kp(5), valid_kp(6), valid_kp(11), valid_kp(12))
    else {
        return [[0.0f32; 4]; 64];
    };
    let mid_sh = mul(add2(ls, rs), 0.5);
    let mid_hip = mul(add2(lh, rh), 0.5);
    let spine = sub(mid_hip, mid_sh);
    let torso_h = len(spine);
    let sh_w = len(sub(rs, ls));
    let hip_w = len(sub(rh, lh));
    if !torso_h.is_finite() || torso_h < 8.0 || !sh_w.is_finite() || !hip_w.is_finite() {
        return [[0.0f32; 4]; 64];
    }
    // Orthonormal frame aligned with torso axis.
    let down = [spine[0] / torso_h, spine[1] / torso_h];
    let right = [-down[1], down[0]];
    let body_w = sh_w.max(hip_w).max(torso_h * 0.35);

    let mut ops = Vec::with_capacity(6);
    let push_pair = |ops: &mut Vec<WarpOp>, center_mid: [f32; 2], half_span: f32, ry: f32, push_frac: f32| {
        let rx = (half_span * 1.15).max(8.0);
        let ry = ry.max(8.0);
        for side in [-1.0f32, 1.0f32] {
            let edge_pt = add2(center_mid, mul(right, side * half_span));
            // Inward contour move when body_slim > 0; negative widens smoothly.
            let delta = mul(right, -side * push_frac * body_w * strength);
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: edge_pt,
                rx,
                ry,
                dx_or_strength: delta[0],
                dy: delta[1],
                protect_mask: PROTECT_NONE,
            });
        }
    };

    // Waist band (62% from mid-shoulder to mid-hip).
    let waist_mid = add2(mid_sh, mul(spine, 0.62));
    let waist_half = 0.5 * (sh_w * 0.42 + hip_w * 0.58);
    push_pair(&mut ops, waist_mid, waist_half * 1.05, torso_h * 0.34, 0.085);

    // Hip band.
    push_pair(&mut ops, mid_hip, hip_w * 0.62, torso_h * 0.30, 0.070);

    // Optional upper thigh narrowing when knees are detected.
    if let (Some(lk), Some(rk)) = (valid_kp(13), valid_kp(14)) {
        let thigh_l = mul(add2(lh, lk), 0.5);
        let thigh_r = mul(add2(rh, rk), 0.5);
        let thigh_mid = mul(add2(thigh_l, thigh_r), 0.5);
        let thigh_half = (0.5 * len(sub(thigh_r, thigh_l))).max(hip_w * 0.36);
        let thigh_len = len(sub(thigh_mid, mid_hip)).max(torso_h * 0.35);
        push_pair(&mut ops, thigh_mid, thigh_half * 1.08, thigh_len * 0.55, 0.055);
    }

    // Protect head/face center (COCO nose = 0) from unintended torso pulls.
    let head_zone = valid_kp(0)
        .map(|nose| [nose[0], nose[1], body_w * 0.40, body_w * 0.45])
        .unwrap_or([0.0; 4]);
    encode_pixcake_ops_table(
        &ops,
        right,
        [head_zone, [0.0; 4], [0.0; 4]],
        source_width,
        source_height,
    )
}

/// Evaluate PixCake's analytical forward landmark displacement `(origin, target)` pairs
/// for diagnostics and unit tests; active GPU/CPU warp uses [`build_geometry_table`].
pub fn build_anchors(face: &Face, p: &LiquifyParams) -> Vec<([f32; 2], [f32; 2])> {
    if !p.any_active() {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let ops = collect_pixcake_ops(face, &frame, p);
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
        let pt = lm[i];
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
            if op.kind < 1.5 {
                let edge = 1.0 - r2;
                let forward_s = op.dx_or_strength * edge * edge * keep;
                shifted = add2(shifted, mul(dvec, forward_s));
            } else {
                let d_local = [
                    dot([op.dx_or_strength, op.dy], frame.ex) / op.rx.max(1e-3),
                    dot([op.dx_or_strength, op.dy], frame.ey) / op.ry.max(1e-3),
                ];
                let edge = 1.0 - r2;
                let msq = (u - d_local[0]).powi(2) + (v - d_local[1]).powi(2);
                let factor = (edge / (msq + edge + 1e-6)).powi(2) * keep;
                shifted = add2(shifted, mul([op.dx_or_strength, op.dy], factor));
            }
        }
        disp[i] = sub(shifted, pt);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_face(point_count: usize) -> Face {
        let mut landmarks = vec![[500.0, 560.0]; point_count];
        if point_count == 106 {
            for pt in &mut landmarks[33..=42] {
                *pt = [435.0, 470.0];
            }
            for pt in &mut landmarks[43..=51] {
                *pt = [435.0, 428.0];
            }
            for pt in &mut landmarks[52..=71] {
                *pt = [500.0, 645.0];
            }
            for pt in &mut landmarks[72..=86] {
                *pt = [500.0, 565.0];
            }
            for pt in &mut landmarks[87..=96] {
                *pt = [565.0, 470.0];
            }
            for pt in &mut landmarks[97..=105] {
                *pt = [565.0, 428.0];
            }
            landmarks[1] = [360.0, 460.0];
            landmarks[9] = [360.0, 490.0];
            landmarks[10] = [361.0, 510.0];
            landmarks[11] = [363.0, 525.0];
            landmarks[12] = [365.0, 540.0];
            landmarks[13] = [370.0, 560.0];
            landmarks[14] = [376.0, 585.0];
            landmarks[15] = [382.0, 610.0];
            landmarks[16] = [392.0, 635.0];
            landmarks[2] = [405.0, 660.0];
            landmarks[3] = [418.0, 682.0];
            landmarks[4] = [431.0, 700.0];
            landmarks[5] = [445.0, 715.0];
            landmarks[6] = [462.0, 730.0];
            landmarks[7] = [474.0, 740.0];
            landmarks[8] = [485.0, 748.0];
            landmarks[0] = [500.0, 752.0];
            landmarks[24] = [515.0, 748.0];
            landmarks[23] = [526.0, 740.0];
            landmarks[22] = [538.0, 730.0];
            landmarks[21] = [555.0, 715.0];
            landmarks[20] = [569.0, 700.0];
            landmarks[19] = [595.0, 660.0];
            landmarks[18] = [601.0, 648.0];
            landmarks[32] = [608.0, 635.0];
            landmarks[31] = [618.0, 610.0];
            landmarks[30] = [624.0, 585.0];
            landmarks[29] = [630.0, 560.0];
            landmarks[28] = [635.0, 540.0];
            landmarks[27] = [637.0, 525.0];
            landmarks[26] = [639.0, 510.0];
            landmarks[25] = [640.0, 490.0];
            landmarks[17] = [640.0, 460.0];

            // Left eye & brow
            landmarks[35] = [405.0, 470.0];
            landmarks[39] = [465.0, 470.0];
            landmarks[40] = [435.0, 456.0];
            landmarks[33] = [435.0, 482.0];
            landmarks[38] = [435.0, 470.0];
            landmarks[43] = [398.0, 434.0];
            landmarks[44] = [408.0, 430.0];
            landmarks[45] = [435.0, 425.0];
            landmarks[46] = [465.0, 432.0];

            // Right eye & brow
            landmarks[89] = [535.0, 470.0];
            landmarks[93] = [595.0, 470.0];
            landmarks[94] = [565.0, 456.0];
            landmarks[87] = [565.0, 482.0];
            landmarks[88] = [565.0, 470.0];
            landmarks[97] = [535.0, 432.0];
            landmarks[98] = [565.0, 425.0];
            landmarks[99] = [592.0, 430.0];
            landmarks[101] = [602.0, 434.0];

            // Nose
            landmarks[72] = [500.0, 465.0];
            landmarks[73] = [500.0, 505.0];
            landmarks[74] = [500.0, 540.0];
            landmarks[86] = [500.0, 565.0];
            landmarks[77] = [465.0, 580.0];
            landmarks[78] = [480.0, 588.0];
            landmarks[80] = [500.0, 594.0];
            landmarks[84] = [520.0, 588.0];
            landmarks[83] = [535.0, 580.0];

            // Mouth
            landmarks[52] = [455.0, 645.0];
            landmarks[61] = [545.0, 645.0];
            landmarks[63] = [490.0, 632.0];
            landmarks[71] = [500.0, 634.0];
            landmarks[67] = [510.0, 632.0];
            landmarks[66] = [485.0, 645.0];
            landmarks[62] = [515.0, 645.0];
            landmarks[53] = [500.0, 668.0];
        }
        Face {
            bbox: [360.0, 380.0, 640.0, 760.0],
            score: 0.99,
            kps: [
                [435.0, 470.0],
                [565.0, 470.0],
                [500.0, 565.0],
                [455.0, 645.0],
                [545.0, 645.0],
            ],
            landmarks,
            skin_tone: [0.55, 0.50, 0.45],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    #[test]
    fn geometry_table_encodes_pixcake_ops_within_budget_and_rotates_with_face() {
        let face = synthetic_face(106);
        let all_active = LiquifyParams {
            face_slim: 60.0,
            face_small: 30.0,
            v_face: 50.0,
            chin_len: 40.0,
            chin_sharp: 35.0,
            eye_size: 50.0,
            eye_dist: -25.0,
            nose_size: -45.0,
            mouth_size: 30.0,
            mouth_width: -20.0,
            body_slim: 0.0,
        };
        let table = build_geometry_table(&face, &all_active, 1000, 1200);
        assert_eq!(table[0][0], PIXCAKE_MODE_SENTINEL);
        let op_count = table[0][1] as usize;
        assert!(op_count >= 18 && op_count <= PIXCAKE_MAX_OPS);
        assert!((table[0][2] - 1.0).abs() < 1e-4 && table[0][3].abs() < 1e-4);

        let mut rotated = face.clone();
        let angle = 0.55f32;
        let (s, c) = angle.sin_cos();
        for pt in &mut rotated.landmarks {
            let dx = pt[0] - 500.0;
            let dy = pt[1] - 500.0;
            *pt = [500.0 + dx * c - dy * s, 500.0 + dx * s + dy * c];
        }
        let rot_table = build_geometry_table(&rotated, &all_active, 1000, 1200);
        assert_eq!(rot_table[0][1] as usize, op_count);
        assert!((rot_table[0][2] - c).abs() < 1e-3 && (rot_table[0][3] - s).abs() < 1e-3);
        assert!(rot_table.iter().flatten().all(|v| v.is_finite()));
    }

    #[test]
    fn inactive_or_invalid_faces_emit_identity_table() {
        let zero = LiquifyParams::default();
        assert_eq!(
            build_geometry_table(&synthetic_face(106), &zero, 1000, 1000)[0][0],
            0.0
        );
        let active = LiquifyParams {
            face_slim: 50.0,
            ..LiquifyParams::default()
        };
        assert_eq!(
            build_geometry_table(&synthetic_face(99), &active, 1000, 1000)[0][0],
            0.0
        );
        let mut nan_face = synthetic_face(106);
        nan_face.landmarks[38][0] = f32::NAN;
        assert_eq!(
            build_geometry_table(&nan_face, &active, 1000, 1000)[0][0],
            0.0
        );
    }

    #[test]
    fn face_slim_moves_jaw_and_pins_mouth_eyes_nose() {
        let face = synthetic_face(106);
        let params = LiquifyParams {
            face_slim: 80.0,
            ..LiquifyParams::default()
        };
        let anchors = build_anchors(&face, &params);
        let find_shift = |pt: [f32; 2]| -> [f32; 2] {
            anchors
                .iter()
                .find(|(o, _)| (o[0] - pt[0]).abs() < 1e-3 && (o[1] - pt[1]).abs() < 1e-3)
                .map(|(o, t)| [t[0] - o[0], t[1] - o[1]])
                .unwrap_or([0.0, 0.0])
        };

        let left_jaw = find_shift(face.landmarks[15]);
        let right_jaw = find_shift(face.landmarks[31]);
        assert!(left_jaw[0] > 5.0, "left masseter moves inward: {left_jaw:?}");
        assert!(right_jaw[0] < -5.0, "right masseter moves inward: {right_jaw:?}");
        assert!(left_jaw[1] < 0.0, "masseter lifts mildly upward");

        // Internal features must remain completely protected against jaw dragging.
        for &idx in &[38usize, 88, 52, 61, 77, 83, 86] {
            let shift = find_shift(face.landmarks[idx]);
            assert!(
                shift[0].hypot(shift[1]) < 0.5,
                "protected landmark {idx} moved unexpectedly under face_slim: {shift:?}"
            );
        }
    }

    #[test]
    fn each_control_behaves_anatomically_and_stays_bounded() {
        let face = synthetic_face(106);
        let nose = LiquifyParams {
            nose_size: -80.0,
            ..LiquifyParams::default()
        };
        let table = build_geometry_table(&face, &nose, 1000, 1000);
        assert_eq!(table[0][1] as usize, 3);
        let anchors = build_anchors(&face, &nose);
        let find_shift = |pt: [f32; 2]| -> [f32; 2] {
            anchors
                .iter()
                .find(|(o, _)| (o[0] - pt[0]).abs() < 1e-3 && (o[1] - pt[1]).abs() < 1e-3)
                .map(|(o, t)| [t[0] - o[0], t[1] - o[1]])
                .unwrap_or([0.0, 0.0])
        };
        let l_alar = find_shift(face.landmarks[77]);
        let r_alar = find_shift(face.landmarks[83]);
        assert!(l_alar[0] > 1.0 && r_alar[0] < -1.0, "nose alars contract inward");
        let lip = find_shift(face.landmarks[63]);
        assert!(lip[0].hypot(lip[1]) < 0.5, "upper lip stays protected during nose shrink");
    }

    #[test]
    fn body_slim_builds_finite_waist_and_hip_push_ops_from_pose() {
        let mut keypoints = [[0.0f32; 3]; 17];
        keypoints[0] = [500.0, 200.0, 0.95];
        keypoints[5] = [420.0, 320.0, 0.95];
        keypoints[6] = [580.0, 320.0, 0.95];
        keypoints[11] = [440.0, 540.0, 0.95];
        keypoints[12] = [560.0, 540.0, 0.95];
        keypoints[13] = [445.0, 760.0, 0.90];
        keypoints[14] = [555.0, 760.0, 0.90];
        let pose = crate::pose::PoseInstance {
            person_id: 0,
            instance_id: None,
            bbox: [360.0, 150.0, 640.0, 920.0],
            score: 0.95,
            keypoints,
            face_index: Some(0),
            reliability: 1.0,
        };
        assert_eq!(build_body_geometry_table(&pose, 0.0, 1000, 1000)[0][0], 0.0);
        let active = build_body_geometry_table(&pose, 75.0, 1000, 1000);
        assert_eq!(active[0][0], PIXCAKE_MODE_SENTINEL);
        assert_eq!(active[0][1] as usize, 6);
        assert!(active.iter().flatten().all(|v| v.is_finite()));
    }
}
