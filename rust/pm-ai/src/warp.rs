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

/// Facial & body reshape params (all -100..100 or 0..100).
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
    // Extended facial contour
    pub quangu: f32,
    pub hegu: f32,
    pub face_width: f32,
    pub temple: f32,
    pub dianxiaba: f32,
    pub shouxiaba: f32,
    pub sym_liquify: f32,
    // Extended eyes
    pub eye_width: f32,
    pub eye_height: f32,
    pub eye_tilt: f32,
    pub eye_corner_in: f32,
    pub eye_corner_out: f32,
    pub eye_lid_down: f32,
    // Extended nose
    pub nose_len: f32,
    pub nose_tip: f32,
    pub nose_wing: f32,
    pub nose_bridge: f32,
    pub nose_root: f32,
    // Extended mouth & expression
    pub mouth_pos: f32,
    pub upper_lip: f32,
    pub lower_lip: f32,
    pub smile: f32,
    // Brows
    pub brow_height: f32,
    pub brow_thick: f32,
    pub brow_len: f32,
    pub brow_tilt: f32,
    pub brow_tail: f32,
    // Hairline & crown
    pub hairline: f32,
    pub hair_crown: f32,
    // Extended body
    pub body_slim_inc: f32,
    pub body_height: f32,
    pub little_head: f32,
    pub neck_len: f32,
    pub slim_neck: f32,
    pub swan_neck: f32,
    pub right_shoulder: f32,
    pub slim_arm: f32,
    pub slim_waist: f32,
    pub hips: f32,
    pub thigh: f32,
    pub calf: f32,
    pub pregnant_protect: f32,
}

impl LiquifyParams {
    pub fn any_active(&self) -> bool {
        self.contour_active() || self.organ_active() || self.body_active()
    }

    /// True when any jawline/contour deformation uses PixCake Rigid MLS (`MovePointMLS`).
    pub fn contour_active(&self) -> bool {
        [
            self.face_slim,
            self.v_face,
            self.chin_len,
            self.chin_sharp,
            self.quangu,
            self.hegu,
            self.face_width,
            self.temple,
            self.dianxiaba,
            self.shouxiaba,
            self.sym_liquify,
        ]
        .iter()
        .any(|v| v.abs() > 0.01)
    }

    /// True when any radial or local inner-feature warp uses Mode B analytic ops.
    pub fn organ_active(&self) -> bool {
        [
            self.face_small,
            self.eye_size,
            self.eye_dist,
            self.eye_width,
            self.eye_height,
            self.eye_tilt,
            self.eye_corner_in,
            self.eye_corner_out,
            self.eye_lid_down,
            self.nose_size,
            self.nose_len,
            self.nose_tip,
            self.nose_wing,
            self.nose_bridge,
            self.nose_root,
            self.mouth_size,
            self.mouth_width,
            self.mouth_pos,
            self.upper_lip,
            self.lower_lip,
            self.smile,
            self.brow_height,
            self.brow_thick,
            self.brow_len,
            self.brow_tilt,
            self.brow_tail,
            self.hairline,
            self.hair_crown,
        ]
        .iter()
        .any(|v| v.abs() > 0.01)
    }

    /// True when any pose-driven body geometry reshaping control is active.
    pub fn body_active(&self) -> bool {
        [
            self.body_slim,
            self.little_head,
            self.neck_len,
            self.slim_neck,
            self.swan_neck,
            self.right_shoulder,
            self.slim_arm,
            self.slim_waist,
            self.hips,
            self.thigh,
            self.calf,
        ]
        .iter()
        .any(|v| v.abs() > 0.01)
    }

    /// Deterministic signature slice for geometry cache invalidation.
    pub fn as_sig_vec(&self) -> Vec<f32> {
        vec![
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
            self.quangu,
            self.hegu,
            self.face_width,
            self.temple,
            self.dianxiaba,
            self.shouxiaba,
            self.sym_liquify,
            self.eye_width,
            self.eye_height,
            self.eye_tilt,
            self.eye_corner_in,
            self.eye_corner_out,
            self.eye_lid_down,
            self.nose_len,
            self.nose_tip,
            self.nose_wing,
            self.nose_bridge,
            self.nose_root,
            self.mouth_pos,
            self.upper_lip,
            self.lower_lip,
            self.smile,
            self.brow_height,
            self.brow_thick,
            self.brow_len,
            self.brow_tilt,
            self.brow_tail,
            self.hairline,
            self.hair_crown,
            self.body_slim_inc,
            self.body_height,
            self.little_head,
            self.neck_len,
            self.slim_neck,
            self.swan_neck,
            self.right_shoulder,
            self.slim_arm,
            self.slim_waist,
            self.hips,
            self.thigh,
            self.calf,
            self.pregnant_protect,
        ]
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

/// Collect Mode B (`EyeRefine_Liquid` / `Local_Warp`) analytic ops for overall scale
/// (`face_small`) and inner organs (`nose`, `mouth`, `eye`). Contour reshaping
/// (`face_slim`, `v_face`, `chin_len`, `chin_sharp`) runs via Rigid MLS Mode A
/// (`collect_mls_contour_pairs`) so cheeks slim smoothly without pinch craters.
fn collect_pixcake_ops(face: &Face, frame: &FaceFrame, p: &LiquifyParams) -> Vec<WarpOp> {
    let lm = &face.landmarks;
    let ex = frame.ex;
    let ey = frame.ey;
    let iod = frame.iod;
    let bw = frame.bw;
    let fh = frame.fh;
    let mut ops = Vec::with_capacity(12);

    let push_op = |ops: &mut Vec<WarpOp>, op: WarpOp| {
        ops.push(op);
    };

    // 1. Global `face_small`: gentle wide scale with soft inner feature preservation.
    let small_t = (p.face_small / 100.0).clamp(-1.0, 1.0);
    if small_t.abs() > 1e-4 {
        push_op(
            &mut ops,
            WarpOp {
                kind: PIXCAKE_OP_SCALE,
                center: frame.face_center,
                rx: 0.85 * bw,
                ry: 0.80 * fh,
                dx_or_strength: -small_t * 0.105,
                dy: 0.0,
                protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH | PROTECT_SOFT_65,
            },
        );
    }

    // 2. Nose size & alar slimming (`nose_size`).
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

    // 10. Extended Eye Geometry: width, height, tilt, inner/outer corner, lower lid drop.
    let ew_t = (p.eye_width / 100.0).clamp(-1.0, 1.0);
    if ew_t.abs() > 1e-4 {
        let l_hw = (0.5 * len(sub(lm[39], lm[35]))).max(0.16 * iod);
        let r_hw = (0.5 * len(sub(lm[93], lm[89]))).max(0.16 * iod);
        let sh_l = ew_t * 0.14 * l_hw;
        let sh_r = ew_t * 0.14 * r_hw;
        for (pt, dir, hw) in [
            (lm[35], mul(ex, -sh_l), l_hw),
            (lm[39], mul(ex, sh_l), l_hw),
            (lm[89], mul(ex, -sh_r), r_hw),
            (lm[93], mul(ex, sh_r), r_hw),
        ] {
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.95 * hw, ry: 0.85 * hw,
                dx_or_strength: dir[0], dy: dir[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let eh_t = (p.eye_height / 100.0).clamp(-1.0, 1.0);
    if eh_t.abs() > 1e-4 {
        let sh = eh_t * 0.048 * iod;
        for (pt, sign) in [(lm[40], -1.0f32), (lm[33], 1.0), (lm[94], -1.0), (lm[87], 1.0)] {
            let d = mul(ey, sign * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.30 * iod, ry: 0.22 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let et_t = (p.eye_tilt / 100.0).clamp(-1.0, 1.0);
    if et_t.abs() > 1e-4 {
        let sh = et_t * 0.055 * iod;
        for (pt, sign) in [(lm[35], -1.0f32), (lm[39], 0.55), (lm[89], 0.55), (lm[93], -1.0)] {
            let d = mul(ey, sign * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.28 * iod, ry: 0.26 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let eci_t = (p.eye_corner_in / 100.0).clamp(0.0, 1.0);
    if eci_t > 1e-4 {
        let sh = eci_t * 0.045 * iod;
        for (pt, sx) in [(lm[39], 1.0f32), (lm[89], -1.0)] {
            let d = add2(mul(ex, sx * sh), mul(ey, 0.20 * sh));
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.22 * iod, ry: 0.18 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let eco_t = (p.eye_corner_out / 100.0).clamp(0.0, 1.0);
    if eco_t > 1e-4 {
        let sh = eco_t * 0.050 * iod;
        for (pt, sx) in [(lm[35], -1.0f32), (lm[93], 1.0)] {
            let d = mul(ex, sx * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.25 * iod, ry: 0.20 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let eld_t = (p.eye_lid_down / 100.0).clamp(0.0, 1.0);
    if eld_t > 1e-4 {
        let sh = eld_t * 0.045 * iod;
        let l_out_lid = mul(add2(lm[33], lm[35]), 0.5);
        let r_out_lid = mul(add2(lm[87], lm[93]), 0.5);
        let d = mul(ey, sh);
        for pt in [l_out_lid, r_out_lid] {
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.24 * iod, ry: 0.18 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }

    // 11. Extended Nose Geometry: length, tip size, alar wing width, bridge width, nasal root.
    let nl_t = (p.nose_len / 100.0).clamp(-1.0, 1.0);
    if nl_t.abs() > 1e-4 {
        let d = mul(ey, nl_t * 0.075 * frame.nose_h);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: lm[86],
            rx: 0.85 * frame.nose_w, ry: 0.72 * frame.nose_h,
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_MOUTH,
        });
    }
    let nt_t = (p.nose_tip / 100.0).clamp(-1.0, 1.0);
    if nt_t.abs() > 1e-4 {
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_SCALE, center: lm[86],
            rx: 0.60 * frame.nose_w, ry: 0.52 * frame.nose_w,
            dx_or_strength: nt_t * 0.18, dy: 0.0,
            protect_mask: PROTECT_EYES | PROTECT_MOUTH,
        });
    }
    let nw_t = (p.nose_wing / 100.0).clamp(-1.0, 1.0);
    if nw_t.abs() > 1e-4 {
        let sh = nw_t * 0.11 * frame.nose_w;
        for (pt, sx) in [(lm[77], -1.0f32), (lm[83], 1.0)] {
            let d = mul(ex, sx * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.62 * frame.nose_w, ry: 0.50 * frame.nose_w,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_MOUTH,
            });
        }
    }
    let nb_t = (p.nose_bridge / 100.0).clamp(-1.0, 1.0);
    if nb_t.abs() > 1e-4 {
        let bridge_mid = mul(add2(lm[73], lm[74]), 0.5);
        let half_b = 0.28 * frame.nose_w;
        let sh = nb_t * 0.085 * frame.nose_w;
        for sx in [-1.0f32, 1.0] {
            let pt = add2(bridge_mid, mul(ex, sx * half_b));
            let d = mul(ex, sx * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.45 * frame.nose_w, ry: 0.55 * frame.nose_h,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_MOUTH,
            });
        }
    }
    let nr_t = (p.nose_root / 100.0).clamp(-1.0, 1.0);
    if nr_t.abs() > 1e-4 {
        // Positive `nose_root` = "瘦山根" (narrows nasal radix cleanly between inner eyes).
        let half_r = 0.24 * frame.nose_w;
        let sh = -nr_t * 0.085 * frame.nose_w;
        for sx in [-1.0f32, 1.0] {
            let pt = add2(lm[72], mul(ex, sx * half_r));
            let d = mul(ex, sx * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.38 * frame.nose_w, ry: 0.36 * frame.nose_h,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_MOUTH,
            });
        }
    }

    // 12. Extended Mouth & Expression: vertical pos, upper/lower lip plump, smile lift.
    let mp_t = (p.mouth_pos / 100.0).clamp(-1.0, 1.0);
    if mp_t.abs() > 1e-4 {
        // Positive lifts mouth toward nose (-ey); negative lowers toward chin (+ey).
        let d = mul(ey, -mp_t * 0.065 * fh);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: frame.mouth_center,
            rx: 1.45 * frame.mouth_half_w, ry: (2.0 * frame.mouth_half_h).max(0.65 * frame.mouth_half_w),
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_NOSE,
        });
    }
    let ul_t = (p.upper_lip / 100.0).clamp(-1.0, 1.0);
    if ul_t.abs() > 1e-4 {
        let up_pt = mean_pts(lm, &[63, 71, 67]);
        let d = mul(ey, -ul_t * 0.24 * frame.mouth_half_h);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: up_pt,
            rx: 0.95 * frame.mouth_half_w, ry: 1.35 * frame.mouth_half_h,
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_NOSE,
        });
    }
    let ll_t = (p.lower_lip / 100.0).clamp(-1.0, 1.0);
    if ll_t.abs() > 1e-4 {
        let d = mul(ey, ll_t * 0.26 * frame.mouth_half_h);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: lm[53],
            rx: 0.95 * frame.mouth_half_w, ry: 1.45 * frame.mouth_half_h,
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_NOSE,
        });
    }
    let sm_t = (p.smile / 100.0).clamp(0.0, 1.0);
    if sm_t > 1e-4 {
        let lift = sm_t * 0.16 * frame.mouth_half_w;
        let out = sm_t * 0.08 * frame.mouth_half_w;
        for (pt, sx) in [(lm[52], -1.0f32), (lm[61], 1.0)] {
            let d = add2(mul(ex, sx * out), mul(ey, -lift));
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.72 * frame.mouth_half_w, ry: (1.55 * frame.mouth_half_h).max(0.50 * frame.mouth_half_w),
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_EYES | PROTECT_NOSE,
            });
        }
    }

    // 13. Eyebrow Geometry: height, thickness, length, tilt, tail lift.
    let bh_t = (p.brow_height / 100.0).clamp(-1.0, 1.0);
    if bh_t.abs() > 1e-4 {
        let d = mul(ey, -bh_t * 0.065 * iod);
        for pt in [lm[45], lm[98]] {
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.42 * iod, ry: 0.24 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let bth_t = (p.brow_thick / 100.0).clamp(-1.0, 1.0);
    if bth_t.abs() > 1e-4 {
        for pt in [lm[45], lm[98]] {
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_SCALE, center: pt,
                rx: 0.36 * iod, ry: 0.16 * iod,
                dx_or_strength: bth_t * 0.18, dy: 0.0,
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let bl_t = (p.brow_len / 100.0).clamp(-1.0, 1.0);
    if bl_t.abs() > 1e-4 {
        let sh = bl_t * 0.075 * iod;
        for (pt, sx) in [(lm[43], -1.0f32), (lm[101], 1.0)] {
            let d = mul(ex, sx * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.30 * iod, ry: 0.20 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let bti_t = (p.brow_tilt / 100.0).clamp(-1.0, 1.0);
    if bti_t.abs() > 1e-4 {
        let sh = bti_t * 0.055 * iod;
        for (pt, sign) in [(lm[43], -1.0f32), (lm[46], 0.65), (lm[97], 0.65), (lm[101], -1.0)] {
            let d = mul(ey, sign * sh);
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.26 * iod, ry: 0.20 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }
    let bta_t = (p.brow_tail / 100.0).clamp(-1.0, 1.0);
    if bta_t.abs() > 1e-4 {
        let d = mul(ey, -bta_t * 0.065 * iod);
        for pt in [lm[43], lm[101]] {
            push_op(&mut ops, WarpOp {
                kind: PIXCAKE_OP_PUSH, center: pt,
                rx: 0.28 * iod, ry: 0.22 * iod,
                dx_or_strength: d[0], dy: d[1],
                protect_mask: PROTECT_NOSE | PROTECT_MOUTH,
            });
        }
    }

    // 14. Hairline & Cranial Crown ("发际线", "高颅顶"): strictly protects eyes/brows.
    let eye_mid = mul(add2(frame.le, frame.re), 0.5);
    let hl_t = (p.hairline / 100.0).clamp(-1.0, 1.0);
    if hl_t.abs() > 1e-4 {
        // Positive lowers hairline (+ey) to shorten high forehead; negative raises hairline (-ey).
        let hl_center = add2(eye_mid, mul(ey, -0.56 * fh));
        let d = mul(ey, hl_t * 0.085 * fh);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: hl_center,
            rx: 0.62 * bw, ry: 0.34 * fh,
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH,
        });
    }
    let hc_t = (p.hair_crown / 100.0).clamp(0.0, 1.0);
    if hc_t > 1e-4 {
        // Positive lifts cranial top upward (-ey) for natural "高颅顶".
        let crown_center = add2(eye_mid, mul(ey, -0.80 * fh));
        let d = mul(ey, -hc_t * 0.11 * fh);
        push_op(&mut ops, WarpOp {
            kind: PIXCAKE_OP_PUSH, center: crown_center,
            rx: 0.72 * bw, ry: 0.44 * fh,
            dx_or_strength: d[0], dy: d[1],
            protect_mask: PROTECT_EYES | PROTECT_NOSE | PROTECT_MOUTH,
        });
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

/// Collect PixCake Rigid Moving Least Squares (`MovePointMLS` Mode A) contour
/// control pairs `(origin_px, target_px)` for smooth continuous facial contour
/// sculpting (`face_slim`, `v_face`, `chin_len`, `chin_sharp`), anchored by
/// stationary pins over eyes, brows, nose, mouth, and upper forehead bounds.
fn collect_mls_contour_pairs(
    face: &Face,
    frame: &FaceFrame,
    p: &LiquifyParams,
) -> Vec<([f32; 2], [f32; 2])> {
    if !p.contour_active() {
        return Vec::new();
    }
    let lm = &face.landmarks;
    let ex = frame.ex;
    let ey = frame.ey;
    let bw = frame.bw;
    let fh = frame.fh;

    let slim_t = (p.face_slim / 100.0).clamp(-1.0, 1.0);
    let v_t = (p.v_face / 100.0).clamp(-1.0, 1.0);
    let cl_t = (p.chin_len / 100.0).clamp(-1.0, 1.0);
    let cs_t = (p.chin_sharp / 100.0).clamp(-1.0, 1.0);
    let qg_t = (p.quangu / 100.0).clamp(-1.0, 1.0);
    let hg_t = (p.hegu / 100.0).clamp(-1.0, 1.0);
    let fw_t = (p.face_width / 100.0).clamp(-1.0, 1.0);
    let tp_t = (p.temple / 100.0).clamp(-1.0, 1.0);
    let dxb_t = (p.dianxiaba / 100.0).clamp(-1.0, 1.0);
    let sxb_t = (p.shouxiaba / 100.0).clamp(-1.0, 1.0);
    let sym_t = (p.sym_liquify / 100.0).clamp(0.0, 1.0);

    let slim_amp = slim_t * 0.036 * bw;
    let v_amp = v_t * 0.034 * bw;
    let cl_amp = cl_t * 0.048 * fh;
    let cs_amp = cs_t * 0.034 * bw;
    let qg_amp = qg_t * 0.036 * bw;
    let hg_amp = hg_t * 0.038 * bw;
    let fw_amp = -fw_t * 0.038 * bw; // +face_width widens outward => negative inward
    let tp_amp = -tp_t * 0.036 * bw; // +temple fills sunken temple outward => negative inward
    let dxb_amp = dxb_t * 0.046 * fh; // +dianxiaba projects chin downward
    let sxb_amp = sxb_t * 0.036 * bw; // +shouxiaba slims chin width inward

    let inner_mid = mul(add2(lm[39], lm[89]), 0.5);
    let midline = add2(mul(inner_mid, 0.6), mul(lm[73], 0.4));

    // Symmetric contour profile:
    // (li, ri, w_slim, w_v, w_cl, w_cs, w_qg, w_hg, w_fw, w_tp, w_sxb)
    const CONTOUR_WEIGHTS: [(usize, usize, f32, f32, f32, f32, f32, f32, f32, f32, f32); 14] = [
        (1,  17, 0.00, 0.00, 0.00, 0.00, 0.10, 0.00, 0.35, 1.00, 0.00),
        (9,  25, 0.00, 0.00, 0.00, 0.00, 0.32, 0.00, 0.55, 0.85, 0.00),
        (10, 26, 0.14, 0.00, 0.00, 0.00, 0.78, 0.00, 0.78, 0.40, 0.00),
        (12, 28, 0.40, 0.05, 0.00, 0.00, 1.00, 0.12, 0.94, 0.05, 0.00),
        (13, 29, 0.66, 0.14, 0.00, 0.00, 0.76, 0.45, 1.00, 0.00, 0.00),
        (14, 30, 0.88, 0.28, 0.00, 0.00, 0.36, 0.82, 1.00, 0.00, 0.00),
        (15, 31, 1.00, 0.52, 0.00, 0.00, 0.10, 1.00, 0.95, 0.00, 0.00),
        (16, 32, 0.92, 0.78, 0.00, 0.05, 0.00, 0.88, 0.84, 0.00, 0.10),
        (2,  18, 0.72, 0.96, 0.00, 0.12, 0.00, 0.54, 0.68, 0.00, 0.24),
        (3,  19, 0.46, 1.00, 0.08, 0.22, 0.00, 0.22, 0.50, 0.00, 0.46),
        (4,  20, 0.24, 0.86, 0.22, 0.42, 0.00, 0.04, 0.32, 0.00, 0.74),
        (5,  21, 0.10, 0.62, 0.45, 0.72, 0.00, 0.00, 0.16, 0.00, 0.94),
        (6,  22, 0.03, 0.36, 0.68, 0.92, 0.00, 0.00, 0.06, 0.00, 1.00),
        (7,  24, 0.00, 0.15, 0.86, 0.65, 0.00, 0.00, 0.00, 0.00, 0.62),
    ];

    let mut pairs = Vec::with_capacity(56);
    for (li, ri, w_slim, w_v, w_cl, w_cs, w_qg, w_hg, w_fw, w_tp, w_sxb) in CONTOUR_WEIGHTS {
        let sym_in_l;
        let sym_in_r;
        if sym_t > 1e-4 {
            let d_l = dot(sub(midline, lm[li]), ex);
            let d_r = dot(sub(lm[ri], midline), ex);
            let target_d = 0.5 * (d_l + d_r);
            let max_shift = 0.06 * bw;
            sym_in_l = ((d_l - target_d) * sym_t).clamp(-max_shift, max_shift);
            sym_in_r = ((d_r - target_d) * sym_t).clamp(-max_shift, max_shift);
        } else {
            sym_in_l = 0.0;
            sym_in_r = 0.0;
        }
        let lift = slim_amp * w_slim * 0.08 + v_amp * w_v * 0.10;
        let base_in = slim_amp * w_slim
            + v_amp * w_v
            + cs_amp * w_cs
            + qg_amp * w_qg
            + hg_amp * w_hg
            + fw_amp * w_fw
            + tp_amp * w_tp
            + sxb_amp * w_sxb;
        let in_l = base_in * frame.left_scale + sym_in_l;
        let dy_chin = (cl_amp + dxb_amp * 0.85) * w_cl - lift;
        let dl = add2(mul(ex, in_l), mul(ey, dy_chin));
        pairs.push((lm[li], add2(lm[li], dl)));

        let in_r = base_in * frame.right_scale + sym_in_r;
        let dr = add2(mul(ex, -in_r), mul(ey, dy_chin));
        pairs.push((lm[ri], add2(lm[ri], dr)));
    }

    // Center chin tip (`lm[0]`): vertical shift for `chin_len` & `dianxiaba`, mild taper for `v_face`/`chin_sharp`.
    let chin_dy = cl_amp + dxb_amp + v_amp * 0.18 + cs_t * 0.018 * fh;
    pairs.push((lm[0], add2(lm[0], mul(ey, chin_dy))));

    // Stationary rigid anchor pins protecting inner facial organs and upper temple frame.
    let eye_mid = mul(add2(frame.le, frame.re), 0.5);
    let forehead_y = -0.34 * fh;
    let rigid_pins = [
        frame.le,
        lm[35],
        lm[39],
        frame.re,
        lm[89],
        lm[93],
        lm[44],
        lm[46],
        lm[97],
        lm[99],
        lm[72],
        lm[73],
        lm[77],
        lm[83],
        lm[86],
        lm[52],
        lm[61],
        lm[63],
        lm[66],
        add2(eye_mid, mul(ey, forehead_y)),
        add2(eye_mid, add2(mul(ex, -0.38 * bw), mul(ey, forehead_y * 0.85))),
        add2(eye_mid, add2(mul(ex, 0.38 * bw), mul(ey, forehead_y * 0.85))),
    ];
    for pin in rigid_pins {
        if pairs.len() < 64 {
            pairs.push((pin, pin));
        }
    }

    pairs
}

fn encode_mls_table(
    pairs: &[([f32; 2], [f32; 2])],
    source_width: u32,
    source_height: u32,
) -> [[f32; 4]; 64] {
    let mut table = [[0.0f32; 4]; 64];
    if pairs.len() < 3 || source_width == 0 || source_height == 0 {
        return table;
    }
    let sw = source_width as f32;
    let sh = source_height as f32;
    for (idx, &(origin, target)) in pairs.iter().take(64).enumerate() {
        // Mode A expects `[dst_u, dst_v, src_u, src_v]` with normalized coordinates >= 0.
        table[idx] = [
            (target[0] / sw).clamp(0.0005, 0.9995),
            (target[1] / sh).clamp(0.0005, 0.9995),
            (origin[0] / sw).clamp(0.0005, 0.9995),
            (origin[1] / sh).clamp(0.0005, 0.9995),
        ];
    }
    table
}

/// Build all 64-row Halide geometry sidecar blocks for one face:
/// - Mode A (`MovePointMLS` Rigid MLS) when any contour control is active;
/// - Mode B (`EyeRefine_Liquid` / `Local_Warp`) when any inner-organ control is active.
pub fn build_geometry_tables(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> Vec<[[f32; 4]; 64]> {
    if !p.any_active() || source_width == 0 || source_height == 0 {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let mut tables = Vec::with_capacity(2);
    let mls_pairs = collect_mls_contour_pairs(face, &frame, p);
    if mls_pairs.len() >= 3 {
        tables.push(encode_mls_table(&mls_pairs, source_width, source_height));
    }
    let ops = collect_pixcake_ops(face, &frame, p);
    for chunk in ops.chunks(PIXCAKE_MAX_OPS) {
        tables.push(encode_pixcake_ops_table(
            chunk,
            frame.ex,
            [frame.prot_eyes, frame.prot_nose, frame.prot_mouth],
            source_width,
            source_height,
        ));
    }
    tables
}

/// Build the primary 64-row Halide geometry sidecar block (`[f32; 4] x 64`) for one face.
pub fn build_geometry_table(
    face: &Face,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> [[f32; 4]; 64] {
    build_geometry_tables(face, p, source_width, source_height)
        .into_iter()
        .next()
        .unwrap_or([[0.0f32; 4]; 64])
}

/// Build all 64-row Halide body-contour warp blocks from `PoseInstance` COCO-17
/// keypoints covering full-body slimming (with optional pregnant belly protection),
/// head size, neck length/slimming/swan-neck, right-angle shoulders, arms, waist,
/// hips, thighs, and calves.
pub fn build_body_geometry_tables(
    pose: &crate::pose::PoseInstance,
    p: &LiquifyParams,
    source_width: u32,
    source_height: u32,
) -> Vec<[[f32; 4]; 64]> {
    let rel = pose.reliability.clamp(0.0, 1.0);
    if !p.body_active() || rel <= 1e-4 || source_width == 0 || source_height == 0 {
        return Vec::new();
    }
    let kp = &pose.keypoints;
    // COCO-17 indices:
    // 0=Nose, 1=LEye, 2=REye, 3=LEar, 4=REar, 5=LShoulder, 6=RShoulder,
    // 7=LElbow, 8=RElbow, 9=LWrist, 10=RWrist, 11=LHip, 12=RHip,
    // 13=LKnee, 14=RKnee, 15=LAnkle, 16=RAnkle.
    let valid_kp = |idx: usize| -> Option<[f32; 2]> {
        let k = kp[idx];
        (k[2] > 0.20 && k[0].is_finite() && k[1].is_finite()).then_some([k[0], k[1]])
    };
    let (Some(ls), Some(rs), Some(lh), Some(rh)) =
        (valid_kp(5), valid_kp(6), valid_kp(11), valid_kp(12))
    else {
        return Vec::new();
    };
    let mid_sh = mul(add2(ls, rs), 0.5);
    let mid_hip = mul(add2(lh, rh), 0.5);
    let spine = sub(mid_hip, mid_sh);
    let torso_h = len(spine);
    let sh_w = len(sub(rs, ls));
    let hip_w = len(sub(rh, lh));
    if !torso_h.is_finite() || torso_h < 8.0 || !sh_w.is_finite() || !hip_w.is_finite() {
        return Vec::new();
    }
    let down = [spine[0] / torso_h, spine[1] / torso_h];
    let right = [-down[1], down[0]];
    let body_w = sh_w.max(hip_w).max(torso_h * 0.35);
    let pregnant_protect = p.pregnant_protect > 0.5;

    let mut ops = Vec::with_capacity(24);
    let push_pair = |ops: &mut Vec<WarpOp>,
                     center_mid: [f32; 2],
                     half_span: f32,
                     ry: f32,
                     push_frac: f32,
                     strength: f32,
                     protect_mask: u32| {
        let rx = (half_span * 1.15).max(8.0);
        let ry = ry.max(8.0);
        for side in [-1.0f32, 1.0f32] {
            let edge_pt = add2(center_mid, mul(right, side * half_span));
            let delta = mul(right, -side * push_frac * body_w * strength);
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: edge_pt,
                rx,
                ry,
                dx_or_strength: delta[0],
                dy: delta[1],
                protect_mask,
            });
        }
    };

    // 1. Global `body_slim` (+ `body_slim_inc` boost); skips waist when `pregnant_protect` is enabled.
    let slim_inc_mul = 1.0 + 0.5 * (p.body_slim_inc / 100.0).clamp(0.0, 1.0);
    let slim_s = ((p.body_slim / 100.0).clamp(-1.0, 1.0) * slim_inc_mul).clamp(-1.4, 1.4) * rel;
    let waist_mid = add2(mid_sh, mul(spine, 0.62));
    let waist_half = 0.5 * (sh_w * 0.42 + hip_w * 0.58);
    if slim_s.abs() > 1e-4 {
        if !pregnant_protect {
            push_pair(&mut ops, waist_mid, waist_half * 1.05, torso_h * 0.34, 0.085, slim_s, PROTECT_NONE);
        }
        push_pair(&mut ops, mid_hip, hip_w * 0.62, torso_h * 0.30, 0.070, slim_s, if pregnant_protect { PROTECT_NOSE } else { PROTECT_NONE });
        if let (Some(lk), Some(rk)) = (valid_kp(13), valid_kp(14)) {
            let thigh_l = mul(add2(lh, lk), 0.5);
            let thigh_r = mul(add2(rh, rk), 0.5);
            let thigh_mid = mul(add2(thigh_l, thigh_r), 0.5);
            let thigh_half = (0.5 * len(sub(thigh_r, thigh_l))).max(hip_w * 0.36);
            let thigh_len = len(sub(thigh_mid, mid_hip)).max(torso_h * 0.35);
            push_pair(&mut ops, thigh_mid, thigh_half * 1.08, thigh_len * 0.55, 0.055, slim_s, PROTECT_NONE);
        }
    }

    // 2. Dedicated waist slimming (`slim_waist`, 0..100) — automatically disabled by `pregnant_protect`.
    let waist_s = (p.slim_waist / 100.0).clamp(0.0, 1.0) * rel;
    if waist_s > 1e-4 && !pregnant_protect {
        push_pair(&mut ops, waist_mid, waist_half * 1.02, torso_h * 0.30, 0.11, waist_s, PROTECT_EYES);
    }

    // 3. Hip enhancement (`hips`, 0..100): smooth outward + slight upward curve.
    let hip_s = (p.hips / 100.0).clamp(0.0, 1.0) * rel;
    if hip_s > 1e-4 {
        let rx = (hip_w * 0.72).max(10.0);
        let ry = (torso_h * 0.30).max(10.0);
        for side in [-1.0f32, 1.0f32] {
            let edge_pt = add2(mid_hip, mul(right, side * hip_w * 0.62));
            let delta = add2(mul(right, side * 0.085 * body_w * hip_s), mul(down, -0.025 * torso_h * hip_s));
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: edge_pt,
                rx,
                ry,
                dx_or_strength: delta[0],
                dy: delta[1],
                protect_mask: PROTECT_EYES,
            });
        }
    }

    // 4. Thigh & Calf slimming (`thigh`, `calf`, 0..100).
    let thigh_s = (p.thigh / 100.0).clamp(0.0, 1.0) * rel;
    if thigh_s > 1e-4 {
        if let (Some(lk), Some(rk)) = (valid_kp(13), valid_kp(14)) {
            for (hip, knee) in [(lh, lk), (rh, rk)] {
                let seg = sub(knee, hip);
                let seg_len = len(seg).max(12.0);
                let mid = add2(hip, mul(seg, 0.46));
                let half_t = (hip_w * 0.28).max(8.0);
                for side in [-1.0f32, 1.0f32] {
                    let edge = add2(mid, mul(right, side * half_t));
                    let delta = mul(right, -side * 0.065 * body_w * thigh_s);
                    ops.push(WarpOp {
                        kind: PIXCAKE_OP_PUSH,
                        center: edge,
                        rx: half_t * 1.15,
                        ry: seg_len * 0.42,
                        dx_or_strength: delta[0],
                        dy: delta[1],
                        protect_mask: PROTECT_EYES,
                    });
                }
            }
        }
    }
    let calf_s = (p.calf / 100.0).clamp(0.0, 1.0) * rel;
    if calf_s > 1e-4 {
        if let (Some(lk), Some(rk), Some(la), Some(ra)) = (valid_kp(13), valid_kp(14), valid_kp(15), valid_kp(16)) {
            for (knee, ankle) in [(lk, la), (rk, ra)] {
                let seg = sub(ankle, knee);
                let seg_len = len(seg).max(12.0);
                let mid = add2(knee, mul(seg, 0.38));
                let half_c = (hip_w * 0.21).max(7.0);
                for side in [-1.0f32, 1.0f32] {
                    let edge = add2(mid, mul(right, side * half_c));
                    let delta = mul(right, -side * 0.052 * body_w * calf_s);
                    ops.push(WarpOp {
                        kind: PIXCAKE_OP_PUSH,
                        center: edge,
                        rx: half_c * 1.15,
                        ry: seg_len * 0.38,
                        dx_or_strength: delta[0],
                        dy: delta[1],
                        protect_mask: PROTECT_EYES,
                    });
                }
            }
        }
    }

    // 5. Upper-arm slimming (`slim_arm`, -100..100).
    let arm_s = (p.slim_arm / 100.0).clamp(-1.0, 1.0) * rel;
    if arm_s.abs() > 1e-4 {
        for (sh, el_idx) in [(ls, 7usize), (rs, 8usize)] {
            if let Some(el) = valid_kp(el_idx) {
                let arm_v = sub(el, sh);
                let arm_len = len(arm_v);
                if arm_len > 10.0 {
                    let arm_dir = [arm_v[0] / arm_len, arm_v[1] / arm_len];
                    let arm_perp = [-arm_dir[1], arm_dir[0]];
                    let arm_mid = add2(sh, mul(arm_v, 0.45));
                    let half_a = (sh_w * 0.16).max(6.0);
                    for side in [-1.0f32, 1.0f32] {
                        let edge = add2(arm_mid, mul(arm_perp, side * half_a));
                        let delta = mul(arm_perp, -side * 0.048 * body_w * arm_s);
                        ops.push(WarpOp {
                            kind: PIXCAKE_OP_PUSH,
                            center: edge,
                            rx: (arm_len * 0.36).max(half_a * 1.2),
                            ry: (arm_len * 0.36).max(half_a * 1.2),
                            dx_or_strength: delta[0],
                            dy: delta[1],
                            protect_mask: PROTECT_EYES,
                        });
                    }
                }
            }
        }
    }

    // Head center estimation for head/neck/shoulder sculpting.
    let head_center = valid_kp(0).unwrap_or_else(|| add2(mid_sh, mul(down, -0.34 * torso_h)));
    let neck_mid = add2(mid_sh, mul(sub(head_center, mid_sh), 0.42));
    let neck_h = len(sub(head_center, mid_sh)).max(0.22 * torso_h);
    let neck_half = (sh_w * 0.20).max(8.0);

    // 6. Small head (`little_head`, -100..100): positive shrinks head smoothly.
    let lh_s = (p.little_head / 100.0).clamp(-1.0, 1.0) * rel;
    if lh_s.abs() > 1e-4 {
        let head_r = (body_w * 0.42).max(neck_h * 0.72);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_SCALE,
            center: add2(head_center, mul(down, -0.06 * neck_h)),
            rx: head_r,
            ry: head_r * 1.12,
            dx_or_strength: -lh_s * 0.125,
            dy: 0.0,
            protect_mask: PROTECT_NONE,
        });
    }

    // 7. Neck length (`neck_len`, -100..100): shifts head subtly up and lowers clavicle line.
    let nl_s = (p.neck_len / 100.0).clamp(-1.0, 1.0) * rel;
    if nl_s.abs() > 1e-4 {
        let shift = nl_s * 0.055 * torso_h;
        let up_d = mul(down, -shift);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: head_center,
            rx: body_w * 0.52,
            ry: neck_h * 0.95,
            dx_or_strength: up_d[0],
            dy: up_d[1],
            protect_mask: PROTECT_NONE,
        });
        let dn_d = mul(down, shift * 0.65);
        ops.push(WarpOp {
            kind: PIXCAKE_OP_PUSH,
            center: mid_sh,
            rx: sh_w * 0.65,
            ry: torso_h * 0.22,
            dx_or_strength: dn_d[0],
            dy: dn_d[1],
            protect_mask: PROTECT_EYES,
        });
    }

    // 8. Slim neck (`slim_neck`, 0..100) + Swan neck (`swan_neck`, 0..100).
    let sn_s = (p.slim_neck / 100.0).clamp(0.0, 1.0) * rel;
    let sw_s = (p.swan_neck / 100.0).clamp(0.0, 1.0) * rel;
    let combined_neck = (sn_s + 0.65 * sw_s).clamp(0.0, 1.3);
    if combined_neck > 1e-4 {
        push_pair(&mut ops, neck_mid, neck_half, neck_h * 0.45, 0.048, combined_neck, PROTECT_EYES);
    }
    if sw_s > 1e-4 {
        // Flatten trapezius slope cleanly downward on both sides between neck base and shoulders.
        let drop = mul(down, 0.042 * torso_h * sw_s);
        for sh_pt in [ls, rs] {
            let trap = add2(mid_sh, mul(sub(sh_pt, mid_sh), 0.55));
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: trap,
                rx: sh_w * 0.28,
                ry: torso_h * 0.18,
                dx_or_strength: drop[0],
                dy: drop[1],
                protect_mask: PROTECT_EYES,
            });
        }
    }

    // 9. Right-angle shoulders (`right_shoulder`, 0..100): lift outer shoulder tips slightly & square slope.
    let rs_s = (p.right_shoulder / 100.0).clamp(0.0, 1.0) * rel;
    if rs_s > 1e-4 {
        let trap_drop = mul(down, 0.032 * torso_h * rs_s);
        for (sh_pt, sx) in [(ls, -1.0f32), (rs, 1.0f32)] {
            let trap = add2(mid_sh, mul(sub(sh_pt, mid_sh), 0.48));
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: trap,
                rx: sh_w * 0.24,
                ry: torso_h * 0.16,
                dx_or_strength: trap_drop[0],
                dy: trap_drop[1],
                protect_mask: PROTECT_EYES,
            });
            let lift = add2(mul(down, -0.038 * torso_h * rs_s), mul(right, sx * 0.028 * sh_w * rs_s));
            ops.push(WarpOp {
                kind: PIXCAKE_OP_PUSH,
                center: sh_pt,
                rx: sh_w * 0.26,
                ry: torso_h * 0.18,
                dx_or_strength: lift[0],
                dy: lift[1],
                protect_mask: PROTECT_EYES,
            });
        }
    }

    if ops.is_empty() {
        return Vec::new();
    }

    // Zone 0 (PROTECT_EYES bit): protect head/face during neck/shoulder/torso pulls.
    let head_zone = valid_kp(0)
        .map(|nose| [nose[0], nose[1], body_w * 0.38, body_w * 0.42])
        .unwrap_or([0.0; 4]);
    // Zone 1 (PROTECT_NOSE bit): pregnant belly protection ellipse when `pregnant_protect` is ON.
    let belly_zone = if pregnant_protect {
        [waist_mid[0], waist_mid[1], waist_half * 1.15, torso_h * 0.36]
    } else {
        [0.0; 4]
    };

    ops.chunks(PIXCAKE_MAX_OPS)
        .map(|chunk| {
            encode_pixcake_ops_table(
                chunk,
                right,
                [head_zone, belly_zone, [0.0; 4]],
                source_width,
                source_height,
            )
        })
        .collect()
}

/// Backwards-compatible wrapper for C ABI callers passing only `body_slim`.
pub fn build_body_geometry_table(
    pose: &crate::pose::PoseInstance,
    body_slim: f32,
    source_width: u32,
    source_height: u32,
) -> [[f32; 4]; 64] {
    let p = LiquifyParams {
        body_slim,
        ..LiquifyParams::default()
    };
    build_body_geometry_tables(pose, &p, source_width, source_height)
        .into_iter()
        .next()
        .unwrap_or([[0.0f32; 4]; 64])
}

/// Evaluate forward landmark displacement `(origin, target)` pairs for diagnostics
/// and unit tests, combining Mode A Rigid MLS contour anchors and Mode B organ ops.
pub fn build_anchors(face: &Face, p: &LiquifyParams) -> Vec<([f32; 2], [f32; 2])> {
    if !p.any_active() {
        return Vec::new();
    }
    let Some(frame) = FaceFrame::from_face(face) else {
        return Vec::new();
    };
    let mls_pairs = collect_mls_contour_pairs(face, &frame, p);
    let ops = collect_pixcake_ops(face, &frame, p);
    if mls_pairs.is_empty() && ops.is_empty() {
        return Vec::new();
    }

    let lm = &face.landmarks;
    let mut disp = [[0.0f32; 2]; 106];

    for &(origin, target) in &mls_pairs {
        if let Some((idx, _)) = lm
            .iter()
            .enumerate()
            .find(|(_, pt)| (pt[0] - origin[0]).hypot(pt[1] - origin[1]) < 1e-3)
        {
            disp[idx] = add2(disp[idx], sub(target, origin));
        }
    }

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
        let pt = add2(lm[i], disp[i]);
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
        disp[i] = sub(shifted, lm[i]);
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
    fn geometry_table_encodes_mls_and_pixcake_ops_and_rotates_with_face() {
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
            ..LiquifyParams::default()
        };
        let tables = build_geometry_tables(&face, &all_active, 1000, 1200);
        assert_eq!(tables.len(), 2);
        // Block 0: Mode A Rigid MLS contour anchors (>= 0).
        assert!(tables[0][0][0] > 0.0);
        // Block 1: Mode B PixCake EyeRefine/Local_Warp ops.
        assert_eq!(tables[1][0][0], PIXCAKE_MODE_SENTINEL);
        let op_count = tables[1][0][1] as usize;
        assert!(op_count >= 8 && op_count <= PIXCAKE_MAX_OPS);
        assert!((tables[1][0][2] - 1.0).abs() < 1e-4 && tables[1][0][3].abs() < 1e-4);

        let mut rotated = face.clone();
        let angle = 0.55f32;
        let (s, c) = angle.sin_cos();
        for pt in &mut rotated.landmarks {
            let dx = pt[0] - 500.0;
            let dy = pt[1] - 500.0;
            *pt = [500.0 + dx * c - dy * s, 500.0 + dx * s + dy * c];
        }
        let rot_tables = build_geometry_tables(&rotated, &all_active, 1000, 1200);
        assert_eq!(rot_tables.len(), 2);
        assert_eq!(rot_tables[1][0][1] as usize, op_count);
        assert!((rot_tables[1][0][2] - c).abs() < 1e-3 && (rot_tables[1][0][3] - s).abs() < 1e-3);
        assert!(rot_tables.iter().flatten().flatten().all(|v| v.is_finite()));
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

        // Contour profile along jaw should vary smoothly across neighbors without localized spikes.
        let cheek_chain = [10usize, 12, 13, 14, 15, 16, 2, 3, 4, 5];
        let shifts: Vec<f32> = cheek_chain
            .iter()
            .map(|&idx| find_shift(face.landmarks[idx])[0])
            .collect();
        assert!(shifts.iter().all(|&dx| dx >= 0.0));
        assert!(shifts[4] >= shifts[1] && shifts[4] >= shifts[8]);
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

    #[test]
    fn extended_facial_and_body_geometry_controls_behave_anatomically() {
        let face = synthetic_face(106);

        // 1. Extended contour: quangu (cheekbone), hegu (jaw), temple (fill outward), sym_liquify
        let mut asym = face.clone();
        asym.landmarks[15][0] -= 20.0; // widen left jaw asymmetrically
        let sym_p = LiquifyParams { sym_liquify: 100.0, ..LiquifyParams::default() };
        let sym_anchors = build_anchors(&asym, &sym_p);
        let l_shift = sym_anchors.iter().find(|(o, _)| (o[0] - asym.landmarks[15][0]).abs() < 1e-3 && (o[1] - asym.landmarks[15][1]).abs() < 1e-3).unwrap();
        assert!(l_shift.1[0] > l_shift.0[0] + 5.0, "sym_liquify pulls wider left jaw inward toward midpoint");

        let temple_p = LiquifyParams { temple: 80.0, ..LiquifyParams::default() };
        let t_anchors = build_anchors(&face, &temple_p);
        let lt = t_anchors.iter().find(|(o, _)| (o[0] - face.landmarks[1][0]).abs() < 1e-3 && (o[1] - face.landmarks[1][1]).abs() < 1e-3).unwrap();
        assert!(lt.1[0] < lt.0[0] - 2.0, "positive temple fills sunken left temple outward");

        // 2. Extended organs + multi-block chunking (> 28 ops)
        let full_organs = LiquifyParams {
            face_small: 25.0,
            eye_size: 30.0, eye_dist: 15.0, eye_width: 40.0, eye_height: 40.0,
            eye_tilt: 35.0, eye_corner_in: 50.0, eye_corner_out: 50.0, eye_lid_down: 50.0,
            nose_size: -30.0, nose_len: -20.0, nose_tip: -40.0, nose_wing: -40.0, nose_bridge: -40.0, nose_root: 50.0,
            mouth_size: 20.0, mouth_width: 20.0, mouth_pos: 30.0, upper_lip: 40.0, lower_lip: 40.0, smile: 70.0,
            brow_height: 30.0, brow_thick: 25.0, brow_len: 30.0, brow_tilt: 25.0, brow_tail: 40.0,
            hairline: 50.0, hair_crown: 60.0,
            ..LiquifyParams::default()
        };
        let tables = build_geometry_tables(&face, &full_organs, 1000, 1200);
        assert!(tables.len() >= 2, "many simultaneous organ ops split cleanly into multiple 28-op blocks");
        assert!(tables.iter().all(|t| t[0][0] == PIXCAKE_MODE_SENTINEL));
        assert!(tables.iter().flatten().flatten().all(|v| v.is_finite()));

        // Smile lifts mouth corners upward (-y)
        let smile_p = LiquifyParams { smile: 100.0, ..LiquifyParams::default() };
        let s_anchors = build_anchors(&face, &smile_p);
        let l_corner = s_anchors.iter().find(|(o, _)| (o[0] - face.landmarks[52][0]).abs() < 1e-3 && (o[1] - face.landmarks[52][1]).abs() < 1e-3).unwrap();
        assert!(l_corner.1[1] < l_corner.0[1] - 1.5, "smile lifts left mouth corner upward");

        // 3. Full body controls + pregnant_protect disables waist ops
        let mut keypoints = [[0.0f32; 3]; 17];
        keypoints[0] = [500.0, 160.0, 0.95];
        keypoints[5] = [420.0, 280.0, 0.95];
        keypoints[6] = [580.0, 280.0, 0.95];
        keypoints[7] = [380.0, 410.0, 0.92];
        keypoints[8] = [620.0, 410.0, 0.92];
        keypoints[11] = [440.0, 500.0, 0.95];
        keypoints[12] = [560.0, 500.0, 0.95];
        keypoints[13] = [445.0, 720.0, 0.90];
        keypoints[14] = [555.0, 720.0, 0.90];
        keypoints[15] = [448.0, 920.0, 0.88];
        keypoints[16] = [552.0, 920.0, 0.88];
        let pose = crate::pose::PoseInstance {
            person_id: 0, instance_id: None, bbox: [350.0, 100.0, 650.0, 960.0],
            score: 0.95, keypoints, face_index: Some(0), reliability: 1.0,
        };
        let waist_only = LiquifyParams { slim_waist: 80.0, ..LiquifyParams::default() };
        assert!(!build_body_geometry_tables(&pose, &waist_only, 1000, 1000).is_empty());
        let waist_protected = LiquifyParams { slim_waist: 80.0, pregnant_protect: 100.0, ..LiquifyParams::default() };
        assert!(build_body_geometry_tables(&pose, &waist_protected, 1000, 1000).is_empty(), "pregnant_protect suppresses slim_waist");

        let all_body = LiquifyParams {
            body_slim: 40.0, body_slim_inc: 50.0, little_head: 35.0, neck_len: 30.0,
            slim_neck: 40.0, swan_neck: 45.0, right_shoulder: 50.0, slim_arm: 40.0,
            slim_waist: 50.0, hips: 35.0, thigh: 40.0, calf: 40.0,
            ..LiquifyParams::default()
        };
        let b_tables = build_body_geometry_tables(&pose, &all_body, 1000, 1000);
        assert!(!b_tables.is_empty());
        assert!(b_tables.iter().flatten().flatten().all(|v| v.is_finite()));
    }
}
