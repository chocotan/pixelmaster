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
mod body;
mod face;
#[cfg(test)]
mod tests;

pub use body::{build_body_geometry_table, build_body_geometry_tables};
pub use face::{build_anchors, build_geometry_table, build_geometry_tables};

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
    // Submental double-chin contour tuck (driven by retouch_sxb / retouch_sxb_cd)
    pub double_chin: f32,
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
            self.double_chin,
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
            self.double_chin,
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

