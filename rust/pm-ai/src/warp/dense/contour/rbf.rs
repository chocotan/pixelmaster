//! Engine A raised-cosine RBF contour kernels (`Type 1015` & `Type 1016`).
//!
//! Covers:
//! - `Type 1015`: `quangu` (`Part[33..34]`), `hegu` (`Part[29..32]`), `chin_len` (`Part[21..22]`)
//!   targeting `pts194[54]` from `pts194[109..142]`.
//! - `Type 1016`: `face_width` (`Part[25..28]`) using 27-point quadratic Lagrange contour
//!   resampling projected along the eye axis (`pts194[40] - pts194[22]`).

use crate::anatomy::lm194;
use crate::warp::uv_mesh::resolve_194_points;
use crate::warp::{add2, dot, len, mul, split_strength_pair, sub, FaceFrame, LiquifyParams};
use crate::Face;

#[derive(Clone, Copy)]
struct RbfKernel {
    center: [f32; 2],
    radius_sq: f32,
    inv_radius: f32,
    delta: [f32; 2],
}

/// Ordered sequence of Engine A raised-cosine RBF kernels inverted via fixed-point iteration.
pub(super) struct ContourRbfField {
    kernels: Vec<RbfKernel>,
    bounds: [f32; 4],
}

impl ContourRbfField {
    fn push_kernel(&mut self, center: [f32; 2], vec: [f32; 2], scale: f32) {
        let radius = len(vec);
        if radius <= 1e-4 || scale.abs() <= 1e-7 {
            return;
        }
        let delta = mul(vec, scale);
        let pad_x = radius + delta[0].abs() + 2.0;
        let pad_y = radius + delta[1].abs() + 2.0;
        self.bounds[0] = self.bounds[0].min(center[0] - pad_x);
        self.bounds[1] = self.bounds[1].min(center[1] - pad_y);
        self.bounds[2] = self.bounds[2].max(center[0] + pad_x);
        self.bounds[3] = self.bounds[3].max(center[1] + pad_y);
        self.kernels.push(RbfKernel {
            center,
            radius_sq: radius * radius,
            inv_radius: 1.0 / radius,
            delta,
        });
    }

    pub(super) fn is_empty(&self) -> bool {
        self.kernels.is_empty()
    }

    pub(super) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    #[inline]
    fn eval_forward(&self, pt: [f32; 2]) -> [f32; 2] {
        let mut cur = pt;
        for k in &self.kernels {
            let rx = cur[0] - k.center[0];
            let ry = cur[1] - k.center[1];
            let r2 = rx * rx + ry * ry;
            if r2 < k.radius_sq {
                let u = r2.sqrt() * k.inv_radius;
                let w = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
                cur[0] += k.delta[0] * w;
                cur[1] += k.delta[1] * w;
            }
        }
        [cur[0] - pt[0], cur[1] - pt[1]]
    }

    /// Invert the sequential forward RBF displacement at destination pixel `dst`.
    #[inline]
    pub(super) fn eval_backward(&self, sx: f32, sy: f32) -> [f32; 2] {
        if self.kernels.is_empty()
            || sx < self.bounds[0]
            || sx > self.bounds[2]
            || sy < self.bounds[1]
            || sy > self.bounds[3]
        {
            return [0.0, 0.0];
        }
        let dst = [sx, sy];
        let mut src = dst;
        for _ in 0..3 {
            let fwd = self.eval_forward(src);
            src = [dst[0] - fwd[0], dst[1] - fwd[1]];
        }
        [src[0] - dst[0], src[1] - dst[1]]
    }
}

/// Exact 3-point quadratic Lagrange interpolation at `t = 0, 2/7, ..., 2` (8 samples).
fn lagrange_3pt_to_8(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2]) -> [[f32; 2]; 8] {
    std::array::from_fn(|i| {
        let t = 2.0 * (i as f32) / 7.0;
        let l0 = 0.5 * (t - 1.0) * (t - 2.0);
        let l1 = -t * (t - 2.0);
        let l2 = 0.5 * t * (t - 1.0);
        [
            l0 * p0[0] + l1 * p1[0] + l2 * p2[0],
            l0 * p0[1] + l1 * p1[1] + l2 * p2[1],
        ]
    })
}

/// Build unified Engine A `Type 1015` (`quangu`, `hegu`, `chin_len`) and `Type 1016` (`face_width`)
/// RBF fields. `Type 1015` runs whenever native 194-pt landmarks are present (`used_type1015 = true`),
/// letting 106-pt-only legacy sessions fall back to the calibrated 106-pt contour basis; `Type 1016`
/// (`face_width`) always runs via `resolve_194_points`.
pub(super) fn build_engine_a_rbfs(
    face: &Face,
    frame: &FaceFrame,
    p: &LiquifyParams,
) -> (ContourRbfField, ContourRbfField, bool) {
    let empty_bounds = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
    let mut main = ContourRbfField {
        kernels: Vec::new(),
        bounds: empty_bounds,
    };
    let mut chin = ContourRbfField {
        kernels: Vec::new(),
        bounds: empty_bounds,
    };

    let Some(pts) = resolve_194_points(face, Some(frame)) else {
        return (main, chin, false);
    };
    let has_native_194 = face
        .landmarks_194
        .as_deref()
        .is_some_and(|raw| raw.len() == lm194::TOTAL && raw.iter().flatten().all(|v| v.is_finite()));

    let jaw = &pts[lm194::JAW];
    let target = pts[54];
    let push_1015 = |out: &mut ContourRbfField, idx: usize, param: f32, factor: f32, signed_deg: f32| {
        if signed_deg.abs() <= 1e-4 || param == 0.0 || factor == 0.0 {
            return;
        }
        let center = jaw[idx];
        let vec = mul(sub(target, center), 2.0 * param);
        let scale = signed_deg.signum() * signed_deg * signed_deg * factor;
        out.push_kernel(center, vec, scale);
    };

    // 1. Type 1015 `chin_len` (Part[21..22]) when native 194-pt landmarks are available.
    let cl_t = (p.chin_len / 100.0).clamp(-1.0, 1.0);
    if has_native_194 && cl_t < -1e-4 {
        // Shorten (Part[21]): 9 nodes jaw[12..=20], deg = cl_t < 0
        const SHORTEN: [(usize, f32, f32); 9] = [
            (12, 0.119, -0.08),
            (13, 0.070, -0.06),
            (14, 0.0875, -0.13),
            (15, 0.0875, 0.01),
            (16, 0.1225, -0.15),
            (17, 0.0875, 0.01),
            (18, 0.0875, -0.13),
            (19, 0.070, -0.06),
            (20, 0.119, -0.08),
        ];
        for (idx, param, factor) in SHORTEN {
            push_1015(&mut chin, idx, param, factor, cl_t);
        }
    } else if has_native_194 && cl_t > 1e-4 {
        // Lengthen (Part[22]): 5 nodes jaw[14..=18], deg = cl_t > 0
        const LENGTHEN: [(usize, f32, f32); 5] = [
            (14, 0.105, -0.06),
            (15, 0.1155, -0.03),
            (16, 0.1155, -0.11),
            (17, 0.1155, -0.03),
            (18, 0.105, -0.06),
        ];
        for (idx, param, factor) in LENGTHEN {
            push_1015(&mut chin, idx, param, factor, cl_t);
        }
    }

    // 2. Type 1016 `face_width` (Part[25..28], L/R independent)
    let (fw_l, fw_r) = split_strength_pair(p.face_width, p.face_width_left, p.face_width_right);
    if fw_l.abs() > 1e-4 || fw_r.abs() > 1e-4 {
        let s1 = lagrange_3pt_to_8(pts[109], pts[114], pts[119]);
        let s2 = lagrange_3pt_to_8(pts[114], pts[119], pts[125]);
        let s3 = lagrange_3pt_to_8(pts[125], pts[131], pts[136]);
        let s4 = lagrange_3pt_to_8(pts[131], pts[136], pts[141]);
        let mut src = [[0.0f32; 2]; 27];
        src[0] = pts[159];
        src[1] = pts[162];
        src[2] = pts[164];
        src[3..8].copy_from_slice(&s1[1..6]);
        src[8..14].copy_from_slice(&s2[2..8]);
        src[14..20].copy_from_slice(&s3[1..7]);
        src[20..24].copy_from_slice(&s4[3..7]);
        src[24] = pts[142];
        src[25] = pts[144];
        src[26] = pts[147];

        let raw_eye = sub(pts[40], pts[22]);
        let eye_len = len(raw_eye);
        let u_eye = if eye_len > 1e-4 {
            [raw_eye[0] / eye_len, raw_eye[1] / eye_len]
        } else {
            frame.ex
        };
        let v_eye = [-u_eye[1], u_eye[0]];
        let glabella = mul(add2(pts[4], pts[13]), 0.5);
        let nose_mid = mul(add2(pts[54], pts[57]), 0.5);
        let sub_chin = mul(add2(pts[58], pts[125]), 0.5);
        let mid_anchors: [[f32; 2]; 13] = [
            pts[192], pts[191], glabella, nose_mid, nose_mid, nose_mid, nose_mid, pts[58],
            sub_chin, sub_chin, sub_chin, sub_chin, sub_chin,
        ];
        let mut tgt = src;
        for k in 0..13 {
            let pair_mid = mul(add2(src[k], src[26 - k]), 0.5);
            let anchor = mid_anchors[k];
            let dy_v = dot(sub(pair_mid, anchor), v_eye);
            let mid_pt = add2(anchor, mul(v_eye, dy_v));
            let dl = len(sub(mid_pt, src[k]));
            let dr = len(sub(mid_pt, src[26 - k]));
            tgt[k] = add2(src[k], mul(u_eye, dl));
            tgt[26 - k] = sub(src[26 - k], mul(u_eye, dr));
        }

        const NARROW_P: [f32; 11] = [
            0.25, 0.1925, 0.175, 0.14, 0.189, 0.1825, 0.1875, 0.2025, 0.35, 0.25, 0.25,
        ];
        const NARROW_F: [f32; 11] = [
            0.06, 0.08, 0.08, 0.08, 0.10, 0.09, 0.09, 0.06, 0.06, 0.05, 0.06,
        ];
        const WIDEN_P: [f32; 12] = [
            0.25, 0.1775, 0.165, 0.14, 0.2275, 0.2175, 0.20, 0.2025, 0.315, 0.195, 0.25, 0.237,
        ];
        const WIDEN_F: [f32; 12] = [
            -0.09, -0.07, -0.08, -0.08, -0.03, -0.03, -0.03, -0.03, -0.04, -0.02, -0.03, -0.01,
        ];

        if fw_l < -1e-4 {
            let s2 = fw_l * fw_l;
            for k in 0..11 {
                let vec = mul(sub(tgt[k], src[k]), 2.0 * NARROW_P[k]);
                main.push_kernel(src[k], vec, s2 * NARROW_F[k]);
            }
        } else if fw_l > 1e-4 {
            let s2 = fw_l * fw_l;
            for k in 0..12 {
                let vec = mul(sub(tgt[k], src[k]), 2.0 * WIDEN_P[k]);
                main.push_kernel(src[k], vec, s2 * WIDEN_F[k]);
            }
        }
        if fw_r < -1e-4 {
            let s2 = fw_r * fw_r;
            for k in 16..=26 {
                let m = 26 - k;
                let vec = mul(sub(tgt[k], src[k]), 2.0 * NARROW_P[m]);
                main.push_kernel(src[k], vec, s2 * NARROW_F[m]);
            }
        } else if fw_r > 1e-4 {
            let s2 = fw_r * fw_r;
            for k in 15..=26 {
                let m = 26 - k;
                let vec = mul(sub(tgt[k], src[k]), 2.0 * WIDEN_P[m]);
                main.push_kernel(src[k], vec, s2 * WIDEN_F[m]);
            }
        }
    }

    if !has_native_194 {
        return (main, chin, false);
    }

    // 3. Type 1015 `hegu` (Part[29..32], L/R independent: narrow 6-node 0.09 > widen 4-node 0.06)
    let (hg_l, hg_r) = split_strength_pair(p.hegu, p.hegu_left, p.hegu_right);
    const HG_NARROW_L: [(usize, f32, f32); 6] = [
        (6, 0.091, 0.02),
        (7, 0.105, 0.05),
        (8, 0.119, 0.09),
        (9, 0.105, 0.02),
        (10, 0.1155, 0.07),
        (11, 0.1225, 0.03),
    ];
    const HG_NARROW_R: [(usize, f32, f32); 6] = [
        (21, 0.1225, 0.03),
        (22, 0.1155, 0.07),
        (23, 0.105, 0.02),
        (24, 0.119, 0.09),
        (25, 0.105, 0.05),
        (26, 0.091, 0.02),
    ];
    const HG_WIDEN_L: [(usize, f32, f32); 4] = [
        (7, 0.1365, -0.02),
        (8, 0.126, -0.04),
        (9, 0.119, -0.06),
        (10, 0.0945, -0.03),
    ];
    const HG_WIDEN_R: [(usize, f32, f32); 4] = [
        (22, 0.0945, -0.03),
        (23, 0.119, -0.06),
        (24, 0.126, -0.04),
        (25, 0.1365, -0.02),
    ];
    if hg_l < -1e-4 {
        for (idx, param, factor) in HG_NARROW_L {
            push_1015(&mut main, idx, param, factor, -hg_l);
        }
    } else if hg_l > 1e-4 {
        for (idx, param, factor) in HG_WIDEN_L {
            push_1015(&mut main, idx, param, factor, hg_l);
        }
    }
    if hg_r < -1e-4 {
        for (idx, param, factor) in HG_NARROW_R {
            push_1015(&mut main, idx, param, factor, -hg_r);
        }
    } else if hg_r > 1e-4 {
        for (idx, param, factor) in HG_WIDEN_R {
            push_1015(&mut main, idx, param, factor, hg_r);
        }
    }

    // 4. Type 1015 `quangu` (Part[33..34], L/R independent)
    let (qg_l, qg_r) = split_strength_pair(p.quangu, p.quangu_left, p.quangu_right);
    const QG_L: [(usize, f32, f32); 5] = [
        (1, 0.1435, 0.07),
        (2, 0.1225, 0.07),
        (3, 0.1365, 0.12),
        (4, 0.105, 0.065),
        (5, 0.1085, 0.035),
    ];
    const QG_R: [(usize, f32, f32); 5] = [
        (27, 0.1085, 0.035),
        (28, 0.105, 0.065),
        (29, 0.1365, 0.12),
        (30, 0.1225, 0.07),
        (31, 0.1435, 0.07),
    ];
    if qg_l.abs() > 1e-4 {
        for (idx, param, factor) in QG_L {
            push_1015(&mut main, idx, param, factor, -qg_l);
        }
    }
    if qg_r.abs() > 1e-4 {
        for (idx, param, factor) in QG_R {
            push_1015(&mut main, idx, param, factor, -qg_r);
        }
    }

    (main, chin, true)
}
