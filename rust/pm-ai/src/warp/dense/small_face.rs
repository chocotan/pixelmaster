use super::{smoothstep, SemanticWarpGuard};
use crate::warp::{FaceFrame, LiquifyParams};
use crate::Face;
use crate::anatomy::lm194;
use crate::warp::uv_mesh::{resolve_194_points, FaceUvAtlas};

#[inline]
fn line_intersection_2d(p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], p4: [f32; 2]) -> [f32; 2] {
    let a1 = (p1[1] - p2[1]) as f64;
    let b1 = (p2[0] - p1[0]) as f64;
    let c1 = p1[0] as f64 * p2[1] as f64 - p2[0] as f64 * p1[1] as f64;
    let a2 = (p3[1] - p4[1]) as f64;
    let b2 = (p4[0] - p3[0]) as f64;
    let c2 = p3[0] as f64 * p4[1] as f64 - p4[0] as f64 * p3[1] as f64;
    let d = a1 * b2 - a2 * b1;
    if d.abs() < 1e-8 {
        return [0.5 * (p1[0] + p2[0]), 0.5 * (p1[1] + p2[1])];
    }
    [((b1 * c2 - b2 * c1) / d) as f32, ((a2 * c1 - a1 * c2) / d) as f32]
}

fn select_head_pose_class(pts194: &[[f32; 2]; 194]) -> usize {
    let inter = line_intersection_2d(pts194[21], pts194[39], pts194[54], pts194[55]);
    let dl = (inter[0] - pts194[109][0]).hypot(inter[1] - pts194[109][1]);
    let dr = (inter[0] - pts194[141][0]).hypot(inter[1] - pts194[141][1]);
    if dl >= 3.06 * dr {
        return 2;
    }
    if dr >= 3.06 * dl {
        return 1;
    }
    let p57 = pts194[57];
    let (mut lmin, mut lmax) = (f32::INFINITY, 0.0f32);
    for i in 113..=117 {
        let d = (pts194[i][0] - p57[0]).hypot(pts194[i][1] - p57[1]);
        lmin = lmin.min(d);
        lmax = lmax.max(d);
    }
    if lmin <= 1e-4 || lmax * 0.40 >= lmin {
        return 1;
    }
    let (mut rmin, mut rmax) = (f32::INFINITY, 0.0f32);
    for i in 133..=137 {
        let d = (pts194[i][0] - p57[0]).hypot(pts194[i][1] - p57[1]);
        rmin = rmin.min(d);
        rmax = rmax.max(d);
    }
    if rmin <= 1e-4 || rmax * 0.40 >= rmin {
        return 2;
    }
    0
}

#[inline]
fn orient2d_f64(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

#[inline]
fn in_ccw_circumcircle(a: [f64; 2], b: [f64; 2], c: [f64; 2], p: [f64; 2]) -> bool {
    let ax = a[0] - p[0];
    let ay = a[1] - p[1];
    let bx = b[0] - p[0];
    let by = b[1] - p[1];
    let cx = c[0] - p[0];
    let cy = c[1] - p[1];
    let det = (ax * ax + ay * ay) * (bx * cy - by * cx)
        - (bx * bx + by * by) * (ax * cy - ay * cx)
        + (cx * cx + cy * cy) * (ax * by - ay * bx);
    det > 1e-9
}

/// Deterministic Bowyer-Watson 2D Delaunay triangulation for small landmark meshes (<= 256 pts).
fn delaunay_2d(pts: &[[f32; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut min_x = f64::INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut coords = Vec::with_capacity(n + 3);
    for &p in pts {
        let x = p[0] as f64;
        let y = p[1] as f64;
        if !x.is_finite() || !y.is_finite() {
            return Vec::new();
        }
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
        coords.push([x, y]);
    }
    let dx = (max_x - min_x).max(1.0);
    let dy = (max_y - min_y).max(1.0);
    let dmax = dx.max(dy);
    let mid_x = 0.5 * (min_x + max_x);
    let mid_y = 0.5 * (min_y + max_y);
    // Super-triangle vertices at indices n, n+1, n+2 in strict CCW order
    coords.push([mid_x - 20.0 * dmax, mid_y - 4.0 * dmax]);
    coords.push([mid_x + 20.0 * dmax, mid_y - 4.0 * dmax]);
    coords.push([mid_x, mid_y + 20.0 * dmax]);
    let mut tris: Vec<[usize; 3]> = vec![[n, n + 1, n + 2]];

    for p_idx in 0..n {
        let p = coords[p_idx];
        let mut bad_edges: Vec<[usize; 2]> = Vec::new();
        let mut kept: Vec<[usize; 3]> = Vec::with_capacity(tris.len());
        for t in tris.drain(..) {
            if in_ccw_circumcircle(coords[t[0]], coords[t[1]], coords[t[2]], p) {
                bad_edges.push([t[0], t[1]]);
                bad_edges.push([t[1], t[2]]);
                bad_edges.push([t[2], t[0]]);
            } else {
                kept.push(t);
            }
        }
        tris = kept;
        for i in 0..bad_edges.len() {
            let e = bad_edges[i];
            let mut shared = false;
            for (j, other) in bad_edges.iter().enumerate() {
                if i != j
                    && ((e[0] == other[0] && e[1] == other[1])
                        || (e[0] == other[1] && e[1] == other[0]))
                {
                    shared = true;
                    break;
                }
            }
            if !shared {
                let o = orient2d_f64(coords[e[0]], coords[e[1]], p);
                if o > 1e-10 {
                    tris.push([e[0], e[1], p_idx]);
                } else if o < -1e-10 {
                    tris.push([e[1], e[0], p_idx]);
                }
            }
        }
    }

    tris.retain(|t| t[0] < n && t[1] < n && t[2] < n);
    tris
}

/// Unified 125-vertex Delaunay mesh field for `face_small`, split `face_width` (forehead/cheeks/jaw),
/// and true 3D perspective `FaceWarp3D` (`face3d_pitch`, `face3d_yaw`, `face3d_roll`).
/// Inner 101 anatomical vertices use real 194-point landmarks (including 7 forehead points) +
/// true 3D Euler pose when available; 24 outer contour anchors remain strictly pinned (`0` bg warp).
pub(super) struct SmallFaceField {
    fw: usize,
    fh: usize,
    ox: usize,
    oy: usize,
    rw: usize,
    rh: usize,
    /// Conservative source-pixel bounding box `[x0, y0, x1, y1]`.
    bounds: [f32; 4],
    /// Backward displacement `(dx, dy)` in full source pixels, tight sub-rect length `rw * rh * 2`.
    xy: Vec<f32>,
}

impl SmallFaceField {
    pub(super) fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        guard: Option<&SemanticWarpGuard>,
        sw: f32,
        sh: f32,
        fw: usize,
        fh_grid: usize,
    ) -> Option<Self> {
        let small_t = (p.face_small / 100.0).clamp(-1.0, 1.0);
        let fw_l_t = ((p.face_width + p.face_width_left) / 100.0).clamp(-1.0, 1.25);
        let fw_r_t = ((p.face_width + p.face_width_right) / 100.0).clamp(-1.0, 1.25);
        let f3_pitch = (p.face3d_pitch / 100.0).clamp(-1.0, 1.0);
        let f3_yaw = (p.face3d_yaw / 100.0).clamp(-1.0, 1.0);
        let f3_roll = (p.face3d_roll / 100.0).clamp(-1.0, 1.0);
        let f3_active = f3_pitch.abs() > 1e-4 || f3_yaw.abs() > 1e-4 || f3_roll.abs() > 1e-4;
        if small_t == 0.0
            && fw_l_t.abs() <= 1e-4
            && fw_r_t.abs() <= 1e-4
            && !f3_active
        {
            return None;
        }
        let pts = resolve_194_points(face, Some(frame))?;
        let ex = frame.ex;
        let ey = frame.ey;
        let bw = frame.bw.max(8.0);
        let fh_face = frame.fh.max(8.0);
        let sw_safe = sw.max(1.0);
        let sh_safe = sh.max(1.0);

        // 1. Assemble 125 vertices (`HeadNarrow` topology): 0..101 inner face + 7 real forehead + 24 outer anchors.
        let mut src = [[0.0f32; 2]; 125];
        src[0..18].copy_from_slice(&pts[0..18]);   // eyebrows (18)
        src[18..26].copy_from_slice(&pts[lm194::LEFT_EYE]);
        src[26] = pts[lm194::LEFT_PUPIL];
        src[27..35].copy_from_slice(&pts[lm194::RIGHT_EYE]);
        src[35] = pts[lm194::RIGHT_PUPIL];
        src[36..55].copy_from_slice(&pts[54..73]); // nose (19)
        src[55..77].copy_from_slice(&pts[73..95]); // mouth (22)
        for k in 0..17 {
            src[77 + k] = pts[109 + k * 2];        // 17 jaw contour pts (109..141 step 2)
        }
        let fore_idx = [144usize, 147, 150, 153, 156, 159, 162];
        for (k, &fi) in fore_idx.iter().enumerate() {
            src[94 + k] = pts[fi];                 // 7 real forehead dome pts
        }

        // True 3D Euler pose (`pose_euler`) when available; fallback to bilateral cheek yaw ratio.
        let (pitch_deg, yaw_deg) = if let Some([p_e, y_e, _]) = face.pose_euler {
            if p_e.is_finite() && y_e.is_finite() {
                (p_e, y_e)
            } else {
                (0.0, 0.0)
            }
        } else {
            let dl = (pts[54][0] - pts[109][0]).hypot(pts[54][1] - pts[109][1]);
            let dr = (pts[54][0] - pts[141][0]).hypot(pts[54][1] - pts[141][1]);
            (0.0, ((dl - dr) / (dl + dr).max(1.0)).clamp(-0.9, 0.9) * 65.0)
        };
        let w_x = (yaw_deg.clamp(-70.0, 70.0) + 80.0) / 160.0;
        let w_y = (pitch_deg.clamp(-70.0, 70.0) + 80.0) / 160.0;
        let c_pt = [
            pts[109][0] * (1.0 - w_x) + pts[141][0] * w_x,
            src[97][1] * (1.0 - w_y) + pts[125][1] * w_y,
        ];

        let pose_cls = select_head_pose_class(&pts);
        let contour_factor = &FaceUvAtlas::global().head_contour_factors()[pose_cls];
        let mut min_y_18_n = 1.0f32;
        for k in 0..24 {
            let dx = src[77 + k][0] - c_pt[0];
            let dy = src[77 + k][1] - c_pt[1];
            min_y_18_n = min_y_18_n.min((c_pt[1] + 1.8 * dy) / sh_safe);
            src[101 + k] = [
                c_pt[0] + contour_factor[k] * dx,
                c_pt[1] + contour_factor[k] * dy,
            ];
        }

        // 2. Border-aware shrink anchor S near nasal radix `pts[54]` matching `HeadNarrow`.
        let face_size = ((face.bbox[2] - face.bbox[0]) / sw_safe)
            .max((face.bbox[3] - face.bbox[1]) / sh_safe)
            .clamp(0.0, 1.0);
        let border_scale = ((face_size - 0.10).max(0.0) * 8.0).min(3.0);
        let mut min_x_n = 1.0f32;
        let mut max_x_n = 0.0f32;
        let mut max_y_n = 0.0f32;
        for &pt in &src[0..101] {
            min_x_n = min_x_n.min(pt[0] / sw_safe);
            max_x_n = max_x_n.max(pt[0] / sw_safe);
            max_y_n = max_y_n.max(pt[1] / sh_safe);
        }
        let base_s = pts[54];
        let mut sx_n = base_s[0] / sw_safe;
        let mut sy_n = base_s[1] / sh_safe;
        if min_x_n < 0.20 {
            sx_n = (sx_n + (min_x_n - 0.20).max(-0.20) * 0.50 * border_scale).max(0.0001);
        }
        if max_x_n > 0.80 {
            sx_n = (sx_n + (max_x_n - 0.80).min(0.20) * 0.50 * border_scale).min(0.9999);
        }
        if min_y_18_n < 0.0 {
            sy_n = (sy_n + min_y_18_n.max(-0.20) * 0.25 * border_scale).max(0.0001);
        }
        if max_y_n > 0.80 {
            sy_n = (sy_n + (max_y_n - 0.80).min(0.20) * 0.50 * border_scale).min(0.9999);
        }
        let s_pt = [
            (sx_n * sw_safe).clamp(base_s[0] - 0.14 * bw, base_s[0] + 0.14 * bw),
            (sy_n * sh_safe).clamp(base_s[1] - 0.14 * fh_face, base_s[1] + 0.14 * fh_face),
        ];

        // 3. Deform inner vertices 0..101 (`face_small`, split `face_width`, and `FaceWarp3D`).
        let mut dst = src;
        // Only legacy 106-point sessions reach this branch with nonzero small_t.
        let small_strength = (0.50 * (s_pt[1] / sh_safe) + 0.80).clamp(0.0, 1.0) * 0.10 * small_t;
        let half_bw = (0.5 * bw).max(1.0);
        let max_l = (77..=85)
            .map(|k| -((src[k][0] - s_pt[0]) * ex[0] + (src[k][1] - s_pt[1]) * ex[1]))
            .fold(0.20 * bw, f32::max);
        let max_r = (85..=93)
            .map(|k| (src[k][0] - s_pt[0]) * ex[0] + (src[k][1] - s_pt[1]) * ex[1])
            .fold(0.20 * bw, f32::max);
        let yaw_l = smoothstep(0.32, 0.78, max_l / half_bw);
        let yaw_r = smoothstep(0.32, 0.78, max_r / half_bw);

        // Precompute 3D Euler rotation matrix + perspective parameters for FaceWarp3D
        let pitch_rad = f3_pitch * 0.21;
        let yaw_rad = f3_yaw * 0.25;
        let roll_rad = f3_roll * 0.12;
        let (sp, cp) = pitch_rad.sin_cos();
        let (sy_r, cy_r) = yaw_rad.sin_cos();
        let (sr, cr) = roll_rad.sin_cos();
        let pivot_3d = [
            0.5 * (pts[55][0] + frame.nose_center[0]),
            0.5 * (pts[55][1] + frame.nose_center[1]),
        ];
        let focal = 2.6 * bw;
        let z_pivot = 0.10 * bw;

        for i in 0..101 {
            let mut p_v = src[i];
            if small_strength != 0.0 {
                p_v[0] -= (p_v[0] - s_pt[0]) * small_strength;
                p_v[1] -= (p_v[1] - s_pt[1]) * small_strength;
            }
            if fw_l_t.abs() > 1e-4 || fw_r_t.abs() > 1e-4 {
                let rx = p_v[0] - s_pt[0];
                let ry = p_v[1] - s_pt[1];
                let lx = rx * ex[0] + ry * ex[1];
                let s_lr = smoothstep(-0.08 * bw, 0.08 * bw, lx);
                let fw_t = fw_l_t * (1.0 - s_lr) + fw_r_t * s_lr;
                let yaw_lr = yaw_l * (1.0 - s_lr) + yaw_r * s_lr;
                let fw_amp = (fw_t * 0.036 * yaw_lr).clamp(-0.048, 0.052);
                // Keep interior organs and central bangs rigid while narrowing outer cheek/jaw/temple
                let w_core = if i >= 77 && i < 94 {
                    1.0
                } else if i >= 94 {
                    0.65 * smoothstep(0.24 * bw, 0.44 * bw, lx.abs())
                } else if i < 18 {
                    0.22 * smoothstep(0.28 * bw, 0.46 * bw, lx.abs())
                } else {
                    smoothstep(0.32 * bw, 0.50 * bw, lx.abs())
                };
                let d_lx = lx * fw_amp * w_core;
                p_v[0] += ex[0] * d_lx;
                p_v[1] += ex[1] * d_lx;
            }
            if f3_active {
                let rx = p_v[0] - pivot_3d[0];
                let ry = p_v[1] - pivot_3d[1];
                let lx = rx * ex[0] + ry * ex[1];
                let ly = rx * ey[0] + ry * ey[1];
                let lz = if i < 18 {
                    0.15 * bw
                } else if i < 36 {
                    0.16 * bw
                } else if i <= 40 {
                    let ridge = [0.20f32, 0.27, 0.34, 0.39, 0.36];
                    ridge[i - 36] * bw
                } else if i < 55 {
                    0.26 * bw
                } else if i < 77 {
                    0.22 * bw
                } else if i < 94 {
                    let nx = (lx / (0.56 * bw)).clamp(-1.0, 1.0);
                    (1.0 - nx * nx) * 0.14 * bw
                } else {
                    let nx = (lx / (0.56 * bw)).clamp(-1.0, 1.0);
                    (1.0 - nx * nx) * 0.13 * bw
                } - z_pivot;

                // Rx(pitch)
                let y1 = ly * cp - lz * sp;
                let z1 = ly * sp + lz * cp;
                // Ry(yaw)
                let x2 = lx * cy_r + z1 * sy_r;
                let z2 = -lx * sy_r + z1 * cy_r;
                // Rz(roll)
                let x3 = x2 * cr - y1 * sr;
                let y3 = x2 * sr + y1 * cr;
                let persp = focal / (focal - z2).max(0.45 * focal);
                let nx_local = x3 * persp;
                let ny_local = y3 * persp;
                let silhouette_blend = if i >= 77 { 0.78 } else { 1.0 };
                let dx_l = (nx_local - lx) * silhouette_blend;
                let dy_l = (ny_local - ly) * silhouette_blend;
                p_v[0] += ex[0] * dx_l + ey[0] * dy_l;
                p_v[1] += ex[1] * dx_l + ey[1] * dy_l;
            }
            dst[i] = p_v;
        }

        // 4. Triangulate in source space & rasterize backward displacement (`src - dst`) on `(fw, fh_grid)`.
        let tris = delaunay_2d(&src);
        if tris.is_empty() {
            return None;
        }
        let mut bx0 = sw_safe;
        let mut by0 = sh_safe;
        let mut bx1 = 0.0f32;
        let mut by1 = 0.0f32;
        for &p_a in &src[101..125] {
            bx0 = bx0.min(p_a[0]);
            by0 = by0.min(p_a[1]);
            bx1 = bx1.max(p_a[0]);
            by1 = by1.max(p_a[1]);
        }
        let fscale_x = fw as f32 / sw_safe;
        let fscale_y = fh_grid as f32 / sh_safe;
        let organ_shield_width_only = small_t.abs() <= 1e-4 && !f3_active;

        struct SmallTri {
            p0: [f32; 2],
            p1: [f32; 2],
            p2: [f32; 2],
            d0: [f32; 2],
            d1: [f32; 2],
            d2: [f32; 2],
            inv_det: f32,
            min_x: usize,
            max_x: usize,
            min_y: usize,
            max_y: usize,
        }

        let mut active_tris = Vec::with_capacity(tris.len());
        for [i0, i1, i2] in tris {
            let d0 = [src[i0][0] - dst[i0][0], src[i0][1] - dst[i0][1]];
            let d1 = [src[i1][0] - dst[i1][0], src[i1][1] - dst[i1][1]];
            let d2 = [src[i2][0] - dst[i2][0], src[i2][1] - dst[i2][1]];
            if d0[0].abs() + d0[1].abs() + d1[0].abs() + d1[1].abs() + d2[0].abs() + d2[1].abs()
                < 1e-4
            {
                continue;
            }
            let p0 = [
                (dst[i0][0] + 0.5) * fscale_x - 0.5,
                (dst[i0][1] + 0.5) * fscale_y - 0.5,
            ];
            let p1 = [
                (dst[i1][0] + 0.5) * fscale_x - 0.5,
                (dst[i1][1] + 0.5) * fscale_y - 0.5,
            ];
            let p2 = [
                (dst[i2][0] + 0.5) * fscale_x - 0.5,
                (dst[i2][1] + 0.5) * fscale_y - 0.5,
            ];
            let det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
            if det.abs() < 1e-5 {
                continue;
            }
            let min_x = p0[0].min(p1[0]).min(p2[0]).floor().clamp(0.0, (fw - 1) as f32) as usize;
            let max_x = p0[0].max(p1[0]).max(p2[0]).ceil().clamp(0.0, (fw - 1) as f32) as usize;
            let min_y =
                p0[1].min(p1[1]).min(p2[1]).floor().clamp(0.0, (fh_grid - 1) as f32) as usize;
            let max_y =
                p0[1].max(p1[1]).max(p2[1]).ceil().clamp(0.0, (fh_grid - 1) as f32) as usize;
            active_tris.push(SmallTri {
                p0,
                p1,
                p2,
                d0,
                d1,
                d2,
                inv_det: 1.0 / det,
                min_x,
                max_x,
                min_y,
                max_y,
            });
        }

        if active_tris.is_empty() {
            return None;
        }
        let mut gx0 = fw;
        let mut gy0 = fh_grid;
        let mut gx1 = 0usize;
        let mut gy1 = 0usize;
        for tri in &active_tris {
            gx0 = gx0.min(tri.min_x);
            gy0 = gy0.min(tri.min_y);
            gx1 = gx1.max(tri.max_x);
            gy1 = gy1.max(tri.max_y);
        }
        if gx0 > gx1 || gy0 > gy1 {
            return None;
        }
        let ox = gx0.saturating_sub(1);
        let oy = gy0.saturating_sub(1);
        let ex = (gx1 + 1).min(fw - 1);
        let ey = (gy1 + 1).min(fh_grid - 1);
        let rw = ex - ox + 1;
        let rh = ey - oy + 1;
        let mut xy = vec![0.0f32; rw * rh * 2];

        let n_threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 8))
            .unwrap_or(4);
        let rows_per_chunk = rh.div_ceil(n_threads).max(1);
        let inv_fscale_x = 1.0 / fscale_x;
        let inv_fscale_y = 1.0 / fscale_y;
        let inv_sw_safe = 1.0 / sw_safe;
        let inv_sh_safe = 1.0 / sh_safe;

        use rayon::prelude::*;
        let tris_ref = &active_tris;
        xy.par_chunks_mut(rows_per_chunk * rw * 2)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let y_start = oy + chunk_idx * rows_per_chunk;
                let chunk_rows = chunk.len() / (rw * 2);
                let y_end = y_start + chunk_rows;
                for tri in tris_ref {
                    if tri.max_y < y_start || tri.min_y >= y_end {
                        continue;
                    }
                    let ry0 = tri.min_y.max(y_start);
                    let ry1 = tri.max_y.min(y_end - 1);
                    let p0 = tri.p0;
                    let p1 = tri.p1;
                    let p2 = tri.p2;
                    let d0 = tri.d0;
                    let d1 = tri.d1;
                    let d2 = tri.d2;
                    let inv_det = tri.inv_det;
                    for py_i in ry0..=ry1 {
                        let py = py_i as f32;
                        let vd_y = (py + 0.5) * inv_fscale_y - 0.5;
                        let row_off = (py_i - y_start) * rw * 2;
                        for px_i in tri.min_x..=tri.max_x {
                            let px = px_i as f32;
                            let w0 = ((p1[0] - px) * (p2[1] - py)
                                - (p2[0] - px) * (p1[1] - py))
                                * inv_det;
                            if w0 < -1e-4 {
                                continue;
                            }
                            let w1 = ((p2[0] - px) * (p0[1] - py)
                                - (p0[0] - px) * (p2[1] - py))
                                * inv_det;
                            if w1 < -1e-4 {
                                continue;
                            }
                            let w2 = 1.0 - w0 - w1;
                            if w2 < -1e-4 {
                                continue;
                            }
                            let w0 = w0.max(0.0);
                            let w1 = w1.max(0.0);
                            let w2 = w2.max(0.0);
                            let wsum = (w0 + w1 + w2).max(1e-6);
                            let inv_wsum = 1.0 / wsum;
                            let mut dx = (w0 * d0[0] + w1 * d1[0] + w2 * d2[0]) * inv_wsum;
                            let mut dy = (w0 * d0[1] + w1 * d1[1] + w2 * d2[1]) * inv_wsum;

                            let vd_x = (px + 0.5) * inv_fscale_x - 0.5;
                            let vs_u = ((vd_x + dx) * inv_sw_safe).clamp(0.0, 1.0);
                            let vs_v = ((vd_y + dy) * inv_sh_safe).clamp(0.0, 1.0);
                            let edge_f = smoothstep(0.0, 0.025, vs_u)
                                * smoothstep(0.0, 0.025, 1.0 - vs_u)
                                * smoothstep(0.0, 0.025, vs_v)
                                * smoothstep(0.0, 0.025, 1.0 - vs_v);
                            dx *= edge_f;
                            dy *= edge_f;

                            if let Some(g) = guard {
                                let fx = px_i as f32;
                                let fy = py_i as f32;
                                let mut allow = g.small_face_at(fx, fy);
                                if organ_shield_width_only {
                                    allow *= 1.0 - 0.85 * g.organ_lock_at(fx, fy);
                                }
                                dx *= allow;
                                dy *= allow;
                            }
                            let idx = row_off + (px_i - ox) * 2;
                            chunk[idx] = dx;
                            chunk[idx + 1] = dy;
                        }
                    }
                }
            });

        Some(Self {
            fw,
            fh: fh_grid,
            ox,
            oy,
            rw,
            rh,
            bounds: [
                (bx0 - 8.0).clamp(0.0, sw_safe),
                (by0 - 8.0).clamp(0.0, sh_safe),
                (bx1 + 8.0).clamp(0.0, sw_safe),
                (by1 + 8.0).clamp(0.0, sh_safe),
            ],
            xy,
        })
    }

    #[inline]
    pub(super) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    #[inline]
    fn sample_grid(&self, x: usize, y: usize) -> (f32, f32) {
        if x < self.ox || y < self.oy {
            return (0.0, 0.0);
        }
        let lx = x - self.ox;
        let ly = y - self.oy;
        if lx >= self.rw || ly >= self.rh {
            return (0.0, 0.0);
        }
        let i = (ly * self.rw + lx) * 2;
        (self.xy[i], self.xy[i + 1])
    }

    #[inline]
    pub(super) fn eval(&self, sx: f32, sy: f32, fscale_x: f32, fscale_y: f32) -> (f32, f32) {
        if sx < self.bounds[0] || sx > self.bounds[2] || sy < self.bounds[1] || sy > self.bounds[3] {
            return (0.0, 0.0);
        }
        let fx = ((sx + 0.5) * fscale_x - 0.5).clamp(0.0, (self.fw - 1) as f32);
        let fy = ((sy + 0.5) * fscale_y - 0.5).clamp(0.0, (self.fh - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.fw - 1);
        let y1 = (y0 + 1).min(self.fh - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let (dx00, dy00) = self.sample_grid(x0, y0);
        let (dx10, dy10) = self.sample_grid(x1, y0);
        let (dx01, dy01) = self.sample_grid(x0, y1);
        let (dx11, dy11) = self.sample_grid(x1, y1);
        let dx_t = dx00 + (dx10 - dx00) * tx;
        let dx_b = dx01 + (dx11 - dx01) * tx;
        let dy_t = dy00 + (dy10 - dy00) * tx;
        let dy_b = dy01 + (dy11 - dy01) * tx;
        (dx_t + (dx_b - dx_t) * ty, dy_t + (dy_b - dy_t) * ty)
    }
}
