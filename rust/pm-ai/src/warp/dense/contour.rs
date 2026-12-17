mod fluency;

use super::{smoothstep, SemanticWarpGuard};
use crate::warp::{FaceFrame, LiquifyParams};
use crate::Face;
use fluency::{CheekFluencySide, FluencyGrid};

const CONTOUR_KNOTS: usize = 33;

#[inline]
fn raised_cosine(x: f32, center: f32, half_width: f32) -> f32 {
    let d = ((x - center) / half_width.max(1e-4)).abs();
    if d >= 1.0 {
        0.0
    } else {
        0.5 * (1.0 + (std::f32::consts::PI * d).cos())
    }
}

/// Smooth 33-knot continuous canonical face-space contour deformation field for one face.
pub(super) struct CanonicalContourField {
    origin: [f32; 2],
    ex: [f32; 2],
    ey: [f32; 2],
    bw: f32,
    fh: f32,
    ly_min: f32,
    ly_max: f32,
    /// Bounding box in source pixels `[x0, y0, x1, y1]`.
    bounds: [f32; 4],
    /// Left contour local X (negative relative to midline) at each vertical knot.
    x_left: [f32; CONTOUR_KNOTS],
    /// Right contour local X (positive relative to midline) at each vertical knot.
    x_right: [f32; CONTOUR_KNOTS],
    /// Signed inward push amplitude in pixels (`>0` slims inward) at each knot.
    inward_left: [f32; CONTOUR_KNOTS],
    inward_right: [f32; CONTOUR_KNOTS],
    /// Vertical shift in face-Y (`>0` pulls chin downward) at each knot.
    dy_left: [f32; CONTOUR_KNOTS],
    dy_right: [f32; CONTOUR_KNOTS],
    /// Chin-tip vertical projection (`chin_len`, `dianxiaba`, `face_small`, `chin_sharp`).
    chin_pt: [f32; 2],
    chin_dy: f32,
    /// Pre-sampled bilinear lookup for curvature-regularized cheek fluency (`face_fluency`).
    fluency_grid: Option<FluencyGrid>,
    /// Fallback 3 protection ellipses when `SemanticWarpGuard` is absent.
    prot_ellipses: [[f32; 4]; 3],
}

impl CanonicalContourField {
    pub(super) fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        use_neural_slim: bool,
        has_smooth_flow: bool,
        guard: Option<&SemanticWarpGuard>,
        fscale_x: f32,
        fscale_y: f32,
    ) -> Option<Self> {
        let lm = &face.landmarks;
        if lm.len() != 106 {
            return None;
        }
        let ex = frame.ex;
        let ey = frame.ey;
        let bw = frame.bw;
        let fh = frame.fh;
        let inner_mid = [0.5 * (lm[39][0] + lm[89][0]), 0.5 * (lm[39][1] + lm[89][1])];
        let origin = [
            0.6 * inner_mid[0] + 0.4 * lm[73][0],
            0.6 * inner_mid[1] + 0.4 * lm[73][1],
        ];
        let to_local = |pt: [f32; 2]| -> [f32; 2] {
            let dx = pt[0] - origin[0];
            let dy = pt[1] - origin[1];
            [dx * ex[0] + dy * ex[1], dx * ey[0] + dy * ey[1]]
        };

        // Extrapolate temple anchors above lm[1]/lm[17] at outer brow tail height.
        let l_brow_dy = ((lm[1][0] - lm[43][0]) * ey[0] + (lm[1][1] - lm[43][1]) * ey[1]).max(0.06 * fh);
        let r_brow_dy = ((lm[17][0] - lm[101][0]) * ey[0] + (lm[17][1] - lm[101][1]) * ey[1]).max(0.06 * fh);
        let temple_l = [lm[1][0] - ey[0] * 0.95 * l_brow_dy, lm[1][1] - ey[1] * 0.95 * l_brow_dy];
        let temple_r = [lm[17][0] - ey[0] * 0.95 * r_brow_dy, lm[17][1] - ey[1] * 0.95 * r_brow_dy];

        // InsightFace 2D-106 left & right jaw contour chains (top -> chin tip).
        const LEFT_CHAIN: [usize; 17] = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4, 5, 6, 7, 8, 0];
        const RIGHT_CHAIN: [usize; 17] = [17, 25, 26, 27, 28, 29, 30, 31, 32, 18, 19, 20, 21, 22, 23, 24, 0];

        let mut pts_l = Vec::with_capacity(18);
        pts_l.push(to_local(temple_l));
        for &idx in &LEFT_CHAIN {
            let p = to_local(lm[idx]);
            // Skip degenerate interior placeholders on partial synthetic faces while keeping chin tip (idx=0).
            if idx != 0 && p[0] > -0.10 * bw {
                continue;
            }
            pts_l.push(p);
        }
        let mut pts_r = Vec::with_capacity(18);
        pts_r.push(to_local(temple_r));
        for &idx in &RIGHT_CHAIN {
            let p = to_local(lm[idx]);
            if idx != 0 && p[0] < 0.10 * bw {
                continue;
            }
            pts_r.push(p);
        }

        // Sort strictly by local Y so polyline interpolation is well-defined even under head tilt.
        pts_l.sort_by(|a, b| a[1].total_cmp(&b[1]));
        pts_r.sort_by(|a, b| a[1].total_cmp(&b[1]));

        let ly_min = pts_l[0][1].min(pts_r[0][1]);
        let ly_max = to_local(lm[0])[1].max(pts_l.last().unwrap()[1]).max(pts_r.last().unwrap()[1]);
        if ly_max - ly_min < 8.0 {
            return None;
        }

        let sample_chain = |pts: &[[f32; 2]], y: f32| -> f32 {
            if y <= pts[0][1] {
                return pts[0][0];
            }
            for w in pts.windows(2) {
                if y <= w[1][1] {
                    let span = (w[1][1] - w[0][1]).max(1e-4);
                    let t = ((y - w[0][1]) / span).clamp(0.0, 1.0);
                    return w[0][0] + (w[1][0] - w[0][0]) * t;
                }
            }
            pts.last().unwrap()[0]
        };

        let mut x_left = [0.0f32; CONTOUR_KNOTS];
        let mut x_right = [0.0f32; CONTOUR_KNOTS];
        for k in 0..CONTOUR_KNOTS {
            let t = k as f32 / (CONTOUR_KNOTS - 1) as f32;
            let y = ly_min + t * (ly_max - ly_min);
            x_left[k] = sample_chain(&pts_l, y).min(-0.02 * bw);
            x_right[k] = sample_chain(&pts_r, y).max(0.02 * bw);
        }

        // True 3/4 profile yaw attenuation: far occluded side decays smoothly all the way to 0.0
        // (eliminating far-side eye socket and nose wing distortion on profile angles).
        let w_l_max = x_left.iter().map(|v| -v).fold(0.0f32, f32::max);
        let w_r_max = x_right.iter().copied().fold(0.0f32, f32::max);
        let half_bw = (0.5 * bw).max(1.0);
        let yaw_l = smoothstep(0.32, 0.78, w_l_max / half_bw);
        let yaw_r = smoothstep(0.32, 0.78, w_r_max / half_bw);

        // Curvature-regularized arc-length Facial Fluency (`face_fluency`, 0..100):
        // Attenuate analytic CheekFluencySide when neural `face_smooth_flow` is active so real
        // portraits avoid double-stacking along occluded cheek/jaw boundaries.
        let fluency_t = (p.face_fluency / 100.0).clamp(0.0, 1.0);
        let contour_fluency_t = if has_smooth_flow {
            fluency_t * 0.35
        } else {
            fluency_t
        };
        let fluency_left = CheekFluencySide::build(
            &pts_l,
            origin,
            ex,
            ey,
            bw,
            -1.0,
            contour_fluency_t,
            yaw_l,
            guard,
            fscale_x,
            fscale_y,
        );
        let fluency_right = CheekFluencySide::build(
            &pts_r,
            origin,
            ex,
            ey,
            bw,
            1.0,
            contour_fluency_t,
            yaw_r,
            guard,
            fscale_x,
            fscale_y,
        );

        let smooth_arr = |arr: &mut [f32; CONTOUR_KNOTS], passes: usize| {
            for _ in 0..passes {
                let prev = *arr;
                for k in 1..(CONTOUR_KNOTS - 1) {
                    arr[k] = 0.25 * prev[k - 1] + 0.50 * prev[k] + 0.25 * prev[k + 1];
                }
            }
        };
        // Gently denoise x_left / x_right knot positions themselves so the eval contour edge is C² smooth.
        smooth_arr(&mut x_left, 2);
        smooth_arr(&mut x_right, 2);

        // Slider strengths (-1..1 or 0..1)
        // Note: `face_small` is handled exclusively by `SmallFaceField` (Layer 2.5) so it never
        // double-stacks with jawline contour pushes or squashes the chin into the lips.
        let slim_l_t = ((p.face_slim + p.face_slim_left) / 100.0).clamp(-1.0, 1.25);
        let slim_r_t = ((p.face_slim + p.face_slim_right) / 100.0).clamp(-1.0, 1.25);
        let cl_t = (p.chin_len / 100.0).clamp(-1.0, 1.0);
        let cs_l_t = ((p.chin_sharp + p.chin_sharp_left) / 100.0).clamp(-1.0, 1.25);
        let cs_r_t = ((p.chin_sharp + p.chin_sharp_right) / 100.0).clamp(-1.0, 1.25);
        let cs_t = 0.5 * (cs_l_t + cs_r_t);
        let qg_l_t = ((p.quangu + p.quangu_left) / 100.0).clamp(-1.0, 1.25);
        let qg_r_t = ((p.quangu + p.quangu_right) / 100.0).clamp(-1.0, 1.25);
        let hg_l_t = ((p.hegu + p.hegu_left) / 100.0).clamp(-1.0, 1.25);
        let hg_r_t = ((p.hegu + p.hegu_right) / 100.0).clamp(-1.0, 1.25);
        let tp_l_t = ((p.temple + p.temple_left) / 100.0).clamp(-1.0, 1.25);
        let tp_r_t = ((p.temple + p.temple_right) / 100.0).clamp(-1.0, 1.25);
        let dxb_t = (p.dianxiaba / 100.0).clamp(-1.0, 1.0);
        let sxb_t = (p.shouxiaba / 100.0).clamp(-1.0, 1.0);
        let fhw_t = (p.forehead_width / 100.0).clamp(-1.0, 1.0);

        // Calibrated smooth-basis amplitudes (C² linear summation along the jawline has zero blob scalloping).
        // Note: `face_small` & `face_width` are handled by `SmallFaceField`; `v_face`, `short_face`,
        // and `chin_tuck` are handled by the canonical 526-vertex `UvMeshField` (zero double-stacking).
        let slim_amp = if use_neural_slim { 0.0 } else { 0.056 * bw };
        let quad_curve = |t: f32| t * (0.28 + 0.72 * t.abs());
        let qg_amp_l = quad_curve(qg_l_t) * 0.014 * bw;
        let qg_amp_r = quad_curve(qg_r_t) * 0.014 * bw;
        let hg_scale = |t: f32| if t < 0.0 { 0.018 * bw } else { 0.030 * bw };
        let hg_amp_l = quad_curve(hg_l_t) * hg_scale(hg_l_t);
        let hg_amp_r = quad_curve(hg_r_t) * hg_scale(hg_r_t);
        let tp_amp_l = -(quad_curve(tp_l_t) * 0.042 + fhw_t * 0.030) * bw; // +temple/+forehead_width fills outward
        let tp_amp_r = -(quad_curve(tp_r_t) * 0.042 + fhw_t * 0.030) * bw;
        let cs_amp_l = cs_l_t * 0.032 * bw;
        let cs_amp_r = cs_r_t * 0.032 * bw;
        let sxb_amp = sxb_t * 0.032 * bw;
        let cl_amp = quad_curve(cl_t) * 0.034 * fh;
        let dxb_amp = dxb_t * 0.032 * fh;

        let mut inward_left = [0.0f32; CONTOUR_KNOTS];
        let mut inward_right = [0.0f32; CONTOUR_KNOTS];
        let dy_left = [0.0f32; CONTOUR_KNOTS];
        let dy_right = [0.0f32; CONTOUR_KNOTS];

        let mut any_nonzero = false;
        for k in 0..CONTOUR_KNOTS {
            let t = k as f32 / (CONTOUR_KNOTS - 1) as f32;
            // Smooth C² raised-cosine anatomical basis curves along normalized vertical jaw coordinate `t`:
            // t=0.00 temple, t=0.24 zygoma, t=0.48 masseter, t=0.64 jaw angle, t=0.80 mandible, t=1.00 chin.
            // Focus `b_cs` on the lower chin tip sides so `chin_sharp` stays distinct from `v_face`.
            let b_tp = raised_cosine(t, 0.06, 0.14);
            let b_qg = raised_cosine(t, 0.28, 0.27);
            let b_slim = raised_cosine(t, 0.64, 0.42) * smoothstep(0.10, 0.30, t) * smoothstep(1.0, 0.86, t);
            let b_hg = raised_cosine(t, 0.62, 0.29);
            let b_cs = raised_cosine(t, 0.87, 0.17) * smoothstep(1.0, 0.94, t);
            let b_sxb = raised_cosine(t, 0.76, 0.30) * smoothstep(1.0, 0.86, t);

            // V-face and symmetry live in UV and TPS. Keep the zero additions for signed-zero parity.
            let side_in_l = 0.0 + qg_amp_l * b_qg
                + hg_amp_l * b_hg
                + tp_amp_l * b_tp
                + cs_amp_l * b_cs
                + sxb_amp * b_sxb;
            let side_in_r = 0.0 + qg_amp_r * b_qg
                + hg_amp_r * b_hg
                + tp_amp_r * b_tp
                + cs_amp_r * b_cs
                + sxb_amp * b_sxb;

            let raw_in_l = (side_in_l + slim_amp * slim_l_t * b_slim) * yaw_l + 0.0;
            let raw_in_r = (side_in_r + slim_amp * slim_r_t * b_slim) * yaw_r + 0.0;
            // Per-knot geometric half-width safety cap: never narrow any cross-section of the chin
            // or jaw by more than 22% of its actual half-width, mathematically preventing pointy
            // pinched "beak" chins even when `chin_sharp + shouxiaba + v_face` are all at +100.
            let half_l = (-x_left[k]).max(0.06 * bw);
            let half_r = x_right[k].max(0.06 * bw);
            let max_in_l = (0.068 * bw).min(0.22 * half_l).max(1.0);
            let max_in_r = (0.068 * bw).min(0.22 * half_r).max(1.0);
            let in_l = max_in_l * (raw_in_l / max_in_l).tanh();
            let in_r = max_in_r * (raw_in_r / max_in_r).tanh();

            inward_left[k] = in_l;
            inward_right[k] = in_r;
            if in_l.abs() > 0.05 || in_r.abs() > 0.05 {
                any_nonzero = true;
            }
        }

        let mut any_nonzero = any_nonzero || fluency_left.active || fluency_right.active;
        // Unified saturated chin-tip vertical projection (`chin_len`, `dianxiaba`, `chin_sharp`).
        let raw_chin_dy = cl_amp + dxb_amp + cs_t * 0.014 * fh;
        let max_chin_dy = (0.044 * fh).max(1.0);
        let chin_dy = max_chin_dy * (raw_chin_dy / max_chin_dy).tanh();
        if chin_dy.abs() > 0.05 {
            any_nonzero = true;
        }
        if !any_nonzero {
            return None;
        }

        // Four-pass binomial smoothing across the 33 knots guarantees a C² silky contour profile.
        smooth_arr(&mut inward_left, 4);
        smooth_arr(&mut inward_right, 4);

        // Compute conservative source-pixel bounding box for fast spatial culling.
        let pad_x = 0.85 * bw;
        let pad_y = 0.55 * fh;
        let mut x0 = f32::INFINITY;
        let mut y0 = f32::INFINITY;
        let mut x1 = f32::NEG_INFINITY;
        let mut y1 = f32::NEG_INFINITY;
        for pt in [
            [origin[0] - ex[0] * pad_x + ey[0] * (ly_min - pad_y), origin[1] - ex[1] * pad_x + ey[1] * (ly_min - pad_y)],
            [origin[0] + ex[0] * pad_x + ey[0] * (ly_min - pad_y), origin[1] + ex[1] * pad_x + ey[1] * (ly_min - pad_y)],
            [origin[0] - ex[0] * pad_x + ey[0] * (ly_max + pad_y), origin[1] - ex[1] * pad_x + ey[1] * (ly_max + pad_y)],
            [origin[0] + ex[0] * pad_x + ey[0] * (ly_max + pad_y), origin[1] + ex[1] * pad_x + ey[1] * (ly_max + pad_y)],
        ] {
            x0 = x0.min(pt[0]);
            y0 = y0.min(pt[1]);
            x1 = x1.max(pt[0]);
            y1 = y1.max(pt[1]);
        }

        let fluency_grid = (fluency_left.active || fluency_right.active)
            .then(|| FluencyGrid::build(&fluency_left, &fluency_right, bw, fh, ly_min, ly_max));

        Some(Self {
            origin,
            ex,
            ey,
            bw,
            fh,
            ly_min,
            ly_max,
            bounds: [x0, y0, x1, y1],
            x_left,
            x_right,
            inward_left,
            inward_right,
            dy_left,
            dy_right,
            chin_pt: lm[0],
            chin_dy,
            fluency_grid,
            prot_ellipses: [frame.prot_eyes, frame.prot_nose, frame.prot_mouth],
        })
    }

    #[inline]
    fn fallback_eye_keep(&self, sx: f32, sy: f32) -> f32 {
        let [cx, cy, rx, ry] = self.prot_ellipses[0];
        if rx <= 1.0 || ry <= 1.0 {
            return 1.0;
        }
        let min_r = (0.06 * self.bw).max(8.0);
        let rx = rx.max(min_r);
        let ry = ry.max(min_r);
        let dx = sx - cx;
        let dy = sy - cy;
        let lx = dx * self.ex[0] + dy * self.ex[1];
        let ly = dx * self.ey[0] + dy * self.ey[1];
        let u = lx / rx;
        let v = ly / ry;
        let d2 = u * u + v * v;
        let t = ((d2 - 0.88) / (1.85 - 0.88)).clamp(0.0, 1.0);
        t * t * (3.0 - 2.0 * t)
    }

    #[inline]
    fn fallback_organ_keep(&self, sx: f32, sy: f32) -> f32 {
        let mut keep = 1.0f32;
        let min_r = (0.06 * self.bw).max(8.0);
        for &[cx, cy, rx, ry] in &self.prot_ellipses {
            if rx <= 1.0 || ry <= 1.0 {
                continue;
            }
            let rx = rx.max(min_r);
            let ry = ry.max(min_r);
            let dx = sx - cx;
            let dy = sy - cy;
            let lx = dx * self.ex[0] + dy * self.ex[1];
            let ly = dx * self.ey[0] + dy * self.ey[1];
            let u = lx / rx;
            let v = ly / ry;
            let d2 = u * u + v * v;
            let t = ((d2 - 0.8464) / (2.0164 - 0.8464)).clamp(0.0, 1.0);
            keep *= t * t * (3.0 - 2.0 * t);
        }
        keep
    }

    /// Evaluate smooth backward contour displacement `(dx, dy)` in source pixels.
    #[inline]
    pub(super) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    pub(super) fn eval(&self, sx: f32, sy: f32, guard: Option<&SemanticWarpGuard>, fx: f32, fy: f32, fscale_x: f32, fscale_y: f32) -> (f32, f32) {
        if sx < self.bounds[0] || sx > self.bounds[2] || sy < self.bounds[1] || sy > self.bounds[3] {
            return (0.0, 0.0);
        }
        let rx_o = sx - self.origin[0];
        let ry_o = sy - self.origin[1];
        let lx = rx_o * self.ex[0] + ry_o * self.ex[1];
        let ly = rx_o * self.ey[0] + ry_o * self.ey[1];

        let mut d_local_x = 0.0f32;
        let mut d_local_y = 0.0f32;

        // Vertical envelope across [ly_min - margin, ly_max + margin]
        let y_span = (self.ly_max - self.ly_min).max(1.0);
        let y_margin = 0.16 * self.fh;
        if ly >= self.ly_min - y_margin && ly <= self.ly_max + y_margin {
            let v_env = if ly < self.ly_min {
                smoothstep(self.ly_min - y_margin, self.ly_min, ly)
            } else if ly > self.ly_max {
                smoothstep(self.ly_max + y_margin, self.ly_max, ly)
            } else {
                1.0
            };
            let t = ((ly - self.ly_min) / y_span).clamp(0.0, 1.0);
            let kf = t * (CONTOUR_KNOTS - 1) as f32;
            let k0 = (kf.floor() as usize).min(CONTOUR_KNOTS - 2);
            let frac = kf - k0 as f32;
            let lerp = |a: &[f32; CONTOUR_KNOTS]| a[k0] + (a[k0 + 1] - a[k0]) * frac;

            let xl = lerp(&self.x_left);
            let xr = lerp(&self.x_right);
            let in_l = lerp(&self.inward_left);
            let in_r = lerp(&self.inward_right);
            let dy_l = lerp(&self.dy_left);
            let dy_r = lerp(&self.dy_right);
            // Per-side anatomical span so a turned-away far side on a 3/4 profile never
            // shrinks the falloff radius of the visible near cheek.
            let span_l = (-xl).max(0.28 * self.bw);
            let span_r = xr.max(0.28 * self.bw);

            // Asymmetric radial falloff around each contour edge:
            //   - inside cheek (`dist_in >= 0`): tighter decay (`0.34 -> 0.62`) near upper temples
            //     when filling outward so temple expansion never pulls the outer eye corners.
            //   - outside jaw (`dist_in < 0`): slightly wider decay when filling outward.
            let eval_side = |x_edge: f32, side_sign: f32, side_span: f32, inward: f32, dy_s: f32| -> (f32, f32) {
                if inward.abs() < 1e-4 && dy_s.abs() < 1e-4 {
                    return (0.0, 0.0);
                }
                let dist_in = side_sign * (lx - x_edge);
                let in_frac = if inward < 0.0 {
                    0.34 + 0.28 * smoothstep(0.06, 0.28, t)
                } else {
                    0.62
                };
                let out_frac = if inward < 0.0 { 0.56 } else { 0.54 };
                let w = if dist_in >= 0.0 {
                    let u = (dist_in / (in_frac * side_span)).clamp(0.0, 1.0);
                    let c = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
                    c * c
                } else {
                    let u = (-dist_in / (out_frac * side_span)).clamp(0.0, 1.0);
                    let c = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
                    c * c
                } * v_env;
                (-side_sign * inward * w, -dy_s * w)
            };

            let (dlx, dly) = eval_side(xl, 1.0, span_l, in_l, dy_l);
            let (drx, dry) = eval_side(xr, -1.0, span_r, in_r, dy_r);
            d_local_x += dlx + drx;
            d_local_y += dly + dry;
        }

        // Broad smooth chin-tip vertical arch (`chin_len`, `dianxiaba`, `chin_sharp`),
        // tapered cleanly below the lower lip so the mouth stays untouched and the chin projects
        // gracefully without forming a narrow triangular nub.
        if self.chin_dy.abs() > 0.05 {
            let cdx = sx - self.chin_pt[0];
            let cdy = sy - self.chin_pt[1];
            let clx = cdx * self.ex[0] + cdy * self.ex[1];
            let cly = cdx * self.ey[0] + cdy * self.ey[1];
            let u = clx / (0.52 * self.bw);
            let v = cly / (0.30 * self.fh);
            let r2 = u * u + v * v;
            if r2 < 1.0 {
                let lip_fade = smoothstep(-0.22 * self.fh, -0.04 * self.fh, cly);
                let e = 1.0 - r2;
                let w = e * e * lip_fade;
                d_local_y -= self.chin_dy * w;
            }
        }

        let mut f_local_x = 0.0f32;
        let mut f_local_y = 0.0f32;
        if let Some(fg) = &self.fluency_grid {
            let (fx_l, fy_l) = fg.sample(lx, ly);
            f_local_x = fx_l;
            f_local_y = fy_l;
        }
        if let Some(g) = guard {
            if f_local_x.abs() > 1e-4 || f_local_y.abs() > 1e-4 {
                let solid_keep = 1.0 - g.solid_occ_at(fx, fy);
                let pure_hair = g.hair_at(fx, fy) * (1.0 - (g.face_skin_at(fx, fy) * 1.8).clamp(0.0, 1.0));
                let hair_keep = 1.0 - 0.85 * smoothstep(0.28, 0.76, pure_hair);
                let fk = solid_keep * hair_keep;
                f_local_x *= fk;
                f_local_y *= fk;
            }
        }
        d_local_x += f_local_x;
        d_local_y += f_local_y;

        if d_local_x.abs() < 1e-4 && d_local_y.abs() < 1e-4 {
            return (0.0, 0.0);
        }

        let mut dx = self.ex[0] * d_local_x + self.ey[0] * d_local_y;
        let mut dy = self.ex[1] * d_local_x + self.ey[1] * d_local_y;

        // Pixel-accurate semantic protection (background/hair damping + two-sided organ & eye-socket lock)
        if let Some(g) = guard {
            let allow_bg = g.contour_at(fx, fy);
            let lock_dst = g.organ_lock_at(fx, fy);
            let eye_dst = self.fallback_eye_keep(sx, sy);
            let keep_dst = allow_bg * (1.0 - lock_dst) * eye_dst * (1.0 - g.solid_occ_at(fx, fy));
            let src_fx = fx + dx * keep_dst * fscale_x;
            let src_fy = fy + dy * keep_dst * fscale_y;
            let lock_src = g.organ_lock_at(src_fx, src_fy);
            let eye_src = self.fallback_eye_keep(sx + dx * keep_dst, sy + dy * keep_dst);
            let keep = keep_dst * (1.0 - lock_src) * eye_src * (1.0 - g.solid_occ_at(src_fx, src_fy));
            dx *= keep;
            dy *= keep;
        } else {
            let k_dst = self.fallback_organ_keep(sx, sy);
            let k_src = self.fallback_organ_keep(sx + dx * k_dst, sy + dy * k_dst);
            let k = k_dst * k_src;
            dx *= k;
            dy *= k;
        }
        (dx, dy)
    }
}
