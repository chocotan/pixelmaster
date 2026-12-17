use super::{smoothstep, SemanticWarpGuard};

const FLUENCY_STATIONS: usize = 49;

/// Curvature-regularized 1D cheek contour fluency curve parameterized in head-frame arc-length `s`.
/// Traces continuous visible unoccluded cheek segments, anchors smoothly to occlusion boundaries
/// (hands/fingers, hair, eyes, mouth), and propagates smoothly along local inward normals.
pub(super) struct CheekFluencySide {
    pts: [[f32; 2]; FLUENCY_STATIONS],
    n_out: [[f32; 2]; FLUENCY_STATIONS],
    disp: [f32; FLUENCY_STATIONS],
    span: f32,
    pub(super) active: bool,
}

impl CheekFluencySide {
    pub(super) fn build(
        raw_pts: &[[f32; 2]],
        origin: [f32; 2],
        ex: [f32; 2],
        ey: [f32; 2],
        bw: f32,
        side_sign: f32,
        fluency_t: f32,
        yaw_side: f32,
        guard: Option<&SemanticWarpGuard>,
        fscale_x: f32,
        fscale_y: f32,
    ) -> Self {
        let zero = Self {
            pts: [[0.0; 2]; FLUENCY_STATIONS],
            n_out: [[side_sign, 0.0]; FLUENCY_STATIONS],
            disp: [0.0; FLUENCY_STATIONS],
            span: 0.28 * bw,
            active: false,
        };
        if fluency_t < 1e-4 || yaw_side < 1e-4 || raw_pts.len() < 4 {
            return zero;
        }

        // 1. Lightly denoise raw landmark polyline while pinning temple & chin endpoints.
        let mut poly = raw_pts.to_vec();
        for _ in 0..3 {
            let prev = poly.clone();
            for i in 1..(poly.len() - 1) {
                poly[i][0] = 0.25 * prev[i - 1][0] + 0.50 * prev[i][0] + 0.25 * prev[i + 1][0];
                poly[i][1] = 0.25 * prev[i - 1][1] + 0.50 * prev[i][1] + 0.25 * prev[i + 1][1];
            }
        }

        // 2. Resample uniformly in Euclidean head-frame arc-length `s in [0, total_s]`.
        let mut cum_s = vec![0.0f32; poly.len()];
        for i in 1..poly.len() {
            let ds = (poly[i][0] - poly[i - 1][0]).hypot(poly[i][1] - poly[i - 1][1]);
            cum_s[i] = cum_s[i - 1] + ds;
        }
        let total_s = *cum_s.last().unwrap_or(&0.0);
        if total_s < 8.0 {
            return zero;
        }
        let mut pts = [[0.0f32; 2]; FLUENCY_STATIONS];
        let mut cursor = 0usize;
        for k in 0..FLUENCY_STATIONS {
            let target_s = total_s * (k as f32 / (FLUENCY_STATIONS - 1) as f32);
            while cursor + 1 < cum_s.len() - 1 && cum_s[cursor + 1] < target_s {
                cursor += 1;
            }
            let seg_len = (cum_s[cursor + 1] - cum_s[cursor]).max(1e-5);
            let frac = ((target_s - cum_s[cursor]) / seg_len).clamp(0.0, 1.0);
            pts[k] = [
                poly[cursor][0] + (poly[cursor + 1][0] - poly[cursor][0]) * frac,
                poly[cursor][1] + (poly[cursor + 1][1] - poly[cursor][1]) * frac,
            ];
        }

        // 3. Unit tangents and inward/outward normals along arc-length `s`.
        let mut n_in = [[0.0f32; 2]; FLUENCY_STATIONS];
        let mut n_out = [[0.0f32; 2]; FLUENCY_STATIONS];
        let mut max_span = 0.28 * bw;
        for k in 0..FLUENCY_STATIONS {
            max_span = max_span.max(pts[k][0] * side_sign);
            let i0 = k.saturating_sub(1);
            let i1 = (k + 1).min(FLUENCY_STATIONS - 1);
            let tx = pts[i1][0] - pts[i0][0];
            let ty = pts[i1][1] - pts[i0][1];
            let tlen = tx.hypot(ty).max(1e-5);
            let (ux, uy) = (tx / tlen, ty / tlen);
            // Left (side_sign = -1): n_in = [uy, -ux]; Right (side_sign = +1): n_in = [-uy, ux].
            let ix = -side_sign * uy;
            let iy = side_sign * ux;
            n_in[k] = [ix, iy];
            n_out[k] = [-ix, -iy];
        }

        // 4. Trace contour visibility against hands/fingers, hair, and inner organs.
        let mut vis = [1.0f32; FLUENCY_STATIONS];
        if let Some(g) = guard {
            let to_guard = |lx: f32, ly: f32| -> (f32, f32) {
                let sx = origin[0] + ex[0] * lx + ey[0] * ly;
                let sy = origin[1] + ex[1] * lx + ey[1] * ly;
                ((sx + 0.5) * fscale_x - 0.5, (sy + 0.5) * fscale_y - 0.5)
            };
            for k in 0..FLUENCY_STATIONS {
                let mut solid_occ_k = 0.0f32;
                let mut org_k = 0.0f32;
                for &d_in in &[0.0f32, 0.03 * bw, 0.065 * bw] {
                    let lx = pts[k][0] + n_in[k][0] * d_in;
                    let ly = pts[k][1] + n_in[k][1] * d_in;
                    let (fx, fy) = to_guard(lx, ly);
                    solid_occ_k = solid_occ_k.max(g.solid_occ_at(fx, fy));
                    if d_in > 0.01 * bw {
                        org_k = org_k.max(g.organ_lock_at(fx, fy));
                    }
                }
                let occ = solid_occ_k.max(org_k);
                let (fx_in, fy_in) = to_guard(
                    pts[k][0] + n_in[k][0] * (0.04 * bw),
                    pts[k][1] + n_in[k][1] * (0.04 * bw),
                );
                let skin_in = (g.face_skin_at(fx_in, fy_in) * 1.4)
                    .max(g.contour_at(fx_in, fy_in) * (1.0 - occ))
                    .clamp(0.0, 1.0);
                vis[k] = (1.0 - smoothstep(0.12, 0.48, occ)) * smoothstep(0.15, 0.45, skin_in);
            }
        }

        // 5. Partition into continuous visible cheek segments and solve regularized 1D d(s).
        let mut disp = [0.0f32; FLUENCY_STATIONS];
        let mut any_active = false;
        let ds = total_s / (FLUENCY_STATIONS - 1) as f32;
        let mut i = 0usize;
        while i < FLUENCY_STATIONS {
            if vis[i] < 0.40 {
                i += 1;
                continue;
            }
            let seg_a = i;
            while i < FLUENCY_STATIONS && vis[i] >= 0.40 {
                i += 1;
            }
            let seg_b = i - 1;
            let seg_len = seg_b - seg_a + 1;
            if seg_len < 4 {
                continue;
            }

            // Asymmetric outward-convex ideal curve pinned at visible segment endpoints `[seg_a, seg_b]`.
            let mut ideal = pts[seg_a..=seg_b].to_vec();
            for _ in 0..36 {
                let prev = ideal.clone();
                for j in 1..(seg_len - 1) {
                    let avg = [
                        0.25 * prev[j - 1][0] + 0.50 * prev[j][0] + 0.25 * prev[j + 1][0],
                        0.25 * prev[j - 1][1] + 0.50 * prev[j][1] + 0.25 * prev[j + 1][1],
                    ];
                    let no = n_out[seg_a + j];
                    let out_dot = (avg[0] - prev[j][0]) * no[0] + (avg[1] - prev[j][1]) * no[1];
                    let blend = if out_dot > 0.0 { 0.85 } else { 0.50 };
                    ideal[j][0] = prev[j][0] + (avg[0] - prev[j][0]) * blend;
                    ideal[j][1] = prev[j][1] + (avg[1] - prev[j][1]) * blend;
                }
            }

            let edge_fade = ((seg_len - 1) as f32 * 0.24).clamp(2.2, 5.5);
            let mut d_raw = vec![0.0f64; seg_len];
            let mut w_data = vec![0.0f64; seg_len];
            for j in 0..seg_len {
                let k = seg_a + j;
                if j == 0 || j + 1 == seg_len {
                    w_data[j] = 1e6;
                    d_raw[j] = 0.0;
                    continue;
                }
                let s_norm = k as f32 / (FLUENCY_STATIONS - 1) as f32;
                let end_fade = smoothstep(0.0, 0.12, s_norm) * smoothstep(1.0, 0.86, s_norm);
                let dist_edge = j.min(seg_len - 1 - j) as f32;
                let occ_fade = smoothstep(0.0, edge_fade, dist_edge);
                let anchor_w = (end_fade * occ_fade * vis[k]).clamp(0.0, 1.0);
                let diff = (pts[k][0] - ideal[j][0]) * n_out[k][0]
                    + (pts[k][1] - ideal[j][1]) * n_out[k][1];
                let clamped = (diff * fluency_t * 1.15 * anchor_w * yaw_side)
                    .clamp(-0.036 * bw, 0.048 * bw);
                d_raw[j] = f64::from(clamped);
                w_data[j] = 0.25 + 0.75 * f64::from(anchor_w);
            }

            if let Some(solved) = solve_regularized_1d_curve(&d_raw, &w_data, 1.5, 10.0) {
                let mut seg_d = vec![0.0f32; seg_len];
                let max_mag = (0.048 * bw).min(0.28 * max_span);
                for j in 1..(seg_len - 1) {
                    let s_norm = (seg_a + j) as f32 / (FLUENCY_STATIONS - 1) as f32;
                    let end_fade = smoothstep(0.0, 0.10, s_norm) * smoothstep(1.0, 0.88, s_norm);
                    let dist_edge = j.min(seg_len - 1 - j) as f32;
                    let occ_fade = smoothstep(0.0, edge_fade, dist_edge);
                    seg_d[j] = (solved[j] as f32 * end_fade * occ_fade).clamp(-0.036 * bw, max_mag);
                }
                // Enforce slope bound |dd/ds| <= 0.30 and apply light interior binomial pass
                // so normal propagation remains C² silky smooth with Jacobian > 0 everywhere.
                let max_step = 0.30 * ds;
                for j in 1..seg_len {
                    seg_d[j] = seg_d[j].clamp(seg_d[j - 1] - max_step, seg_d[j - 1] + max_step);
                }
                for j in (0..(seg_len - 1)).rev() {
                    seg_d[j] = seg_d[j].clamp(seg_d[j + 1] - max_step, seg_d[j + 1] + max_step);
                }
                seg_d[0] = 0.0;
                seg_d[seg_len - 1] = 0.0;
                if seg_len >= 5 {
                    for _ in 0..2 {
                        let prev = seg_d.clone();
                        for j in 1..(seg_len - 1) {
                            seg_d[j] = 0.25 * prev[j - 1] + 0.50 * prev[j] + 0.25 * prev[j + 1];
                        }
                    }
                }
                for j in 0..seg_len {
                    disp[seg_a + j] = seg_d[j];
                    if seg_d[j].abs() > 0.03 {
                        any_active = true;
                    }
                }
            }
        }

        Self {
            pts,
            n_out,
            disp,
            span: max_span,
            active: any_active,
        }
    }

    #[inline]
    fn eval_local(&self, lx: f32, ly: f32) -> (f32, f32) {
        if !self.active {
            return (0.0, 0.0);
        }
        let mut best_d2 = f32::INFINITY;
        let mut best_seg = 0usize;
        let mut best_t = 0.0f32;
        let mut best_proj = [0.0f32; 2];
        for i in 0..(FLUENCY_STATIONS - 1) {
            let a = self.pts[i];
            let b = self.pts[i + 1];
            let vx = b[0] - a[0];
            let vy = b[1] - a[1];
            let len2 = vx * vx + vy * vy;
            let t = if len2 > 1e-5 {
                (((lx - a[0]) * vx + (ly - a[1]) * vy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let px = a[0] + vx * t;
            let py = a[1] + vy * t;
            let d2 = (lx - px) * (lx - px) + (ly - py) * (ly - py);
            if d2 < best_d2 {
                best_d2 = d2;
                best_seg = i;
                best_t = t;
                best_proj = [px, py];
            }
        }
        let d_s = self.disp[best_seg] + (self.disp[best_seg + 1] - self.disp[best_seg]) * best_t;
        if d_s.abs() < 1e-4 {
            return (0.0, 0.0);
        }
        let nx = self.n_out[best_seg][0]
            + (self.n_out[best_seg + 1][0] - self.n_out[best_seg][0]) * best_t;
        let ny = self.n_out[best_seg][1]
            + (self.n_out[best_seg + 1][1] - self.n_out[best_seg][1]) * best_t;
        let nlen = nx.hypot(ny).max(1e-5);
        let (nox, noy) = (nx / nlen, ny / nlen);
        // Signed inward distance along n_in = -n_out.
        let dist_in = -((lx - best_proj[0]) * nox + (ly - best_proj[1]) * noy);
        let r_in = 0.56 * self.span;
        let r_out = if d_s < 0.0 {
            0.48 * self.span
        } else {
            0.34 * self.span
        };
        let w_r = if dist_in >= 0.0 {
            let u = (dist_in / r_in).clamp(0.0, 1.0);
            let c = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
            c * c
        } else {
            let u = (-dist_in / r_out).clamp(0.0, 1.0);
            let c = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
            c * c
        };
        if w_r < 1e-4 {
            return (0.0, 0.0);
        }
        (d_s * w_r * nox, d_s * w_r * noy)
    }
}

/// Solve SPD banded curvature-regularized 1D system:
/// `(diag(w_data) + lambda_1 * D1^T D1 + lambda_2 * D2^T D2) d = w_data * d_raw`.
fn solve_regularized_1d_curve(
    d_raw: &[f64],
    w_data: &[f64],
    lambda_1: f64,
    lambda_2: f64,
) -> Option<Vec<f64>> {
    let m = d_raw.len();
    if m < 3 || w_data.len() != m {
        return None;
    }
    let mut a = vec![0.0f64; m * m];
    let mut b = vec![0.0f64; m];
    for i in 0..m {
        a[i * m + i] += w_data[i];
        b[i] += w_data[i] * d_raw[i];
    }
    for i in 0..(m - 1) {
        a[i * m + i] += lambda_1;
        a[(i + 1) * m + (i + 1)] += lambda_1;
        a[i * m + (i + 1)] -= lambda_1;
        a[(i + 1) * m + i] -= lambda_1;
    }
    for i in 1..(m - 1) {
        let idx = [i - 1, i, i + 1];
        let coeff = [1.0f64, -2.0, 1.0];
        for r in 0..3 {
            for c in 0..3 {
                a[idx[r] * m + idx[c]] += lambda_2 * coeff[r] * coeff[c];
            }
        }
    }
    // Cholesky factorization L L^T = A (guaranteed SPD).
    let mut l = vec![0.0f64; m * m];
    for i in 0..m {
        for j in 0..=i {
            let mut sum = a[i * m + j];
            for k in 0..j {
                sum -= l[i * m + k] * l[j * m + k];
            }
            if i == j {
                if sum <= 1e-12 || !sum.is_finite() {
                    return None;
                }
                l[i * m + j] = sum.sqrt();
            } else {
                l[i * m + j] = sum / l[j * m + j];
            }
        }
    }
    let mut y = vec![0.0f64; m];
    for i in 0..m {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * m + k] * y[k];
        }
        y[i] = sum / l[i * m + i];
    }
    let mut x = vec![0.0f64; m];
    for i in (0..m).rev() {
        let mut sum = y[i];
        for k in (i + 1)..m {
            sum -= l[k * m + i] * x[k];
        }
        x[i] = sum / l[i * m + i];
    }
    Some(x)
}

pub(super) struct FluencyGrid {
    lx0: f32,
    ly0: f32,
    inv_dx: f32,
    inv_dy: f32,
    gw: usize,
    gh: usize,
    xy: Vec<f32>,
}

impl FluencyGrid {
    pub(super) fn build(
        left: &CheekFluencySide,
        right: &CheekFluencySide,
        bw: f32,
        fh: f32,
        ly_min: f32,
        ly_max: f32,
    ) -> Self {
        let lx0 = -0.92 * bw;
        let lx1 = 0.92 * bw;
        let ly0 = ly_min - 0.30 * fh;
        let ly1 = ly_max + 0.30 * fh;
        let span_x = (lx1 - lx0).max(2.0);
        let span_y = (ly1 - ly0).max(2.0);
        let gw = ((span_x * 0.5).ceil() as usize + 1).clamp(32, 256);
        let gh = ((span_y * 0.5).ceil() as usize + 1).clamp(32, 256);
        let step_x = span_x / (gw - 1) as f32;
        let step_y = span_y / (gh - 1) as f32;
        let mut xy = vec![0.0f32; gw * gh * 2];
        let n_threads = std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 8));
        let rows_per = gh.div_ceil(n_threads).max(1);
        std::thread::scope(|scope| {
            for (chunk_idx, chunk) in xy.chunks_mut(rows_per * gw * 2).enumerate() {
                let y_start = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = chunk.len() / (gw * 2);
                    for local_y in 0..chunk_rows {
                        let gy = y_start + local_y;
                        let ly = ly0 + gy as f32 * step_y;
                        let row_off = local_y * gw * 2;
                        for gx in 0..gw {
                            let lx = lx0 + gx as f32 * step_x;
                            let mut fx = 0.0f32;
                            let mut fy = 0.0f32;
                            if left.active && lx < 0.18 * bw {
                                let (dx, dy) = left.eval_local(lx, ly);
                                fx += dx;
                                fy += dy;
                            }
                            if right.active && lx > -0.18 * bw {
                                let (dx, dy) = right.eval_local(lx, ly);
                                fx += dx;
                                fy += dy;
                            }
                            let idx = row_off + gx * 2;
                            chunk[idx] = fx;
                            chunk[idx + 1] = fy;
                        }
                    }
                });
            }
        });
        Self {
            lx0,
            ly0,
            inv_dx: (gw - 1) as f32 / span_x,
            inv_dy: (gh - 1) as f32 / span_y,
            gw,
            gh,
            xy,
        }
    }

    #[inline]
    pub(super) fn sample(&self, lx: f32, ly: f32) -> (f32, f32) {
        let fx = (lx - self.lx0) * self.inv_dx;
        let fy = (ly - self.ly0) * self.inv_dy;
        if fx < 0.0 || fx > (self.gw - 1) as f32 || fy < 0.0 || fy > (self.gh - 1) as f32 {
            return (0.0, 0.0);
        }
        let x0 = (fx.floor() as usize).min(self.gw - 2);
        let y0 = (fy.floor() as usize).min(self.gh - 2);
        let x1 = x0 + 1;
        let y1 = y0 + 1;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let i00 = (y0 * self.gw + x0) * 2;
        let i10 = (y0 * self.gw + x1) * 2;
        let i01 = (y1 * self.gw + x0) * 2;
        let i11 = (y1 * self.gw + x1) * 2;
        let dx_t = self.xy[i00] + (self.xy[i10] - self.xy[i00]) * tx;
        let dx_b = self.xy[i01] + (self.xy[i11] - self.xy[i01]) * tx;
        let dy_t = self.xy[i00 + 1] + (self.xy[i10 + 1] - self.xy[i00 + 1]) * tx;
        let dy_b = self.xy[i01 + 1] + (self.xy[i11 + 1] - self.xy[i01 + 1]) * tx;
        (dx_t + (dx_b - dx_t) * ty, dy_t + (dy_b - dy_t) * ty)
    }
}
