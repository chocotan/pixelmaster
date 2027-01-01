use super::{smoothstep, SemanticWarpGuard};
use crate::anatomy::lm194;
use crate::warp::{add2, dot, mul, sub, FaceFrame, LiquifyParams};
use crate::Face;

/// Template mask coordinates relative to the center of another person's
/// face. The eye/cheek frame here belongs to the face being edited.
struct NeighborMask {
    origin: [f32; 2],
    u: [f32; 2],
    v: [f32; 2],
}

impl NeighborMask {
    fn from_jaw(left: [f32; 2], right: [f32; 2], chin: [f32; 2]) -> Option<Self> {
        // (16,32), (48,32), (32,48) map to the widened temples and chin.
        let origin = mul(add2(left, right), 0.5);
        let a = mul(sub(right, left), 0.6);
        let b = sub(chin, origin);
        let det = a[0] * b[1] - a[1] * b[0];
        if !det.is_finite() || det.abs() < 1e-8 {
            return None;
        }
        Some(Self {
            origin,
            u: mul([b[1], -b[0]], 16.0 / det),
            v: mul([-a[1], a[0]], 16.0 / det),
        })
    }

    fn keep(&self, p: [f32; 2]) -> f32 {
        let d = sub(p, self.origin);
        let x = dot(d, self.u);
        let y = dot(d, self.v) + 6.0;
        // The 64² face disk (r=21, centre=(32,26)) leaves the chin at r=22.
        // Extend the solid exclusion through the chin plus one sigma (2 px)
        // and fade to the three-sigma edge of the original disk.
        let disk = smoothstep(24.0 * 24.0, 27.0 * 27.0, x * x + y * y);
        // Also cover the lower corners of the temple/chin box. The disk
        // alone misses the bilinear footprint beside an adjacent small jaw.
        let jaw = smoothstep(18.0, 21.0, x.abs().max((y - 6.0).abs()));
        disk.min(jaw)
    }
}

/// Regularized 2D Thin-Plate Spline (TPS) facial symmetry warp (`sym_liquify`).
///
/// Harmonizes bilateral eyes, eyebrows, nose wings/tip, mouth corners, and outer jawline across
/// the face symmetry axis while anchoring an outer boundary ring at zero displacement and gating
/// with `SemanticWarpGuard` so background and clothing remain strictly fixed.
pub(super) struct TpsSymmetryField {
    origin: [f32; 2],
    chin: [f32; 2],
    eye_to_cheek: [[f32; 2]; 2],
    ear_height: [f32; 4],
    neighbors: Vec<NeighborMask>,
    ex: [f32; 2],
    ey: [f32; 2],
    bw: f32,
    strength: f32,
    bounds: [f32; 4],
    /// Pre-sampled raw `(dlx, dly)` normalized TPS displacement grid over `nx in [-1.32, 1.32]`,
    /// `ny in [-1.56, 1.56]`, replacing 50 `ln()` calls per pixel with bilinear lookup while keeping
    /// semantic `small_face_at` / `teeth_lock_at` pixel-exact.
    nx_min: f32,
    ny_min: f32,
    inv_dx: f32,
    inv_dy: f32,
    gw: usize,
    gh: usize,
    raw_xy: Vec<f32>,
}

impl TpsSymmetryField {
    #[inline]
    fn tps_kernel(r2: f32) -> f32 {
        if r2 <= 1e-10 {
            0.0
        } else {
            r2 * (r2 + 1e-10).ln()
        }
    }

    fn solve_linear(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
        for col in 0..n {
            let mut piv = col;
            let mut best = a[col * n + col].abs();
            for row in (col + 1)..n {
                let v = a[row * n + col].abs();
                if v > best {
                    best = v;
                    piv = row;
                }
            }
            if best < 1e-11 {
                return None;
            }
            if piv != col {
                for j in col..n {
                    a.swap(col * n + j, piv * n + j);
                }
                b.swap(col, piv);
            }
            let diag = a[col * n + col];
            for row in (col + 1)..n {
                let f = a[row * n + col] / diag;
                if f.abs() < 1e-15 {
                    continue;
                }
                for j in col..n {
                    a[row * n + j] -= f * a[col * n + j];
                }
                b[row] -= f * b[col];
            }
        }
        let mut x = vec![0.0f64; n];
        for row in (0..n).rev() {
            let mut sum = b[row];
            for j in (row + 1)..n {
                sum -= a[row * n + j] * x[j];
            }
            x[row] = sum / a[row * n + row];
            if !x[row].is_finite() {
                return None;
            }
        }
        Some(x)
    }

    // PM142 pairs are ordered alike on both sides for brows, eyes and nose wings.
    // The four lip arcs and jaw each run from left to right. Midline points pair
    // with themselves, so a skew nose or chin still contributes to the error.
    fn mirror(i: usize) -> usize {
        match i {
            0..=8 => i + 9,
            9..=17 => i - 9,
            18..=35 => i + 18,
            36..=53 => i - 18,
            59..=65 => i + 7,
            66..=72 => i - 7,
            73..=83 => 156 - i,
            84..=94 => 178 - i,
            95..=101 => 196 - i,
            102..=106 => 208 - i,
            109..=141 => 250 - i,
            _ => i,
        }
    }

    /// Fit x = a*y + b to inner-feature midpoints in the roll-corrected eye frame.
    /// Reject the entire face when even one reflected point misses by >= 15% of
    /// the larger face span. A yaw estimate alone misses tilted and occluded faces.
    fn native_axis(points: &[[f32; 2]], frame: &FaceFrame) -> Option<([f32; 2], [f32; 2])> {
        let points = points.get(..lm194::BASE_142)?;
        if !points.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let mut local = [[0.0; 2]; lm194::BASE_142];
        let mut lo = [f32::INFINITY; 2];
        let mut hi = [f32::NEG_INFINITY; 2];
        for (slot, &p) in local.iter_mut().zip(points) {
            let d = sub(p, frame.le);
            *slot = [dot(d, frame.ex), dot(d, frame.ey)];
            for c in 0..2 {
                lo[c] = lo[c].min(slot[c]);
                hi[c] = hi[c].max(slot[c]);
            }
        }
        let inner = lm194::MOUTH.end;
        // The inner subset is closed under reflection, so the two means agree.
        let centre = mul(local[..inner].iter().copied().fold([0.0; 2], add2), 1.0 / inner as f32);
        let (mut xy, mut yy) = (0.0, 0.0);
        for i in 0..inner {
            let [x, y] = sub(mul(add2(local[i], local[Self::mirror(i)]), 0.5), centre);
            xy += x * y;
            yy += y * y;
        }
        if yy <= 1e-8 {
            return None;
        }
        let a = xy / yy;
        let norm = a.hypot(1.0);
        let normal = [1.0 / norm, -a / norm];
        let limit = 0.15 * (hi[0] - lo[0]).max(hi[1] - lo[1]);
        for (i, &p) in local.iter().enumerate() {
            let j = Self::mirror(i);
            if j < i {
                continue;
            }
            let reflected = sub(p, mul(normal, 2.0 * dot(sub(p, centre), normal)));
            let error = sub(reflected, local[j]);
            let squared = dot(error, error);
            if !squared.is_finite() || squared >= limit * limit {
                return None;
            }
        }
        let origin = add2(frame.le, add2(mul(frame.ex, centre[0]), mul(frame.ey, centre[1])));
        let ey = mul(add2(mul(frame.ex, a), frame.ey), 1.0 / norm);
        Some((origin, ey))
    }

    // Older analyses may only have the compatibility landmarks.
    fn legacy_axis(lm: &[[f32; 2]], frame: &FaceFrame) -> ([f32; 2], [f32; 2]) {
        let eye_mid = [
            0.5 * (frame.le[0] + frame.re[0]),
            0.5 * (frame.le[1] + frame.re[1]),
        ];
        // Fit robust weighted facial midline axis via 2D PCA through midline anatomy so vertically
        // uneven eyes level cleanly without tilting the nose, mouth, or chin.
        let mid_pts = [
            (eye_mid, 1.2f32),
            (lm[72], 1.3),
            (lm[73], 1.5),
            (lm[74], 1.5),
            (lm[86], 1.4),
            (frame.mouth_center, 1.3),
            (lm[0], 1.1),
        ];
        let mut wsum = 0.0f32;
        let mut mx = 0.0f32;
        let mut my = 0.0f32;
        for &(pt, w) in &mid_pts {
            mx += pt[0] * w;
            my += pt[1] * w;
            wsum += w;
        }
        let origin = [mx / wsum, my / wsum];
        let mut sxx = 0.0f32;
        let mut sxy = 0.0f32;
        let mut syy = 0.0f32;
        for &(pt, w) in &mid_pts {
            let dx = pt[0] - origin[0];
            let dy = pt[1] - origin[1];
            sxx += w * dx * dx;
            sxy += w * dx * dy;
            syy += w * dy * dy;
        }
        let mut ey = frame.ey;
        let trace = sxx + syy;
        let diff = sxx - syy;
        let disc = (diff * diff + 4.0 * sxy * sxy).sqrt();
        let lambda = 0.5 * (trace + disc);
        let vx = sxy;
        let vy = lambda - sxx;
        let vlen = vx.hypot(vy);
        if vlen > 1e-4 {
            let mut cand = [vx / vlen, vy / vlen];
            if cand[0] * frame.ey[0] + cand[1] * frame.ey[1] < 0.0 {
                cand = [-cand[0], -cand[1]];
            }
            // Only adopt PCA axis if reasonably aligned with head vertical (< 25 deg deviation)
            if cand[0] * frame.ey[0] + cand[1] * frame.ey[1] > 0.90 {
                ey = cand;
            }
        }
        (origin, ey)
    }

    pub(super) fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        neighbors: &[[[f32; 2]; lm194::TOTAL]],
    ) -> Option<Self> {
        let sym_raw = (p.sym_liquify / 100.0).clamp(0.0, 1.0);
        if !sym_raw.is_finite() || sym_raw <= 1e-4 {
            return None;
        }
        let lm = &face.landmarks;
        if lm.len() != 106 {
            return None;
        }
        let bw = frame.bw.max(8.0);
        let fh = frame.fh.max(8.0);
        let (origin, ey) = match face.landmarks_194.as_deref() {
            Some(points) => Self::native_axis(points, frame)?,
            None => Self::legacy_axis(lm, frame),
        };
        let ex = [ey[1], -ey[0]];
        let to_norm = |pt: [f32; 2]| -> [f32; 2] {
            let dx = pt[0] - origin[0];
            let dy = pt[1] - origin[1];
            [(dx * ex[0] + dy * ex[1]) / bw, (dx * ey[0] + dy * ey[1]) / bw]
        };

        // Smooth frontal-to-profile yaw fade (1.0 up to 0.22, smoothly tapering to 0.0 at 0.38)
        // so slight head turns never hard-cut symmetry while 3/4 profiles stay protected.
        let l_span = -to_norm(lm[13])[0];
        let r_span = to_norm(lm[29])[0];
        let yaw_asym = ((l_span - r_span) / (l_span + r_span).max(0.1)).abs();
        let yaw_keep = 1.0 - smoothstep(0.22, 0.38, yaw_asym);
        // Solve the full displacement once. Intensity scales the resulting backward
        // map, so partial strengths do not move the interpolation anchors.
        let alpha = 0.72 * yaw_keep;
        if sym_raw * alpha <= 1e-4 {
            return None;
        }

        let mut ctrl: Vec<[f32; 2]> = Vec::with_capacity(44);
        let mut disp: Vec<[f32; 2]> = Vec::with_capacity(44);
        let cap = 0.085f32; // Max shift 8.5% of face width per anchor

        let add_pair = |ctrl: &mut Vec<[f32; 2]>, disp: &mut Vec<[f32; 2]>, pl: [f32; 2], pr: [f32; 2], weight: f32| {
            let nl = to_norm(pl);
            let nr = to_norm(pr);
            let avg_x = 0.5 * ((-nl[0]) + nr[0]);
            let avg_y = 0.5 * (nl[1] + nr[1]);
            let s = alpha * weight;
            let dlx = ((-avg_x) - nl[0]) * s;
            let dly = (avg_y - nl[1]) * s;
            let drx = (avg_x - nr[0]) * s;
            let dry = (avg_y - nr[1]) * s;
            // Forward destination `q = p + d`; backward map at `q` samples `p = q - d`.
            let dl = [dlx.clamp(-cap, cap), dly.clamp(-cap, cap)];
            let dr = [drx.clamp(-cap, cap), dry.clamp(-cap, cap)];
            ctrl.push([nl[0] + dl[0], nl[1] + dl[1]]);
            disp.push([-dl[0], -dl[1]]);
            ctrl.push([nr[0] + dr[0], nr[1] + dr[1]]);
            disp.push([-dr[0], -dr[1]]);
        };
        let add_axis = |ctrl: &mut Vec<[f32; 2]>, disp: &mut Vec<[f32; 2]>, pt: [f32; 2], weight: f32| {
            let n = to_norm(pt);
            let dx = (-n[0] * alpha * weight).clamp(-cap, cap);
            ctrl.push([n[0] + dx, n[1]]);
            disp.push([-dx, 0.0]);
        };

        // Bilateral inner organs (eyes + irises, brows, nose wings, mouth corners)
        add_pair(&mut ctrl, &mut disp, lm[35], lm[93], 0.90); // outer eye corners
        add_pair(&mut ctrl, &mut disp, lm[39], lm[89], 0.85); // inner eye corners
        add_pair(&mut ctrl, &mut disp, lm[40], lm[94], 0.85); // upper eyelids
        add_pair(&mut ctrl, &mut disp, lm[33], lm[87], 0.85); // lower eyelids
        add_pair(&mut ctrl, &mut disp, lm[38], lm[88], 0.85); // iris/pupil centers
        add_pair(&mut ctrl, &mut disp, lm[43], lm[101], 0.85); // brow outer tails
        add_pair(
            &mut ctrl,
            &mut disp,
            [0.5 * (lm[45][0] + lm[49][0]), 0.5 * (lm[45][1] + lm[49][1])],
            [0.5 * (lm[99][0] + lm[104][0]), 0.5 * (lm[99][1] + lm[104][1])],
            0.85,
        ); // brow peaks
        add_pair(&mut ctrl, &mut disp, lm[46], lm[97], 0.80); // brow inner heads
        add_pair(&mut ctrl, &mut disp, lm[77], lm[83], 0.90); // nose wings
        add_pair(&mut ctrl, &mut disp, lm[52], lm[61], 0.95); // mouth corners
        // Midline anchors (nose tip, upper lip Cupid's bow center, lower lip center, chin tip)
        add_axis(&mut ctrl, &mut disp, lm[86], 0.85);
        add_axis(&mut ctrl, &mut disp, lm[71], 0.80);
        add_axis(&mut ctrl, &mut disp, lm[53], 0.85);
        add_axis(&mut ctrl, &mut disp, lm[0], 0.90);
        // Bilateral outer contour (temples, cheeks, jaw angles, lower chin)
        for &(il, ir) in &[(1usize, 17usize), (11, 27), (14, 30), (2, 18), (5, 21), (7, 23)] {
            add_pair(&mut ctrl, &mut disp, lm[il], lm[ir], 1.0);
        }

        // Skip TPS solve if face is already virtually symmetric.
        if disp.iter().all(|d| d[0].abs() < 1e-4 && d[1].abs() < 1e-4) {
            return None;
        }

        // 12 outer zero-displacement boundary ring anchors so deformation vanishes cleanly outside face.
        let ring_rx = 1.28f32;
        let ring_ry = (1.32 * fh / bw).max(1.28);
        for i in 0..12 {
            let ang = (i as f32 / 12.0) * std::f32::consts::TAU;
            ctrl.push([ring_rx * ang.cos(), ring_ry * ang.sin()]);
            disp.push([0.0, 0.0]);
        }

        let m = ctrl.len();
        let n = m + 3;
        let reg = 0.0045f64;
        let mut mat = vec![0.0f64; n * n];
        let mut bx = vec![0.0f64; n];
        let mut by = vec![0.0f64; n];
        for i in 0..m {
            mat[i * n + i] = reg;
            for j in (i + 1)..m {
                let dx = ctrl[i][0] - ctrl[j][0];
                let dy = ctrl[i][1] - ctrl[j][1];
                let k = Self::tps_kernel(dx * dx + dy * dy) as f64;
                mat[i * n + j] = k;
                mat[j * n + i] = k;
            }
            mat[i * n + m] = 1.0;
            mat[i * n + m + 1] = ctrl[i][0] as f64;
            mat[i * n + m + 2] = ctrl[i][1] as f64;
            mat[m * n + i] = 1.0;
            mat[(m + 1) * n + i] = ctrl[i][0] as f64;
            mat[(m + 2) * n + i] = ctrl[i][1] as f64;
            bx[i] = disp[i][0] as f64;
            by[i] = disp[i][1] as f64;
        }
        let sol_x = Self::solve_linear(mat.clone(), bx, n)?;
        let sol_y = Self::solve_linear(mat, by, n)?;

        let wx: Vec<f32> = sol_x.into_iter().map(|v| v as f32).collect();
        let wy: Vec<f32> = sol_y.into_iter().map(|v| v as f32).collect();
        let nx_min = -1.32f32;
        let nx_max = 1.32f32;
        let ny_min = -1.56f32;
        let ny_max = 1.56f32;
        let gw = (((nx_max - nx_min) * bw * 0.5).ceil() as usize + 1).clamp(32, 224);
        let gh = (((ny_max - ny_min) * bw * 0.5).ceil() as usize + 1).clamp(32, 256);
        let step_nx = (nx_max - nx_min) / (gw - 1) as f32;
        let step_ny = (ny_max - ny_min) / (gh - 1) as f32;
        let mut raw_xy = vec![0.0f32; gw * gh * 2];
        let n_threads = std::thread::available_parallelism().map_or(1, |n| n.get().clamp(1, 8));
        let rows_per = gh.div_ceil(n_threads).max(1);
        std::thread::scope(|scope| {
            let ctrl_ref = &ctrl;
            let wx_ref = &wx;
            let wy_ref = &wy;
            for (chunk_idx, chunk) in raw_xy.chunks_mut(rows_per * gw * 2).enumerate() {
                let y_start = chunk_idx * rows_per;
                scope.spawn(move || {
                    let chunk_rows = chunk.len() / (gw * 2);
                    for local_y in 0..chunk_rows {
                        let ny = ny_min + (y_start + local_y) as f32 * step_ny;
                        let row_off = local_y * gw * 2;
                        for gx in 0..gw {
                            let nx = nx_min + gx as f32 * step_nx;
                            let r_env = nx.hypot(ny * 0.85);
                            let idx = row_off + gx * 2;
                            if r_env >= 1.32 {
                                chunk[idx] = 0.0;
                                chunk[idx + 1] = 0.0;
                                continue;
                            }
                            let mut dlx = wx_ref[m] + wx_ref[m + 1] * nx + wx_ref[m + 2] * ny;
                            let mut dly = wy_ref[m] + wy_ref[m + 1] * nx + wy_ref[m + 2] * ny;
                            for i in 0..m {
                                let dx = nx - ctrl_ref[i][0];
                                let dy = ny - ctrl_ref[i][1];
                                let k = Self::tps_kernel(dx * dx + dy * dy);
                                dlx += wx_ref[i] * k;
                                dly += wy_ref[i] * k;
                            }
                            let fade = smoothstep(1.32, 0.92, r_env);
                            chunk[idx] = dlx * bw * fade;
                            chunk[idx + 1] = dly * bw * fade;
                        }
                    }
                });
            }
        });

        let r_bound = bw.max(fh) * 1.45;
        Some(Self {
            origin,
            neighbors: neighbors
                .iter()
                .filter_map(|pts| {
                    NeighborMask::from_jaw(
                        to_norm(pts[lm194::LEFT_TEMPLE]),
                        to_norm(pts[lm194::RIGHT_TEMPLE]),
                        to_norm(pts[lm194::CHIN_TIP]),
                    )
                })
                .collect(),
            chin: to_norm(lm[0]),
            eye_to_cheek: [
                [to_norm(lm[35])[0], to_norm(lm[14])[0]],
                [to_norm(lm[93])[0], to_norm(lm[30])[0]],
            ],
            ear_height: [
                to_norm(lm[73])[1],
                to_norm(lm[74])[1],
                to_norm(lm[80])[1],
                to_norm(frame.mouth_center)[1],
            ],
            ex,
            ey,
            bw,
            strength: sym_raw,
            bounds: [
                origin[0] - r_bound,
                origin[1] - r_bound,
                origin[0] + r_bound,
                origin[1] + r_bound,
            ],
            nx_min,
            ny_min,
            inv_dx: (gw - 1) as f32 / (nx_max - nx_min),
            inv_dy: (gh - 1) as f32 / (ny_max - ny_min),
            gw,
            gh,
            raw_xy,
        })
    }

    #[inline]
    pub(super) fn bounds(&self) -> [f32; 4] {
        self.bounds
    }

    #[inline]
    pub(super) fn eval(&self, sx: f32, sy: f32, guard: Option<&SemanticWarpGuard>, fx: f32, fy: f32) -> (f32, f32) {
        if sx < self.bounds[0] || sx > self.bounds[2] || sy < self.bounds[1] || sy > self.bounds[3] {
            return (0.0, 0.0);
        }
        let rx = sx - self.origin[0];
        let ry = sy - self.origin[1];
        let nx = (rx * self.ex[0] + ry * self.ex[1]) / self.bw;
        let ny = (rx * self.ey[0] + ry * self.ey[1]) / self.bw;
        let r_env = nx.hypot(ny * 0.85);
        if r_env >= 1.32 {
            return (0.0, 0.0);
        }
        let gx = ((nx - self.nx_min) * self.inv_dx).clamp(0.0, (self.gw - 1) as f32);
        let gy = ((ny - self.ny_min) * self.inv_dy).clamp(0.0, (self.gh - 1) as f32);
        let x0 = (gx.floor() as usize).min(self.gw - 2);
        let y0 = (gy.floor() as usize).min(self.gh - 2);
        let x1 = x0 + 1;
        let y1 = y0 + 1;
        let tx = gx - x0 as f32;
        let ty = gy - y0 as f32;
        let i00 = (y0 * self.gw + x0) * 2;
        let i10 = (y0 * self.gw + x1) * 2;
        let i01 = (y1 * self.gw + x0) * 2;
        let i11 = (y1 * self.gw + x1) * 2;
        let dlx_t = self.raw_xy[i00] + (self.raw_xy[i10] - self.raw_xy[i00]) * tx;
        let dlx_b = self.raw_xy[i01] + (self.raw_xy[i11] - self.raw_xy[i01]) * tx;
        let dly_t = self.raw_xy[i00 + 1] + (self.raw_xy[i10 + 1] - self.raw_xy[i00 + 1]) * tx;
        let dly_b = self.raw_xy[i01 + 1] + (self.raw_xy[i11 + 1] - self.raw_xy[i01 + 1]) * tx;
        let dlx = dlx_t + (dlx_b - dlx_t) * ty;
        let dly = dly_t + (dly_b - dly_t) * ty;
        let dx = self.ex[0] * dlx + self.ey[0] * dly;
        let dy = self.ex[1] * dlx + self.ey[1] * dly;
        let mut allow;
        if let Some(g) = guard {
            allow = self.support(g, nx, ny, fx, fy);
            if allow <= 0.0 {
                return (0.0, 0.0);
            }
            // A hard stop at a protected edge compresses a whole cheek into the
            // last grid cell. Bound the drop along the backward sampling ray to
            // 0.4 px/px, leaving room for the TPS gradient and bilinear sampling.
            // Pixel centres obey f + 0.5 = scale * (s + 0.5) on both SDK paths.
            let vx = dx * (fx + 0.5) / (sx + 0.5).max(0.5);
            let vy = dy * (fy + 0.5) / (sy + 0.5).max(0.5);
            let distance = vx.hypot(vy);
            const MAX_DROP: f32 = 0.4;
            if distance * allow > MAX_DROP * 0.5 {
                // Probe half-cell steps, at most 32 for very large faces.
                let step = (0.5 / distance).max(1.0 / (MAX_DROP * 32.0));
                let mut t = step;
                while MAX_DROP * t < allow {
                    let ahead = self.support(
                        g,
                        nx + t * dlx / self.bw,
                        ny + t * dly / self.bw,
                        fx + t * vx,
                        fy + t * vy,
                    );
                    allow = allow.min(ahead + MAX_DROP * t);
                    t += step;
                }
            }
        } else {
            allow = self.neighbor_support(nx, ny);
        }
        let weight = allow * self.strength;
        (dx * weight, dy * weight)
    }

    #[inline]
    fn neighbor_support(&self, nx: f32, ny: f32) -> f32 {
        self.neighbors.iter().map(|m| m.keep([nx, ny])).fold(1.0, f32::min)
    }

    #[inline]
    fn support(&self, g: &SemanticWarpGuard, nx: f32, ny: f32, fx: f32, fy: f32) -> f32 {
        let allowed = g.small_face_at(fx, fy) * self.neighbor_support(nx, ny);
        if allowed <= 0.0 {
            return 0.0;
        }
        // A blurred face mask may extend over an object held against the jaw.
        // Protect the bilinear footprint too, as in the contour chin pass.
        // Use the same central chin zone as the neck/background pin mask.
        let d = sub([nx, ny], self.chin);
        let chin_weight = smoothstep(0.30 * 0.30, 0.23 * 0.23, dot(d, d));
        let occlusion = if chin_weight > 0.0 {
            chin_weight * g.chin_occ_at(fx, fy)
                .max(g.chin_occ_at(fx - 1.0, fy))
                .max(g.chin_occ_at(fx + 1.0, fy))
                .max(g.chin_occ_at(fx, fy - 1.0))
                .max(g.chin_occ_at(fx, fy + 1.0))
        } else {
            0.0
        };
        // Keep the ear and attached jewellery clear of the lateral warp.
        // Fade between the eye and the upper jaw, then return to full cheek
        // support below the nose. All distances are in the aligned face frame.
        let [eye, cheek] = self.eye_to_cheek[usize::from(nx > 0.0)];
        let [bridge, lower_bridge, nose, lips] = self.ear_height;
        let ear = smoothstep(0.5 * (eye + cheek), cheek, nx)
            * smoothstep(bridge, lower_bridge, ny)
            * smoothstep(lips, nose, ny);
        let eyewear = g.eye_glasses_lock_at(fx, fy);
        let foreground = g.face_fg_at(fx, fy).max(g.organ_lock_at(fx, fy));
        allowed
            * smoothstep(0.15, 0.55, foreground)
            * (1.0 - occlusion)
            * g.hand_occ_keep_at(fx, fy)
            * (1.0 - eyewear.max(ear))
            * (1.0 - 0.70 * g.teeth_lock_at(fx, fy))
    }

    /// Invert the backward TPS displacement field via fixed-point iteration to locate where
    /// source landmark `src` lands after `sym_liquify` has been applied (`dst + disp(dst) = src`).
    pub(super) fn forward_warp_point(
        &self,
        src: [f32; 2],
        guard: Option<&SemanticWarpGuard>,
        fscale_x: f32,
        fscale_y: f32,
    ) -> [f32; 2] {
        let mut dst = src;
        for _ in 0..10 {
            let fx = (dst[0] + 0.5) * fscale_x - 0.5;
            let fy = (dst[1] + 0.5) * fscale_y - 0.5;
            let (dx, dy) = self.eval(dst[0], dst[1], guard, fx, fy);
            let next = [src[0] - dx, src[1] - dy];
            if !next[0].is_finite() || !next[1].is_finite() {
                return src;
            }
            if (next[0] - dst[0]).hypot(next[1] - dst[1]) < 1e-3 {
                return next;
            }
            dst = next;
        }
        dst
    }

    /// Return a copy of `face` with 106-pt and optional 194-pt landmarks forward-warped through
    /// this TPS symmetry field so downstream `eye_sym` measures only residual eye asymmetry.
    pub(super) fn forward_warp_face(
        &self,
        face: &Face,
        guard: Option<&SemanticWarpGuard>,
        fscale_x: f32,
        fscale_y: f32,
    ) -> Face {
        let mut out = face.clone();
        for pt in &mut out.landmarks {
            *pt = self.forward_warp_point(*pt, guard, fscale_x, fscale_y);
        }
        if let Some(pts194) = out.landmarks_194.as_mut() {
            for pt in pts194 {
                *pt = self.forward_warp_point(*pt, guard, fscale_x, fscale_y);
            }
        }
        out
    }
}
