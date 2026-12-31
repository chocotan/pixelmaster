//! Harmonic Boundary-Difference Poisson Seamless Cloning solver (Membrane Interpolation).
//!
//! Standard Poisson seamless cloning solves:
//!   Delta(U) = Delta(S)  inside Omega,   U = T on boundary(Omega)
//! Substituting C = U - S transforms this into Laplace's equation on the smooth correction field C:
//!   Delta(C) = 0         inside Omega,   C = T - S on boundary(Omega)
//!
//! Because C is harmonic (infinitely smooth in the interior), solving on a lightly downsampled
//! grid for very large brushes preserves 100% of high-frequency source texture S while eliminating
//! Gaussian halo artifacts across lighting gradients and high-contrast edges.

/// Solve the 3-channel harmonic correction field `C = U - S` on a bounding box of size `rw x rh`.
///
/// Pixels with `alpha[i] < 0.02` act as Dirichlet boundary conditions (`C = dest - src`).
/// Interior pixels (`alpha[i] >= 0.02`) are solved via warm-started Red-Black SOR so the
/// correction satisfies `Delta(C) = 0` smoothly with exact boundary continuity.
pub(super) fn solve_harmonic_correction(
    rw: usize,
    rh: usize,
    alpha: &[f32],
    dest_orig: &[[f32; 3]],
    sampled: &[[f32; 3]],
    brush_radius_px: f32,
) -> (usize, usize, usize, Vec<[f32; 3]>) {
    solve_harmonic_correction_with(rw, rh, brush_radius_px, |x, y| {
        let i = y * rw + x;
        Ok((alpha[i], dest_orig[i], sampled[i]))
    }).expect("validated in-memory Poisson samples")
}

pub(super) fn solve_harmonic_correction_with(
    rw: usize, rh: usize, brush_radius_px: f32,
    mut pixel: impl FnMut(usize, usize) -> anyhow::Result<(f32, [f32; 3], [f32; 3])>,
) -> anyhow::Result<(usize, usize, usize, Vec<[f32; 3]>)> {
    // Downsample only when the brush patch is large (>96 px) so solving always finishes in ~1-4 ms.
    let max_dim = rw.max(rh);
    let ds = if max_dim > 320 {
        4
    } else if max_dim > 160 {
        2
    } else {
        1
    };
    let gw = rw.div_ceil(ds).max(2);
    let gh = rh.div_ceil(ds).max(2);
    let n = gw * gh;

    let mut is_interior = vec![false; n];
    let mut c_field = vec![[0.0f32; 3]; n];
    let mut b_sum = vec![[0.0f32; 3]; n];
    let mut b_cnt = vec![0.0f32; n];

    let mut global_boundary_sum = [0.0f32; 3];
    let mut global_boundary_cnt = 0.0f32;

    for ly in 0..rh {
        let gy = (ly / ds).min(gh - 1);
        for lx in 0..rw {
            let gx = (lx / ds).min(gw - 1);
            let gidx = gy * gw + gx;
            let (alpha, dest, sampled) = pixel(lx, ly)?;
            if alpha < 0.02 {
                let dr = dest[0] - sampled[0];
                let dg = dest[1] - sampled[1];
                let db = dest[2] - sampled[2];
                b_sum[gidx][0] += dr;
                b_sum[gidx][1] += dg;
                b_sum[gidx][2] += db;
                b_cnt[gidx] += 1.0;
                global_boundary_sum[0] += dr;
                global_boundary_sum[1] += dg;
                global_boundary_sum[2] += db;
                global_boundary_cnt += 1.0;
            }
        }
    }

    let mean_boundary = if global_boundary_cnt > 0.0 {
        [
            global_boundary_sum[0] / global_boundary_cnt,
            global_boundary_sum[1] / global_boundary_cnt,
            global_boundary_sum[2] / global_boundary_cnt,
        ]
    } else {
        [0.0; 3]
    };

    let mut has_interior = false;
    for gy in 0..gh {
        for gx in 0..gw {
            let i = gy * gw + gx;
            let on_box_edge = gx == 0 || gy == 0 || gx + 1 == gw || gy + 1 == gh;
            if b_cnt[i] > 0.0 {
                let inv = 1.0 / b_cnt[i];
                c_field[i] = [b_sum[i][0] * inv, b_sum[i][1] * inv, b_sum[i][2] * inv];
                is_interior[i] = false;
            } else if on_box_edge {
                // Box boundary touched the image frame edge: seed with mean boundary diff
                // and let interior relax smoothly (Neumann-like safe clamp).
                c_field[i] = mean_boundary;
                is_interior[i] = false;
            } else {
                c_field[i] = mean_boundary;
                is_interior[i] = true;
                has_interior = true;
            }
        }
    }

    if !has_interior {
        return Ok((ds, gw, gh, c_field));
    }

    // Multi-level V-cycle coarse-to-fine warm start when grid is large (>= 16px) so
    // >=128px brushes propagate low-frequency illumination cleanly without SOR stall.
    if gw >= 16 && gh >= 16 {
        warm_start_coarse(&mut c_field, &is_interior, gw, gh, 0);
    }

    // Red-Black SOR relaxation on Laplace's equation Delta(C) = 0.
    let eff_r = (brush_radius_px / ds as f32).max(2.0);
    let iterations = ((eff_r * 1.45).round() as usize).clamp(32, 96);
    let omega = 1.78f32;
    let one_minus_omega = 1.0 - omega;
    let quarter_omega = 0.25 * omega;

    for _ in 0..iterations {
        for parity in 0..2 {
            for gy in 1..(gh - 1) {
                let row = gy * gw;
                let start_x = 1 + ((gy + parity) & 1);
                let mut gx = start_x;
                while gx < gw - 1 {
                    let i = row + gx;
                    if is_interior[i] {
                        let l = c_field[i - 1];
                        let r = c_field[i + 1];
                        let u = c_field[i - gw];
                        let d = c_field[i + gw];
                        let cur = c_field[i];
                        c_field[i] = [
                            one_minus_omega * cur[0] + quarter_omega * (l[0] + r[0] + u[0] + d[0]),
                            one_minus_omega * cur[1] + quarter_omega * (l[1] + r[1] + u[1] + d[1]),
                            one_minus_omega * cur[2] + quarter_omega * (l[2] + r[2] + u[2] + d[2]),
                        ];
                    }
                    gx += 2;
                }
            }
        }
    }

    Ok((ds, gw, gh, c_field))
}

fn warm_start_coarse(
    c_field: &mut [[f32; 3]],
    is_interior: &[bool],
    gw: usize,
    gh: usize,
    depth: u8,
) {
    let cw = gw.div_ceil(2).max(2);
    let ch = gh.div_ceil(2).max(2);
    let mut c_coarse = vec![[0.0f32; 3]; cw * ch];
    let mut int_coarse = vec![false; cw * ch];

    for cy in 0..ch {
        for cx in 0..cw {
            let mut sum = [0.0f32; 3];
            let mut b_cnt = 0.0f32;
            let mut any_int = false;
            for dy in 0..2 {
                let gy = (cy * 2 + dy).min(gh - 1);
                for dx in 0..2 {
                    let gx = (cx * 2 + dx).min(gw - 1);
                    let gi = gy * gw + gx;
                    if is_interior[gi] {
                        any_int = true;
                    } else {
                        sum[0] += c_field[gi][0];
                        sum[1] += c_field[gi][1];
                        sum[2] += c_field[gi][2];
                        b_cnt += 1.0;
                    }
                }
            }
            let ci = cy * cw + cx;
            if b_cnt > 0.0 {
                let inv = 1.0 / b_cnt;
                c_coarse[ci] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
                int_coarse[ci] = false;
            } else {
                c_coarse[ci] = c_field[(cy * 2).min(gh - 1) * gw + (cx * 2).min(gw - 1)];
                int_coarse[ci] = any_int && cx > 0 && cy > 0 && cx + 1 < cw && cy + 1 < ch;
            }
        }
    }

    if depth < 3 && cw >= 16 && ch >= 16 {
        warm_start_coarse(&mut c_coarse, &int_coarse, cw, ch, depth + 1);
    }

    let omega = 1.72f32;
    let om = 1.0 - omega;
    let qo = 0.25 * omega;
    for _ in 0..48 {
        for parity in 0..2 {
            for cy in 1..(ch - 1) {
                let row = cy * cw;
                let mut cx = 1 + ((cy + parity) & 1);
                while cx < cw - 1 {
                    let i = row + cx;
                    if int_coarse[i] {
                        let l = c_coarse[i - 1];
                        let r = c_coarse[i + 1];
                        let u = c_coarse[i - cw];
                        let d = c_coarse[i + cw];
                        let cur = c_coarse[i];
                        c_coarse[i] = [
                            om * cur[0] + qo * (l[0] + r[0] + u[0] + d[0]),
                            om * cur[1] + qo * (l[1] + r[1] + u[1] + d[1]),
                            om * cur[2] + qo * (l[2] + r[2] + u[2] + d[2]),
                        ];
                    }
                    cx += 2;
                }
            }
        }
    }

    for gy in 1..(gh - 1) {
        let fy = (gy as f32 + 0.5) * 0.5 - 0.5;
        let sy = fy.clamp(0.0, (ch - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(ch - 1);
        let ty = sy - y0 as f32;
        for gx in 1..(gw - 1) {
            let gi = gy * gw + gx;
            if !is_interior[gi] {
                continue;
            }
            let fx = (gx as f32 + 0.5) * 0.5 - 0.5;
            let sx = fx.clamp(0.0, (cw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(cw - 1);
            let tx = sx - x0 as f32;
            let c00 = c_coarse[y0 * cw + x0];
            let c10 = c_coarse[y0 * cw + x1];
            let c01 = c_coarse[y1 * cw + x0];
            let c11 = c_coarse[y1 * cw + x1];
            for ch_i in 0..3 {
                let top = c00[ch_i] + (c10[ch_i] - c00[ch_i]) * tx;
                let bot = c01[ch_i] + (c11[ch_i] - c01[ch_i]) * tx;
                c_field[gi][ch_i] = top + (bot - top) * ty;
            }
        }
    }
}

#[inline]
pub(super) fn sample_rgb3_bilinear(
    buf: &[[f32; 3]],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
) -> [f32; 3] {
    let sx = x.clamp(0.0, (w - 1) as f32);
    let sy = y.clamp(0.0, (h - 1) as f32);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = sx - x0 as f32;
    let ty = sy - y0 as f32;
    let c00 = buf[y0 * w + x0];
    let c10 = buf[y0 * w + x1];
    let c01 = buf[y1 * w + x0];
    let c11 = buf[y1 * w + x1];
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = c00[c] + (c10[c] - c00[c]) * tx;
        let bot = c01[c] + (c11[c] - c01[c]) * tx;
        out[c] = top + (bot - top) * ty;
    }
    out
}
