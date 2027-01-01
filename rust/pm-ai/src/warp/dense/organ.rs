use super::SemanticWarpGuard;
use crate::warp::face::{HEIGHT_Y, WIDTH_NEGATIVE_X, WIDTH_POSITIVE_X};
use crate::warp::{
    eye_scale_delta, NATIVE_HEADER_ROWS, NATIVE_MAX_OPS, NATIVE_OP_ANISO_SCALE, NATIVE_OP_EYE,
    NATIVE_OP_ROTATE, NATIVE_OP_SCALE,
    PROTECT_SEM_BG, PROTECT_SEM_BROWS, PROTECT_SEM_EYES, PROTECT_SEM_GLASSES, PROTECT_SEM_HEAD,
    PROTECT_SEM_TEETH,
};

/// Evaluate analytic Mode B ops (organ or body tables) for one point `(gx, gy)`.
/// Supports isotropic scale, directional push, local rigid rotation (`OP_ROTATE`),
/// anisotropic axis scale (`OP_ANISO_SCALE`), and two-sided semantic protection.
#[inline]
pub(in crate::warp) fn eval_mode_b_tables(
    tables: &[[[f32; 4]; 64]],
    gx: f32,
    gy: f32,
    sw: f32,
    sh: f32,
    guard: Option<&SemanticWarpGuard>,
    fscale_x: f32,
    fscale_y: f32,
) -> (f32, f32) {
    if tables.is_empty() {
        return (0.0, 0.0);
    }
    let min_ext = sw.min(sh).max(1.0);
    // The farthest a kernel centre can be from its nearest sample is
    // half a cell diagonal. Larger kernels already have a true sample.
    let half_diagonal_sq = 0.25 * (fscale_x.recip().powi(2) + fscale_y.recip().powi(2));
    let mut px = gx;
    let mut py = gy;
    for table in tables {
        if table[0][0] >= -5.0 {
            continue;
        }
        let n_ops = (table[0][1].round() as usize).min(NATIVE_MAX_OPS);
        let raw_c = table[0][2];
        let raw_s = table[0][3];
        let rlen = raw_c.hypot(raw_s);
        let (c_dir, s_dir) = if rlen > 1e-4 {
            (raw_c / rlen, raw_s / rlen)
        } else {
            (1.0, 0.0)
        };
        let eval_keep = |qx: f32, qy: f32, mask_bits: u32, liquid: bool| -> f32 {
            let mut raw = 1.0f32;
            for z in 0..3usize {
                if (mask_bits & (1u32 << z)) != 0 {
                    let row = table[1 + z];
                    let zcx = row[0] * sw;
                    let zcy = row[1] * sh;
                    let zrx = (row[2] * min_ext).max(1.0);
                    let zry = (row[3] * min_ext).max(1.0);
                    let zdx = qx - zcx;
                    let zdy = qy - zcy;
                    let zlx = zdx * c_dir + zdy * s_dir;
                    let zly = -zdx * s_dir + zdy * c_dir;
                    let zu = zlx / zrx;
                    let zv = zly / zry;
                    let zd2 = zu * zu + zv * zv;
                    let t = ((zd2 - 0.8464) / (2.0164 - 0.8464)).clamp(0.0, 1.0);
                    raw *= t * t * (3.0 - 2.0 * t);
                }
            }
            let prot_str = if (mask_bits & 8) != 0 { 0.65 } else { 1.0 };
            let mut keep = 1.0 - prot_str * (1.0 - raw);
            if let Some(g) = guard {
                const SEM_MASK: u32 = PROTECT_SEM_TEETH
                    | PROTECT_SEM_EYES
                    | PROTECT_SEM_HEAD
                    | PROTECT_SEM_GLASSES
                    | PROTECT_SEM_BROWS
                    | PROTECT_SEM_BG;
                if (mask_bits & SEM_MASK) != 0 {
                    let fx = (qx + 0.5) * fscale_x - 0.5;
                    let fy = (qy + 0.5) * fscale_y - 0.5;
                    if (mask_bits & PROTECT_SEM_TEETH) != 0 {
                        keep *= 1.0 - 0.98 * g.teeth_lock_at(fx, fy);
                    }
                    if (mask_bits & PROTECT_SEM_EYES) != 0 {
                        keep *= 1.0 - 0.98 * g.eye_lock_at(fx, fy);
                    }
                    if (mask_bits & PROTECT_SEM_HEAD) != 0 {
                        keep *= g.small_face_at(fx, fy);
                    }
                    if (mask_bits & PROTECT_SEM_GLASSES) != 0 {
                        // Eye symmetry uses the brow guard for its non-liquid edits.
                        let lock = if liquid {
                            super::smoothstep(0.05, 0.25, g.eye_glasses_lock_at(fx, fy))
                        } else if mask_bits & PROTECT_SEM_BROWS != 0 {
                            g.eye_glasses_lock_at(fx, fy)
                        } else {
                            g.glasses_lock_at(fx, fy)
                        };
                        keep *= (1.0 - lock).clamp(0.0, 1.0);
                    }
                    if (mask_bits & PROTECT_SEM_BROWS) != 0 {
                        keep *= (1.0 - 0.78 * g.brow_lock_at(fx, fy)).clamp(0.0, 1.0);
                    }
                    if (mask_bits & PROTECT_SEM_BG) != 0 {
                        keep *= (1.0 - g.bg_lock_at(fx, fy)).clamp(0.0, 1.0);
                    }
                }
            }
            keep
        };
        for op_idx in 0..n_ops {
            let r0 = table[NATIVE_HEADER_ROWS + op_idx * 2];
            let r1 = table[NATIVE_HEADER_ROWS + op_idx * 2 + 1];
            let kind = r0[0];
            if kind < 0.5 {
                continue;
            }
            let ocx = r0[1] * sw;
            let ocy = r0[2] * sh;
            let mask_bits = r0[3].round().max(0.0) as u32;
            let eye_width = kind == WIDTH_NEGATIVE_X || kind == WIDTH_POSITIVE_X;
            let directional_eye = eye_width || kind == HEIGHT_Y;
            let liquid = kind == NATIVE_OP_EYE || directional_eye;
            let min_radius = if liquid { 1e-6 } else { 1.0 };
            let orx = (r1[0] * min_ext).max(min_radius);
            let ory = (r1[1] * min_ext).max(min_radius);
            let dxp = px - ocx;
            let dyp = py - ocy;
            let lx = dxp * c_dir + dyp * s_dir;
            let ly = -dxp * s_dir + dyp * c_dir;
            let u = lx / orx;
            let v = ly / ory;
            let r2 = u * u + v * v;
            // A small eye kernel can fit between field samples. Sample toward a
            // lobe peak within the affected texel, without enlarging the kernel.
            let subpixel = liquid && orx * orx < half_diagonal_sq;
            if subpixel {
                if (dxp.abs() - orx) * fscale_x >= 0.5 || (dyp.abs() - orx) * fscale_y >= 0.5 {
                    continue;
                }
            } else if r2 >= 1.0 {
                continue;
            }
            let edge = (1.0 - r2).max(0.0);
            let (rdx, rdy) = if (kind - NATIVE_OP_SCALE).abs() < 0.5 {
                let s = r1[2].clamp(-0.300000995, 0.325);
                let scale_delta = -s * edge * edge;
                (dxp * scale_delta, dyp * scale_delta)
            } else if (kind - NATIVE_OP_ROTATE).abs() < 0.5 {
                let theta = r1[2].clamp(-0.22, 0.22);
                let ang = -theta * edge * edge;
                let (sa, ca) = ang.sin_cos();
                let rlx = lx * ca - ly * sa - lx;
                let rly = lx * sa + ly * ca - ly;
                (rlx * c_dir - rly * s_dir, rlx * s_dir + rly * c_dir)
            } else if liquid {
                // The falloff is circular in source pixels. The local X/Y
                // projections and their inverse rotations are in normalized UV.
                let (s, c) = if directional_eye { r1[3].sin_cos() } else { (0.0, 1.0) };
                let (ax, ay) = if kind == HEIGHT_Y { (-s, c) } else { (c, s) };
                let (dx, dy, r2) = if subpixel {
                    let half = 0.5 * (1.0 - orx * orx / half_diagonal_sq);
                    let (vx, vy) = if directional_eye {
                        let sign = if eye_width {
                            if kind == WIDTH_NEGATIVE_X { -1.0 } else { 1.0 }
                        } else {
                            (ax * (dxp / sw) + ay * (dyp / sh)).signum()
                        };
                        (sign * ax / sw, sign * ay / sh)
                    } else {
                        (dxp, dyp)
                    };
                    let peak = 0.5 * orx / vx.hypot(vy).max(1e-12);
                    let dx = (peak * vx).clamp(dxp - half / fscale_x, dxp + half / fscale_x);
                    let dy = (peak * vy).clamp(dyp - half / fscale_y, dyp + half / fscale_y);
                    (dx, dy, (dx * dx + dy * dy) / (orx * orx))
                } else {
                    (dxp, dyp, r2)
                };
                if r2 >= 1.0 {
                    continue;
                }
                let r = r2.sqrt();
                if directional_eye {
                    let projection = ax * (dx / sw) + ay * (dy / sh);
                    if (kind == WIDTH_NEGATIVE_X && projection > 0.0)
                        || (kind == WIDTH_POSITIVE_X && projection < 0.0)
                    {
                        continue;
                    }
                    let shift = projection * eye_scale_delta(r, r1[2]);
                    (shift * ax * sw, shift * ay * sh)
                } else if r1[2] == r1[3] {
                    let delta = eye_scale_delta(r, r1[2]);
                    (dx * delta, dy * delta)
                } else {
                    // The 106-point fallback uses the eye-line frame.
                    let dlx = (dx * c_dir + dy * s_dir) * eye_scale_delta(r, r1[2]);
                    let dly = (-dx * s_dir + dy * c_dir) * eye_scale_delta(r, r1[3]);
                    (dlx * c_dir - dly * s_dir, dlx * s_dir + dly * c_dir)
                }
            } else if (kind - NATIVE_OP_ANISO_SCALE).abs() < 0.5 {
                let sx = r1[2].clamp(-0.32, 0.32);
                let sy = r1[3].clamp(-0.400000989, 0.400000989);
                let dlx = -lx * sx * edge * edge;
                let dly = -ly * sy * edge * edge;
                (dlx * c_dir - dly * s_dir, dlx * s_dir + dly * c_dir)
            } else {
                let push_dx = r1[2] * min_ext;
                let push_dy = r1[3] * min_ext;
                let plx = push_dx * c_dir + push_dy * s_dir;
                let ply = -push_dx * s_dir + push_dy * c_dir;
                let du = (plx / orx).clamp(-0.40, 0.40);
                let dv = (ply / ory).clamp(-0.40, 0.40);
                let msq = (u - du) * (u - du) + (v - dv) * (v - dv);
                let ratio = edge / (msq + edge + 1e-6);
                let w_push = ratio * ratio;
                (-w_push * push_dx, -w_push * push_dy)
            };
            let w_dst = eval_keep(px, py, mask_bits, liquid);
            let w_src = eval_keep(px + rdx * w_dst, py + rdy * w_dst, mask_bits, liquid);
            let w_eff = w_dst * w_src;
            px += rdx * w_eff;
            py += rdy * w_eff;
        }
    }
    (px - gx, py - gy)
}
