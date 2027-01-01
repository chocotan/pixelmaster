//! Evaluate prepared analytic operations in source pixels, in emission order.
use super::SemanticWarpGuard;
use crate::warp::analytic::{
    ellipse_keep, eye_scale_delta, protected_weight, ROTATION_LIMIT_RAD, STRETCH_LIMIT,
};
use crate::warp::{wire, AnalyticWarp, EyeAxis, EyeMotion, Motion, Protect};

impl AnalyticWarp {
    #[inline]
    pub(in crate::warp) fn displacement(
        &self,
        [gx, gy]: [f32; 2],
        guard: Option<&SemanticWarpGuard>,
        [fscale_x, fscale_y]: [f32; 2],
    ) -> [f32; 2] {
        if self.is_empty() {
            return [0., 0.];
        }
        let [sw, sh] = self.source;
        let [c_dir, s_dir] = self.direction;
        // The farthest a kernel centre can be from its nearest sample is
        // half a cell diagonal. Larger kernels already have a true sample.
        let half_diagonal_sq = 0.25 * (fscale_x.recip().powi(2) + fscale_y.recip().powi(2));
        let mut px = gx;
        let mut py = gy;
        let eval_keep = |qx: f32, qy: f32, mask: Protect, liquid: bool| -> f32 {
            let mut raw = 1.0f32;
            for (region, &[zcx, zcy, zrx, zry]) in Protect::ZONES.into_iter().zip(&self.zones) {
                if mask.contains(region) {
                    let zdx = qx - zcx;
                    let zdy = qy - zcy;
                    let zlx = zdx * c_dir + zdy * s_dir;
                    let zly = -zdx * s_dir + zdy * c_dir;
                    let zu = zlx / zrx;
                    let zv = zly / zry;
                    let zd2 = zu * zu + zv * zv;
                    raw *= ellipse_keep(zd2);
                }
            }
            let mut keep = protected_weight(mask, raw);
            if let Some(g) = guard {
                if !(mask & Protect::SEMANTIC).is_empty() {
                    let fx = (qx + 0.5) * fscale_x - 0.5;
                    let fy = (qy + 0.5) * fscale_y - 0.5;
                    if mask.contains(Protect::SEM_TEETH) {
                        keep *= 1.0 - 0.98 * g.teeth_lock_at(fx, fy);
                    }
                    if mask.contains(Protect::SEM_EYES) {
                        keep *= 1.0 - 0.98 * g.eye_lock_at(fx, fy);
                    }
                    if mask.contains(Protect::SEM_HEAD) {
                        keep *= g.small_face_at(fx, fy);
                    }
                    if mask.contains(Protect::SEM_GLASSES) {
                        // Eye symmetry uses the brow guard for its non-liquid edits.
                        let lock = if liquid {
                            super::smoothstep(0.05, 0.25, g.eye_glasses_lock_at(fx, fy))
                        } else if mask.contains(Protect::SEM_BROWS) {
                            g.eye_glasses_lock_at(fx, fy)
                        } else {
                            g.glasses_lock_at(fx, fy)
                        };
                        keep *= (1.0 - lock).clamp(0.0, 1.0);
                    }
                    if mask.contains(Protect::SEM_BROWS) {
                        keep *= (1.0 - 0.78 * g.brow_lock_at(fx, fy)).clamp(0.0, 1.0);
                    }
                    if mask.contains(Protect::SEM_BG) {
                        keep *= (1.0 - g.bg_lock_at(fx, fy)).clamp(0.0, 1.0);
                    }
                }
            }
            keep
        };
        for op in &self.ops {
            let [ocx, ocy] = op.center;
            let liquid = matches!(op.motion, Motion::Eye(_));
            let (orx, ory) = (op.rx, op.ry);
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
            let (rdx, rdy) = match op.motion {
                Motion::Scale(strength) => {
                    let s = strength.clamp(-0.300000995, 0.325);
                    let scale_delta = -s * edge * edge;
                    (dxp * scale_delta, dyp * scale_delta)
                }
                Motion::Rotate(radians) => {
                    let theta = radians.clamp(-ROTATION_LIMIT_RAD, ROTATION_LIMIT_RAD);
                    let ang = -theta * edge * edge;
                    let (sa, ca) = ang.sin_cos();
                    let rlx = lx * ca - ly * sa - lx;
                    let rly = lx * sa + ly * ca - ly;
                    (rlx * c_dir - rly * s_dir, rlx * s_dir + rly * c_dir)
                }
                Motion::Eye(eye) => {
                    // The falloff is circular in source pixels. Axis projections
                    // and their inverse rotations are in normalized UV.
                    let (axis, [fx, fy], (ax, ay)) = match eye {
                        EyeMotion::Radial(factors) => (None, factors, (1., 0.)),
                        EyeMotion::Directed {
                            axis,
                            factor,
                            radians,
                        } => {
                            let (s, c) = radians.sin_cos();
                            let direction = if axis == EyeAxis::Height {
                                (-s, c)
                            } else {
                                (c, s)
                            };
                            (Some(axis), [factor, 0.], direction)
                        }
                    };
                    let (dx, dy, r2) = if subpixel {
                        let half = 0.5 * (1.0 - orx * orx / half_diagonal_sq);
                        let (vx, vy) = if let Some(axis) = axis {
                            let sign = match axis {
                                EyeAxis::WidthNegative => -1.,
                                EyeAxis::WidthPositive => 1.,
                                EyeAxis::Height => (ax * (dxp / sw) + ay * (dyp / sh)).signum(),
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
                    if let Some(axis) = axis {
                        let projection = ax * (dx / sw) + ay * (dy / sh);
                        if (axis == EyeAxis::WidthNegative && projection > 0.0)
                            || (axis == EyeAxis::WidthPositive && projection < 0.0)
                        {
                            continue;
                        }
                        let shift = projection * eye_scale_delta(r, fx);
                        (shift * ax * sw, shift * ay * sh)
                    } else if fx == fy {
                        let delta = eye_scale_delta(r, fx);
                        (dx * delta, dy * delta)
                    } else {
                        // The 106-point fallback uses the eye-line frame.
                        let dlx = (dx * c_dir + dy * s_dir) * eye_scale_delta(r, fx);
                        let dly = (-dx * s_dir + dy * c_dir) * eye_scale_delta(r, fy);
                        (dlx * c_dir - dly * s_dir, dlx * s_dir + dly * c_dir)
                    }
                }
                Motion::Stretch([sx, sy]) => {
                    let [mx, my] = STRETCH_LIMIT;
                    let sx = sx.clamp(-mx, mx);
                    let sy = sy.clamp(-my, my);
                    let dlx = -lx * sx * edge * edge;
                    let dly = -ly * sy * edge * edge;
                    (dlx * c_dir - dly * s_dir, dlx * s_dir + dly * c_dir)
                }
                Motion::Push([push_dx, push_dy]) => {
                    let plx = push_dx * c_dir + push_dy * s_dir;
                    let ply = -push_dx * s_dir + push_dy * c_dir;
                    let du = (plx / orx).clamp(-wire::PUSH_UV_CLAMP, wire::PUSH_UV_CLAMP);
                    let dv = (ply / ory).clamp(-wire::PUSH_UV_CLAMP, wire::PUSH_UV_CLAMP);
                    let msq = (u - du) * (u - du) + (v - dv) * (v - dv);
                    let ratio = edge / (msq + edge + 1e-6);
                    let w_push = ratio * ratio;
                    (-w_push * push_dx, -w_push * push_dy)
                }
            };
            let w_dst = eval_keep(px, py, op.protect, liquid);
            let w_src = eval_keep(px + rdx * w_dst, py + rdy * w_dst, op.protect, liquid);
            let w_eff = w_dst * w_src;
            px += rdx * w_eff;
            py += rdy * w_eff;
        }
        [px - gx, py - gy]
    }
}
