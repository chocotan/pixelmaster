use super::cranial_mesh_common::clamp_edge_factor;
use super::crown_mesh::CrownMeshField;
use super::forehead::{Arch, ForeheadField};
use super::hair_volume_mesh::HairVolumeMeshField;
use super::{smoothstep, SemanticWarpGuard};
use crate::warp::{dot, uv_mesh::resolve_194_points, FaceFrame, LiquifyParams};
use crate::Face;

const CRANIAL_RAYS: usize = 27;

pub(super) enum CranialArchField {
    Hairline {
        mesh: ForeheadField,
        down: [f32; 2],
        brow: [f32; 2],
    },
    Legacy(CranialRays),
}

/// Preserve the semantic ray fallback for analyses with only 106 landmarks.
pub(super) struct CranialRays {
    center: [f32; 2],
    ex: [f32; 2],
    ey: [f32; 2],
    bw: f32,
    fh: f32,
    hl_t: f32,
    hc_t: f32,
    hv_l: f32,
    hv_r: f32,
    frame_w: f32,
    frame_h: f32,
    r_brow: [f32; CRANIAL_RAYS],
    r_hl: [f32; CRANIAL_RAYS],
    r_cr: [f32; CRANIAL_RAYS],
    bounds: [f32; 4],
}

/// Smooth bell-shaped 27-ray forehead hairline arch profile (zero at temples, broad across forehead).
const HL_ARCH_FACTORS: [f32; CRANIAL_RAYS] = [
    0.000, 0.000, 0.020, 0.030, 0.060, 0.110, 0.210, 0.270, 0.330, 0.390, 0.450, 0.460, 0.470,
    0.471, 0.470, 0.460, 0.450, 0.390, 0.330, 0.270, 0.210, 0.110, 0.060, 0.030, 0.020, 0.000,
    0.000,
];

/// Broad U-shaped double-shoulder cranial dome profile (fuller on upper crown sides to avoid pointy peaks).
const CROWN_DOME_FACTORS: [f32; CRANIAL_RAYS] = [
    0.000, 0.360, 0.470, 0.500, 0.650, 0.740, 0.790, 0.800, 0.800, 0.800, 0.770, 0.750, 0.720,
    0.700, 0.720, 0.750, 0.770, 0.800, 0.800, 0.800, 0.790, 0.740, 0.650, 0.500, 0.470, 0.360,
    0.000,
];

/// Legacy 106-point lateral hair-volume profile used only when `landmarks_194` is unavailable:
/// peaks smoothly along temple/side hair and tapers to zero across the central crown (`k=11..15`).
const HAIR_VOLUME_FACTORS: [f32; CRANIAL_RAYS] = [
    0.000, 0.120, 0.200, 0.240, 0.280, 0.300, 0.260, 0.200, 0.140, 0.080, 0.030, 0.000, 0.000,
    0.000, 0.000, 0.000, 0.030, 0.080, 0.140, 0.200, 0.260, 0.300, 0.280, 0.240, 0.200, 0.120,
    0.000,
];

impl CranialArchField {
    pub(super) fn build(
        face: &Face,
        frame: &FaceFrame,
        p: &LiquifyParams,
        guard: Option<&SemanticWarpGuard>,
        sw: f32,
        sh: f32,
    ) -> Option<Self> {
        let hl_t = (p.hairline / 100.0).clamp(-1.0, 1.0);
        // F39 uses a landmark arch independent of hair texture or segmentation.
        // With a valid 194-point face, crown and volume have their own mesh layers.
        if hl_t.abs() > 1e-4 {
            if let Some(pts) = resolve_194_points(face, None) {
                const RADIAL: [f32; 5] = [0.14, 0.13, 0.10, 0.056, 0.];
                const PROFILE: [f32; 14] = [
                    0., 0., 0.02, 0.03, 0.06, 0.11, 0.21, 0.27, 0.33, 0.39, 0.45, 0.46, 0.4699, 0.47,
                ];
                // Positive UI moves outwards. The reference degree runs in the
                // opposite direction along the inward-pointing radius and doubles.
                let mesh = ForeheadField::radial(&pts, Arch::Hairline, sw, sh, |ring, col| {
                    2. * hl_t * RADIAL[ring] * PROFILE[col.min(26 - col)]
                });
                // The inner rings still move near the brows. Keep a full
                // bilinear footprint above their highest point, including
                // under a fringe where the semantic brow mask can be empty.
                let down = frame.ey;
                let top = pts[..18]
                    .iter()
                    .map(|&point| dot(point, down))
                    .fold(f32::INFINITY, f32::min);
                let footprint = guard.map_or(0., |g| {
                    down[0].abs() * sw / g.w as f32 + down[1].abs() * sh / g.h as f32
                });
                let end = top - footprint;
                return Some(Self::Hairline {
                    mesh,
                    down,
                    brow: [end - 0.15 * frame.iod, end],
                });
            }
        }
        // Landmark-anchored crowns are owned by `CrownMeshField`; this ray-cast crown is only the
        // legacy fallback for analyses without usable `landmarks_194` (it also folds in `hair_crown_top`).
        let hc_t = if CrownMeshField::supports(face) {
            0.0
        } else {
            ((p.hair_crown + 1.3 * p.hair_crown_top) / 100.0).clamp(-1.0, 1.0)
        };
        // Landmark-anchored hair volume is owned by `HairVolumeMeshField`; this ray-cast path
        // is only the legacy fallback for analyses without usable `landmarks_194`.
        let (hv_l, hv_r) = if HairVolumeMeshField::supports(face) {
            (0.0, 0.0)
        } else {
            (
                ((p.hair_volume + p.hair_volume_left) / 100.0).clamp(-1.0, 1.0),
                ((p.hair_volume + p.hair_volume_right) / 100.0).clamp(-1.0, 1.0),
            )
        };
        if hl_t.abs() <= 1e-4 && hc_t.abs() <= 1e-4 && hv_l.abs() <= 1e-4 && hv_r.abs() <= 1e-4 {
            return None;
        }
        let lm = &face.landmarks;
        if lm.len() != 106 {
            return None;
        }
        let ex = frame.ex;
        let ey = frame.ey;
        let bw = frame.bw.max(8.0);
        let fh = frame.fh.max(8.0);
        let eye_mid = [
            0.5 * (frame.le[0] + frame.re[0]),
            0.5 * (frame.le[1] + frame.re[1]),
        ];
        let center = [
            0.55 * eye_mid[0] + 0.45 * lm[73][0],
            0.55 * eye_mid[1] + 0.45 * lm[73][1],
        ];

        let mut r_brow = [0.0f32; CRANIAL_RAYS];
        let mut r_hl = [0.0f32; CRANIAL_RAYS];
        let mut r_cr = [0.0f32; CRANIAL_RAYS];

        let fscale_x = guard.map_or(1.0, |g| g.w as f32 / sw.max(1.0));
        let fscale_y = guard.map_or(1.0, |g| g.h as f32 / sh.max(1.0));

        for k in 0..CRANIAL_RAYS {
            // Sweep from left temple (phi = pi) across top crown (phi = pi/2) to right temple (phi = 0)
            let frac = k as f32 / (CRANIAL_RAYS - 1) as f32;
            let phi = std::f32::consts::PI * (1.0 - frac);
            let ca = phi.cos();
            let sa = phi.sin();
            // Ray direction in image coordinates: +ca * ex - sa * ey (since ey points downward)
            let dir_x = ca * ex[0] - sa * ey[0];
            let dir_y = ca * ex[1] - sa * ey[1];

            let rb = (ca / (0.48 * bw)).hypot(sa / (0.28 * fh)).recip();
            let rhl_def = (ca / (0.56 * bw)).hypot(sa / (0.62 * fh)).recip();
            let rcr_def = (ca / (0.70 * bw)).hypot(sa / (0.94 * fh)).recip();

            r_brow[k] = rb;
            r_hl[k] = rhl_def;
            r_cr[k] = rcr_def;

            if let Some(g) = guard {
                let mut r_skin_end = 0.0f32;
                let mut r_hair_start = 0.0f32;
                let mut r_hair_end = 0.0f32;
                let r_max = (1.68 * fh).max(1.35 * bw);
                let step = (0.022 * fh).max(2.0);
                let mut r = rb;
                while r <= r_max {
                    let sx = center[0] + dir_x * r;
                    let sy = center[1] + dir_y * r;
                    if sx < 0.0 || sx >= sw || sy < 0.0 || sy >= sh {
                        break;
                    }
                    let fx = (sx + 0.5) * fscale_x - 0.5;
                    let fy = (sy + 0.5) * fscale_y - 0.5;
                    let fcore = g.face_skin_at(fx, fy);
                    let hair = g.hair_at(fx, fy);
                    if fcore > 0.35 && r < 0.95 * fh {
                        r_skin_end = r;
                    }
                    if hair > 0.35 {
                        if r_hair_start <= 0.0 {
                            r_hair_start = r;
                        }
                        r_hair_end = r;
                    }
                    r += step;
                }
                let det_hl = if r_skin_end > rb + 0.10 * fh && r_hair_start > rb + 0.08 * fh {
                    0.5 * (r_skin_end + r_hair_start)
                } else if r_skin_end > rb + 0.12 * fh {
                    r_skin_end
                } else if r_hair_start > rb + 0.10 * fh && r_hair_start < 0.85 * fh {
                    r_hair_start
                } else {
                    rhl_def
                };
                let clamped_hl = det_hl.clamp(rb + 0.12 * fh, (0.86 * fh).max(rhl_def * 1.18));
                r_hl[k] = 0.68 * clamped_hl + 0.32 * rhl_def;

                if r_hair_end > r_hl[k] + 0.08 * fh {
                    let clamped_cr = r_hair_end.clamp(r_hl[k] + 0.14 * fh, (1.55 * fh).max(rcr_def * 1.35));
                    r_cr[k] = 0.82 * clamped_cr + 0.18 * rcr_def;
                } else {
                    r_cr[k] = rcr_def.max(r_hl[k] + 0.18 * fh);
                }
            }
        }

        // Four-pass binomial smoothing guarantees a C² smooth arch & crown silhouette.
        let smooth_27 = |arr: &mut [f32; CRANIAL_RAYS]| {
            for _ in 0..4 {
                let prev = *arr;
                for k in 1..(CRANIAL_RAYS - 1) {
                    arr[k] = 0.25 * prev[k - 1] + 0.50 * prev[k] + 0.25 * prev[k + 1];
                }
            }
        };
        smooth_27(&mut r_hl);
        smooth_27(&mut r_cr);

        let max_r = r_cr
            .iter()
            .copied()
            .fold(0.0f32, f32::max)
            + 0.45 * fh;
        let has_vol = hv_l.abs() > 1e-4 || hv_r.abs() > 1e-4;
        let bounds = [
            center[0] - max_r,
            center[1] - max_r,
            center[0] + max_r,
            center[1] + if has_vol { max_r * 0.65 } else { max_r * 0.45 },
        ];
        Some(Self::Legacy(CranialRays {
            center,
            ex,
            ey,
            bw,
            fh,
            hl_t,
            hc_t,
            hv_l,
            hv_r,
            frame_w: sw,
            frame_h: sh,
            r_brow,
            r_hl,
            r_cr,
            bounds,
        }))
    }

    #[inline]
    pub(super) fn bounds(&self) -> [f32; 4] {
        match self {
            Self::Hairline { mesh, .. } => mesh.bounds(),
            Self::Legacy(rays) => rays.bounds,
        }
    }

    pub(super) fn eval(
        &self,
        sx: f32,
        sy: f32,
        guard: Option<&SemanticWarpGuard>,
        fx: f32,
        fy: f32,
        fscale_x: f32,
        fscale_y: f32,
    ) -> (f32, f32) {
        match self {
            Self::Hairline { mesh, down, brow } => {
                let [x, y] = mesh.eval(sx, sy, guard, fscale_x, fscale_y);
                if x == sx && y == sy {
                    return (0., 0.);
                }
                let lowest = dot([sx, sy], *down).max(dot([x, y], *down));
                let mut keep = 1. - smoothstep(brow[0], brow[1], lowest);
                // Makeup can extend above the detected contour. Respect the
                // existing feathered brow mask at both ends of the lookup.
                if let Some(g) = guard {
                    let mask = g.brow_lock_at(fx, fy).max(g.brow_lock_at(
                        fx + (x - sx) * fscale_x,
                        fy + (y - sy) * fscale_y,
                    ));
                    keep *= 1. - smoothstep(0.05, 0.25, mask);
                }
                ((x - sx) * keep, (y - sy) * keep)
            }
            Self::Legacy(rays) => rays.eval(sx, sy, guard, fx, fy, fscale_x, fscale_y),
        }
    }
}

impl CranialRays {
    fn eval(
        &self,
        sx: f32,
        sy: f32,
        guard: Option<&SemanticWarpGuard>,
        fx: f32,
        fy: f32,
        fscale_x: f32,
        fscale_y: f32,
    ) -> (f32, f32) {
        if sx < self.bounds[0] || sx > self.bounds[2] || sy < self.bounds[1] || sy > self.bounds[3] {
            return (0.0, 0.0);
        }
        let rx = sx - self.center[0];
        let ry = sy - self.center[1];
        let lx = rx * self.ex[0] + ry * self.ex[1];
        let ly = rx * self.ey[0] + ry * self.ey[1];
        let mut out_dx = 0.0f32;
        let mut out_dy = 0.0f32;

        // 3. Legacy 106-only lower-temple hair volume (`ly > 0.0`, disjoint from Block 2b to avoid
        //    double-stacking, bounded above the cheek/collar zone, with edge fade and hat lock).
        let hv_side = if lx < 0.0 { self.hv_l } else { self.hv_r };
        if hv_side.abs() > 1e-4 && ly > 0.0 && ly <= 0.45 * self.fh {
            let side_sign = if lx < 0.0 { -1.0f32 } else { 1.0f32 };
            let abs_lx = lx.abs();
            let r_face = 0.48 * self.bw;
            let r_hair = if lx < 0.0 { self.r_cr[0] } else { self.r_cr[CRANIAL_RAYS - 1] }
                .max(r_face + 0.16 * self.bw);
            let w_v = smoothstep(0.0, 0.14 * self.fh, ly)
                * (1.0 - smoothstep(0.24 * self.fh, 0.45 * self.fh, ly));
            let amp = hv_side * (0.055 * r_hair) * w_v;
            let abs_amp = amp.abs();
            if abs_amp > 1e-4 && abs_lx > r_face {
                let r_peak = r_hair;
                let r_zero = r_hair + (0.28 * self.bw).max(abs_amp * 2.5);
                if abs_lx < r_zero {
                    let w_rad = if abs_lx <= r_peak {
                        let u = ((abs_lx - r_face) / (r_peak - r_face).max(6.0)).clamp(0.0, 1.0);
                        u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                    } else {
                        let u = ((abs_lx - r_peak) / (r_zero - r_peak).max(6.0)).clamp(0.0, 1.0);
                        1.0 - u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                    };
                    // Positive `hv_side` expands hair outward (`+side_sign * ex`), so backward shifts inward (`-side_sign`).
                    let mut shift_x =
                        -side_sign * amp * w_rad * clamp_edge_factor(sx, sy, self.frame_w, self.frame_h);
                    if let Some(g) = guard {
                        let lock = |x: f32, y: f32| {
                            (1.0 - g.face_core_lock_at(x, y)) * (1.0 - g.headwear_at(x, y))
                        };
                        let keep_dst = lock(fx, fy);
                        let sfx = fx + self.ex[0] * shift_x * keep_dst * fscale_x;
                        let sfy = fy + self.ex[1] * shift_x * keep_dst * fscale_y;
                        let keep_src = lock(sfx, sfy);
                        shift_x *= keep_dst.min(keep_src);
                    }
                    out_dx += self.ex[0] * shift_x;
                    out_dy += self.ex[1] * shift_x;
                }
            }
        }

        // Upper cranial hemisphere ops (`hairline`, `hair_crown`, upper-lateral `hair_volume`).
        if ly > 0.08 * self.fh {
            return (out_dx, out_dy);
        }
        let dist = lx.hypot(ly);
        if dist < 4.0 {
            return (out_dx, out_dy);
        }
        let phi = (-ly).atan2(lx).clamp(0.0, std::f32::consts::PI);
        let kf = (1.0 - phi / std::f32::consts::PI) * (CRANIAL_RAYS - 1) as f32;
        let k0 = (kf.floor() as usize).min(CRANIAL_RAYS - 2);
        let frac = kf - k0 as f32;
        let lerp_k = |a: &[f32; CRANIAL_RAYS]| a[k0] + (a[k0 + 1] - a[k0]) * frac;

        let rb = lerp_k(&self.r_brow);
        let rh = lerp_k(&self.r_hl);
        let rc = lerp_k(&self.r_cr);
        let ux = rx / dist;
        let uy = ry / dist;
        let upper_fade = smoothstep(0.08 * self.fh, -0.06 * self.fh, ly);

        let mut dr_back = 0.0f32;

        // 1. Hairline arch (`hairline`, + raises the hairline, - lowers it).
        if self.hl_t.abs() > 1e-4 && dist > rb {
            let hl_f = lerp_k(&HL_ARCH_FACTORS);
            let r_outer = rc.max(rh + 0.28 * self.fh);
            if hl_f > 1e-4 && dist < r_outer {
                let w_rad = if dist <= rh {
                    let u = ((dist - rb) / (rh - rb).max(4.0)).clamp(0.0, 1.0);
                    0.5 * (1.0 - (std::f32::consts::PI * u).cos())
                } else {
                    let u = ((dist - rh) / (r_outer - rh).max(4.0)).clamp(0.0, 1.0);
                    let c = 0.5 * (1.0 + (std::f32::consts::PI * u).cos());
                    c * c
                };
                // Raising the arch moves it outward, so the backward lookup moves inward.
                let mut shift = -self.hl_t * (0.30 * rh) * hl_f * w_rad * upper_fade;
                if let Some(g) = guard {
                    let allow = g.head_allow_at(fx, fy) * (1.0 - g.organ_lock_at(fx, fy));
                    shift *= allow;
                }
                dr_back += shift;
            }
        }

        // 2. Cranial crown dome (`hair_crown`, + lifts & broadens hair crown in a U-shaped arch).
        if self.hc_t.abs() > 1e-4 {
            let r_in = rh.max(rb + 0.08 * self.fh);
            if dist > r_in {
                let cr_f = lerp_k(&CROWN_DOME_FACTORS);
                let kt = (13.0 - (kf - 13.0).abs()) / 13.0;
                let w_ang = if kt > 0.5 { 0.5 + 0.5 * (kt - 0.5) } else { kt.max(0.0) };
                let amp = self.hc_t * (0.148 * rc) * cr_f * w_ang * upper_fade;
                let abs_amp = amp.abs();
                if abs_amp > 1e-4 {
                    // Peak sits on the detected crown contour, never outside it in the background.
                    let r_peak = rc;
                    let r_zero = rc + (0.28 * self.fh).max(abs_amp * 2.5);
                    if dist < r_zero {
                        let w_rad = if dist <= r_peak {
                            let u = ((dist - r_in) / (r_peak - r_in).max(6.0)).clamp(0.0, 1.0);
                            u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                        } else {
                            let u = ((dist - r_peak) / (r_zero - r_peak).max(6.0)).clamp(0.0, 1.0);
                            1.0 - u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                        };
                        // Positive `hc_t` expands crown outward (+u), so backward lookup pulls inward (-u).
                        // Legacy crown keeps the frame-edge fade so close-up crowns do not clip at borders.
                        let mut shift_c = -amp * w_rad * clamp_edge_factor(sx, sy, self.frame_w, self.frame_h);
                        if let Some(g) = guard {
                            let fcore_dst = g.face_core_lock_at(fx, fy);
                            let keep_dst = 1.0 - fcore_dst;
                            let sfx = fx + ux * shift_c * keep_dst * fscale_x;
                            let sfy = fy + uy * shift_c * keep_dst * fscale_y;
                            let fcore_src = g.face_core_lock_at(sfx, sfy);
                            // Lock forehead skin on both dst and src so forehead never stretches upward.
                            shift_c *= keep_dst * (1.0 - fcore_src);
                        }
                        dr_back += shift_c;
                    }
                }
            }
        }

        // 2b. Legacy 106-only upper-lateral hair volume dome (zero at crown center, bounded amplitude).
        if hv_side.abs() > 1e-4 {
            let r_in = rh.max(rb + 0.08 * self.fh);
            if dist > r_in {
                let hv_f = lerp_k(&HAIR_VOLUME_FACTORS);
                let amp = hv_side * (0.20 * rc) * hv_f * upper_fade;
                let abs_amp = amp.abs();
                if abs_amp > 1e-4 {
                    // Peak stays on the detected contour (never pushed into background).
                    let r_peak = rc;
                    let r_zero = rc + (0.28 * self.fh).max(abs_amp * 2.5);
                    if dist < r_zero {
                        let w_rad = if dist <= r_peak {
                            let u = ((dist - r_in) / (r_peak - r_in).max(6.0)).clamp(0.0, 1.0);
                            u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                        } else {
                            let u = ((dist - r_peak) / (r_zero - r_peak).max(6.0)).clamp(0.0, 1.0);
                            1.0 - u * u * u * (u * (u * 6.0 - 15.0) + 10.0)
                        };
                        let mut shift_v =
                            -amp * w_rad * clamp_edge_factor(sx, sy, self.frame_w, self.frame_h);
                        if let Some(g) = guard {
                            let lock = |x: f32, y: f32| {
                                (1.0 - g.face_core_lock_at(x, y)) * (1.0 - g.headwear_at(x, y))
                            };
                            let keep_dst = lock(fx, fy);
                            let sfx = fx + ux * shift_v * keep_dst * fscale_x;
                            let sfy = fy + uy * shift_v * keep_dst * fscale_y;
                            let keep_src = lock(sfx, sfy);
                            shift_v *= keep_dst.min(keep_src);
                        }
                        dr_back += shift_v;
                    }
                }
            }
        }

        if dr_back.abs() >= 1e-4 {
            out_dx += ux * dr_back;
            out_dy += uy * dr_back;
        }
        (out_dx, out_dy)
    }
}
