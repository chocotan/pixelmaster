//! Per-dab brush evaluation for manual Liquify, decomposed by tool mode
//! (Freeze/Thaw, Reconstruct, Smooth, Push, Push-Left, Twirl, Pucker, Bloat).

use super::{LiquifyBrushMode, LiquifyDab, LiquifyState, MaskStroke};

const DAB_RADIUS_RANGE_NORM: (f32, f32) = (0.0002, 0.5);
const DAB_RADIUS_MIN_PX: f32 = 2.0;
const DAB_PARAM_RANGE: (f32, f32) = (0.01, 1.0);
const MASK_WEIGHT_EPSILON: f32 = 1e-4;
const EDGE_PIN_MARGIN: f32 = 0.04;

const FREEZE_STRENGTH_COEFFS: (f32, f32, f32) = (0.35, 0.65, 0.05);
const PUSH_PRESSURE_COEFFS: (f32, f32, f32) = (0.14, 0.86, 0.65);
const RADIAL_PRESSURE_COEFFS: (f32, f32, f32, f32) = (0.01, 0.23, 0.01, 0.35);
const TWIRL_PRESSURE_COEFFS: (f32, f32, f32, f32) = (0.01, 0.18, 0.01, 0.25);
const RECONSTRUCT_PRESSURE_COEFFS: (f32, f32, f32, f32) = (0.03, 0.64, 0.02, 0.75);
const SMOOTH_PRESSURE_COEFFS: (f32, f32, f32, f32) = (0.03, 0.58, 0.02, 0.65);
const SMOOTH_SD_MAX_PX: f32 = 6.0;
const SMOOTH_GAIN_COEFFS: (f32, f32, f32, f32) = (1.5, 0.9, 0.05, 0.95);
const SMOOTH_FALLBACK_GAIN: f32 = 0.1;

const PUCKER_DIST_EPSILON: f32 = 1e-4;
const PUCKER_EXP: (f32, f32, f32) = (30.0, 3.25, 4.0);
const PUCKER_SPLIT_RADIUS: f32 = 0.3391;
const PUCKER_OUTER: (f32, f32, f32, f32, f32) = (36.0, 0.0694, 0.4, 0.25, 0.0434);
const PUCKER_INNER: (f32, f32) = (0.446, 0.7);
const PUCKER_CURVE_SCALE: (f32, f32) = (0.1, 2.0);
const BLOAT_EXP_COEFFS: (f32, f32) = (12.0, 2.5);

struct DabGeometry {
    fw: usize, mesh_w: f32, mesh_h: f32, cx: f32, cy: f32,
    radius: f32, radius2: f32, x0: usize, x1: usize, y0: usize, y1: usize,
}

impl DabGeometry {
    fn from_dab(width: u32, height: u32, dab: &LiquifyDab) -> Option<Self> {
        let (fw, fh) = (width as usize, height as usize);
        let (mesh_w, mesh_h) = (fw as f32, fh as f32);
        let radius = (dab.radius.clamp(DAB_RADIUS_RANGE_NORM.0, DAB_RADIUS_RANGE_NORM.1)
            * mesh_w.min(mesh_h))
        .max(DAB_RADIUS_MIN_PX);
        let (cx, cy) = (dab.x * mesh_w, dab.y * mesh_h);
        let x0 = ((cx - radius).floor() as i32).clamp(0, fw as i32 - 1) as usize;
        let x1 = ((cx + radius).ceil() as i32).clamp(0, fw as i32 - 1) as usize;
        let y0 = ((cy - radius).floor() as i32).clamp(0, fh as i32 - 1) as usize;
        let y1 = ((cy + radius).ceil() as i32).clamp(0, fh as i32 - 1) as usize;
        (x0 <= x1 && y0 <= y1).then_some(Self {
            fw, mesh_w, mesh_h, cx, cy, radius, radius2: radius * radius, x0, x1, y0, y1,
        })
    }

    fn for_each_in_circle(&self, mut visit: impl FnMut(usize)) {
        for y in self.y0..=self.y1 {
            let sy = y as f32 + 0.5;
            for x in self.x0..=self.x1 {
                if ((x as f32 + 0.5) - self.cx).hypot(sy - self.cy) <= self.radius {
                    visit(y * self.fw + x);
                }
            }
        }
    }
}

struct DabStrengths {
    rate: f32, direction: f32, push: f32, radial: f32, twirl: f32,
    reconstruct: f32, smooth: f32, point_diff_x: f32, point_diff_y: f32,
}

impl DabStrengths {
    fn from_dab(dab: &LiquifyDab, geom: &DabGeometry, pressure: f32) -> Self {
        let rate = dab.rate.clamp(DAB_PARAM_RANGE.0, DAB_PARAM_RANGE.1);
        let direction = if dab.direction < 0.0 { -1.0 } else { 1.0 };
        // Responsive Photoshop-grade push feel: high follow-through at default pressure without over-diffusion.
        Self {
            rate,
            direction,
            push: (PUSH_PRESSURE_COEFFS.0
                + PUSH_PRESSURE_COEFFS.1 * pressure.powf(PUSH_PRESSURE_COEFFS.2))
            .clamp(PUSH_PRESSURE_COEFFS.0, 1.0),
            radial: (RADIAL_PRESSURE_COEFFS.0 + RADIAL_PRESSURE_COEFFS.1 * pressure * rate)
                .clamp(RADIAL_PRESSURE_COEFFS.2, RADIAL_PRESSURE_COEFFS.3),
            twirl: (TWIRL_PRESSURE_COEFFS.0 + TWIRL_PRESSURE_COEFFS.1 * pressure * rate)
                .clamp(TWIRL_PRESSURE_COEFFS.2, TWIRL_PRESSURE_COEFFS.3),
            reconstruct: (RECONSTRUCT_PRESSURE_COEFFS.0 + RECONSTRUCT_PRESSURE_COEFFS.1 * pressure)
                .clamp(RECONSTRUCT_PRESSURE_COEFFS.2, RECONSTRUCT_PRESSURE_COEFFS.3),
            smooth: (SMOOTH_PRESSURE_COEFFS.0 + SMOOTH_PRESSURE_COEFFS.1 * pressure)
                .clamp(SMOOTH_PRESSURE_COEFFS.2, SMOOTH_PRESSURE_COEFFS.3),
            point_diff_x: dab.dx * geom.mesh_w,
            point_diff_y: dab.dy * geom.mesh_h,
        }
    }
}

#[derive(Clone, Copy, Default)]
struct SmoothStats { avg_x: f32, avg_y: f32, gain_x: f32, gain_y: f32 }

struct TexelSample {
    u: f32, v: f32, sx: f32, sy: f32, dl: f32, d2_rate: f32,
    density: f32, freeze_w: f32, edge_w: f32, mask: f32, src_u: f32, src_v: f32,
}

impl LiquifyState {
    pub(super) fn apply_stroke_dab(&mut self, dab: &LiquifyDab, stroke: &mut MaskStroke) -> bool {
        self.pin_edges = dab.pin_edges;
        let Some(geom) = DabGeometry::from_dab(self.width, self.height, dab) else {
            return false;
        };
        let pressure = dab.pressure.clamp(DAB_PARAM_RANGE.0, DAB_PARAM_RANGE.1);

        // Freeze / Thaw brush paints `freeze` mask directly (1.0 = unfrozen, 0.0 = frozen).
        if matches!(dab.mode, LiquifyBrushMode::Freeze | LiquifyBrushMode::Thaw) {
            return self.apply_mask_dab(dab.mode, &geom, pressure, stroke);
        }
        stroke.mode = None;

        // Snapshot only the affected bounding box from the previous field so reads inside the
        // circle see the exact prior field (matching `LiquifyRunWarp.frag` sampling `s_texture`).
        let (bw, bh) = (geom.x1 - geom.x0 + 1, geom.y1 - geom.y0 + 1);
        let (mut next_dx, mut next_dy) = (vec![0.0f32; bw * bh], vec![0.0f32; bw * bh]);
        for ry in 0..bh {
            let (src_off, dst_off) = ((geom.y0 + ry) * geom.fw + geom.x0, ry * bw);
            next_dx[dst_off..dst_off + bw].copy_from_slice(&self.dx[src_off..src_off + bw]);
            next_dy[dst_off..dst_off + bw].copy_from_slice(&self.dy[src_off..src_off + bw]);
        }

        let strengths = DabStrengths::from_dab(dab, &geom, pressure);
        let smooth_stats = if matches!(dab.mode, LiquifyBrushMode::Smooth) {
            self.compute_smooth_stats(&geom)
        } else {
            SmoothStats::default()
        };

        let mut modified = false;
        for y in geom.y0..=geom.y1 {
            let sy = y as f32 + 0.5;
            let v = sy / geom.mesh_h;
            for x in geom.x0..=geom.x1 {
                let sx = x as f32 + 0.5;
                let dl = (sx - geom.cx).hypot(sy - geom.cy);
                if dl > geom.radius {
                    continue;
                }
                let idx = y * geom.fw + x;
                let freeze_w = self.freeze[idx];
                if freeze_w <= MASK_WEIGHT_EPSILON {
                    continue;
                }
                let u = sx / geom.mesh_w;
                let edge_w = if self.pin_edges { edge_pin_weight(u, v) } else { 1.0 };
                if edge_w <= MASK_WEIGHT_EPSILON {
                    continue;
                }
                let d2_rate = (dl * dl / geom.radius2).clamp(0.0, 1.0);
                let sample = TexelSample {
                    u, v, sx, sy, dl, d2_rate,
                    density: sample_lut(&self.density_lut, d2_rate),
                    freeze_w, edge_w,
                    mask: freeze_w * edge_w * strengths.direction,
                    src_u: self.dx[idx] + u,
                    src_v: self.dy[idx] + v,
                };
                let (new_dx, new_dy) = match dab.mode {
                    LiquifyBrushMode::Reconstruct => eval_reconstruct(&strengths, &sample),
                    LiquifyBrushMode::Smooth => {
                        eval_smooth(self.dx[idx], self.dy[idx], &strengths, &smooth_stats, &sample)
                    }
                    LiquifyBrushMode::Push => self.eval_push(&geom, &strengths, &sample),
                    LiquifyBrushMode::PushLeft => self.eval_push_left(&geom, &strengths, &sample),
                    LiquifyBrushMode::Twirl => self.eval_twirl(&geom, &strengths, &sample),
                    LiquifyBrushMode::Pucker => self.eval_pucker(&geom, &strengths, &sample),
                    LiquifyBrushMode::Bloat => self.eval_bloat(&geom, &strengths, &sample),
                    LiquifyBrushMode::Freeze | LiquifyBrushMode::Thaw => unreachable!(),
                };
                let out_idx = (y - geom.y0) * bw + (x - geom.x0);
                next_dx[out_idx] = new_dx;
                next_dy[out_idx] = new_dy;
                modified = true;
            }
        }

        if modified {
            for ry in 0..bh {
                let (dst_off, src_off) = ((geom.y0 + ry) * geom.fw + geom.x0, ry * bw);
                self.dx[dst_off..dst_off + bw].copy_from_slice(&next_dx[src_off..src_off + bw]);
                self.dy[dst_off..dst_off + bw].copy_from_slice(&next_dy[src_off..src_off + bw]);
            }
            self.recompute_dirty();
            self.revision = self.revision.wrapping_add(1);
        }
        modified
    }

    fn apply_mask_dab(
        &mut self,
        mode: LiquifyBrushMode,
        geom: &DabGeometry,
        pressure: f32,
        stroke: &mut MaskStroke,
    ) -> bool {
        // Alt can reverse the brush midway: start a new pass at the current mask.
        if stroke.mode != Some(mode) {
            stroke.base.clone_from(&self.freeze);
            stroke.mode = Some(mode);
        }
        let freezing = mode == LiquifyBrushMode::Freeze;
        let strength = (FREEZE_STRENGTH_COEFFS.0 + FREEZE_STRENGTH_COEFFS.1 * pressure)
            .clamp(FREEZE_STRENGTH_COEFFS.2, 1.0);
        let mut modified = false;
        for y in geom.y0..=geom.y1 {
            let sy = y as f32 + 0.5;
            for x in geom.x0..=geom.x1 {
                let dl = ((x as f32 + 0.5) - geom.cx).hypot(sy - geom.cy);
                if dl > geom.radius {
                    continue;
                }
                let d2 = (dl * dl / geom.radius2).clamp(0.0, 1.0);
                let w = (sample_lut(&self.density_lut, d2) * strength).clamp(0.0, 1.0);
                let idx = y * geom.fw + x;
                // The strongest dab wins; overlap never compounds opacity.
                let base = stroke.base[idx];
                let value = &mut self.freeze[idx];
                let next = if freezing { value.min(base * (1.0 - w)) } else { value.max(base * (1.0 - w) + w) };
                modified |= next != *value;
                *value = next;
            }
        }
        if modified {
            self.revision = self.revision.wrapping_add(1);
        }
        modified
    }

    /// Precompute PixCake `u_diffAVG` & `u_diffSD` statistics inside the Smooth circle.
    fn compute_smooth_stats(&self, geom: &DabGeometry) -> SmoothStats {
        let (mut sum_x, mut sum_y, mut count) = (0.0f64, 0.0f64, 0.0f64);
        geom.for_each_in_circle(|idx| {
            sum_x += f64::from(self.dx[idx]);
            sum_y += f64::from(self.dy[idx]);
            count += 1.0;
        });
        if count <= 0.0 {
            return SmoothStats {
                avg_x: 0.0, avg_y: 0.0, gain_x: SMOOTH_FALLBACK_GAIN, gain_y: SMOOTH_FALLBACK_GAIN,
            };
        }
        let (avg_x, avg_y) = ((sum_x / count) as f32, (sum_y / count) as f32);
        let (mut var_x, mut var_y) = (0.0f64, 0.0f64);
        geom.for_each_in_circle(|idx| {
            let (vx, vy) = (f64::from(self.dx[idx] - avg_x), f64::from(self.dy[idx] - avg_y));
            var_x += vx * vx;
            var_y += vy * vy;
        });
        let sd_px_x = ((var_x / count).sqrt() as f32 * geom.mesh_w).min(SMOOTH_SD_MAX_PX);
        let sd_px_y = ((var_y / count).sqrt() as f32 * geom.mesh_h).min(SMOOTH_SD_MAX_PX);
        let gain_x = (SMOOTH_GAIN_COEFFS.0.powf(sd_px_x) - SMOOTH_GAIN_COEFFS.1)
            .clamp(SMOOTH_GAIN_COEFFS.2, SMOOTH_GAIN_COEFFS.3);
        let gain_y = (SMOOTH_GAIN_COEFFS.0.powf(sd_px_y) - SMOOTH_GAIN_COEFFS.1)
            .clamp(SMOOTH_GAIN_COEFFS.2, SMOOTH_GAIN_COEFFS.3);
        SmoothStats { avg_x, avg_y, gain_x, gain_y }
    }

    #[inline]
    fn eval_push(&self, g: &DabGeometry, s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
        let scale = t.density.sqrt() * s.push * t.freeze_w * t.edge_w;
        let dst_u = t.u - (s.point_diff_x * scale / g.mesh_w);
        let dst_v = t.v - (s.point_diff_y * scale / g.mesh_h);
        let (res_u, res_v) = self.compose_warp(t.u, t.v, t.src_u, t.src_v, dst_u, dst_v);
        (res_u - t.u, res_v - t.v)
    }

    #[inline]
    fn eval_push_left(&self, g: &DabGeometry, s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
        let scale = t.density.sqrt() * s.push * t.mask;
        // Perpendicular (-dy, +dx) in pixel space converted cleanly to normalized (u, v).
        let dst_u = t.u - (s.point_diff_y * scale / g.mesh_w);
        let dst_v = t.v + (s.point_diff_x * scale / g.mesh_h);
        let (res_u, res_v) = self.compose_warp(t.u, t.v, t.src_u, t.src_v, dst_u, dst_v);
        (res_u - t.u, res_v - t.v)
    }

    #[inline]
    fn eval_twirl(&self, g: &DabGeometry, s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
        let density5 = t.density * (1.0 - t.d2_rate.powi(5)) * (1.0 + t.d2_rate * t.d2_rate);
        let scale = density5 * s.twirl * t.mask;
        let (dx, dy) = (t.sx - g.cx, t.sy - g.cy);
        let dst_u = t.u - (-dy / g.mesh_w) * scale;
        let dst_v = t.v - (dx / g.mesh_h) * scale;
        let (res_u, res_v) = self.compose_warp(t.u, t.v, t.src_u, t.src_v, dst_u, dst_v);
        (res_u - t.u, res_v - t.v)
    }

    #[inline]
    fn eval_pucker(&self, g: &DabGeometry, s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
        let dl_safe = t.dl.max(PUCKER_DIST_EPSILON);
        let (dx, dy) = (t.u - g.cx / g.mesh_w, t.v - g.cy / g.mesh_h);
        let inv_dlr = (1.0 - t.dl / g.radius).clamp(0.0, 1.0);
        let scale = t.density * s.radial * t.freeze_w * t.edge_w;
        let density_rate = (1.0
            - inv_dlr.powf((1.0 - s.rate) * PUCKER_EXP.0 + PUCKER_EXP.1)
            - (PUCKER_EXP.2.powf(-inv_dlr)).powi(2) * (1.0 - s.rate))
        .max(0.0);
        let max_diff_x = (g.radius * dx / dl_safe - dx) * g.mesh_w * density_rate;
        let max_diff_y = (g.radius * dy / dl_safe - dy) * g.mesh_h * density_rate;
        let step_x = max_diff_x / g.mesh_w - (t.src_u - t.u);
        let step_y = max_diff_y / g.mesh_h - (t.src_v - t.v);
        let mut dlr = 1.0 - inv_dlr;
        dlr = if dlr > PUCKER_SPLIT_RADIUS {
            PUCKER_OUTER.0 * (dlr + PUCKER_OUTER.1 - PUCKER_OUTER.2).powi(2)
                + PUCKER_OUTER.3
                - PUCKER_OUTER.4
        } else {
            PUCKER_INNER.0 * dlr.max(0.0).powf(PUCKER_INNER.1)
        };
        dlr = s.rate * ((dlr + PUCKER_CURVE_SCALE.0) * PUCKER_CURVE_SCALE.1) + 1.0 - s.rate;
        let (dst_u, dst_v) = (t.u + step_x * scale * dlr, t.v + step_y * scale * dlr);
        let (res_u, res_v) = self.compose_warp(t.u, t.v, t.src_u, t.src_v, dst_u, dst_v);
        (res_u - t.u, res_v - t.v)
    }

    #[inline]
    fn eval_bloat(&self, g: &DabGeometry, s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
        let (dx, dy) = (t.sx - g.cx, t.sy - g.cy);
        let scale = t.density * s.radial * t.freeze_w * t.edge_w;
        let dlr = (t.dl / g.radius).clamp(0.0, 1.0);
        let density_rate = 1.0 - dlr.powf(s.rate * s.rate * BLOAT_EXP_COEFFS.0 + BLOAT_EXP_COEFFS.1);
        let step_x = -dx / g.mesh_w * density_rate - (t.src_u - t.u);
        let step_y = -dy / g.mesh_h * density_rate - (t.src_v - t.v);
        let (dst_u, dst_v) = (t.u + step_x * scale, t.v + step_y * scale);
        let (res_u, res_v) = self.compose_warp(t.u, t.v, t.src_u, t.src_v, dst_u, dst_v);
        (res_u - t.u, res_v - t.v)
    }
}

#[inline]
fn eval_reconstruct(s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
    let scale = (t.density * (1.0 + t.d2_rate * t.d2_rate) * s.reconstruct * t.freeze_w).clamp(0.0, 1.0);
    let dst_u = t.src_u - (t.src_u - t.u) * scale;
    let dst_v = t.src_v - (t.src_v - t.v) * scale;
    (dst_u - t.u, dst_v - t.v)
}

#[inline]
fn eval_smooth(cur_dx: f32, cur_dy: f32, s: &DabStrengths, sm: &SmoothStats, t: &TexelSample) -> (f32, f32) {
    // PixCake `LiquifyRunWarp.frag` Smooth: relax toward brush mean scaled by std dev.
    let scale = (t.density * (1.0 + t.d2_rate * t.d2_rate) * s.smooth * t.freeze_w * t.edge_w)
        .clamp(0.0, 1.0);
    (
        cur_dx - (cur_dx - sm.avg_x) * scale * sm.gain_x,
        cur_dy - (cur_dy - sm.avg_y) * scale * sm.gain_y,
    )
}

#[inline]
fn sample_lut(lut: &[f32], t: f32) -> f32 {
    if lut.is_empty() {
        return (1.0 - t).clamp(0.0, 1.0);
    }
    let pos = t.clamp(0.0, 1.0) * (lut.len() - 1) as f32;
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(lut.len() - 1);
    lut[i0] + (lut[i1] - lut[i0]) * (pos - i0 as f32)
}

#[inline]
fn edge_pin_weight(u: f32, v: f32) -> f32 {
    let t = (u.min(1.0 - u).min(v).min(1.0 - v) / EDGE_PIN_MARGIN).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
