//! Per-dab brush evaluation for manual Liquify, decomposed by tool mode
//! (Freeze/Thaw, Reconstruct, Smooth, Push, Push-Left, Twirl, Pucker, Bloat).

use super::field::sample_channel_bilinear;
use super::{LiquifyBrushMode, LiquifyDab, LiquifyState, MaskStroke};

const DAB_RADIUS_RANGE_NORM: (f32, f32) = (0.0002, 0.75);
const DAB_RADIUS_MIN_PX: f32 = 1.25;
const DAB_PARAM_RANGE: (f32, f32) = (0.01, 1.0);
const MASK_WEIGHT_EPSILON: f32 = 1e-4;
const EDGE_PIN_MARGIN: f32 = 0.008;

const FREEZE_STRENGTH_COEFFS: (f32, f32, f32) = (0.35, 0.65, 0.05);
const LIQUIFY_P50: f32 = 0.404_215_9;

struct DabGeometry {
    fw: usize, mesh_w: f32, mesh_h: f32, cx: f32, cy: f32,
    radius: f32, radius2: f32, x0: usize, x1: usize, y0: usize, y1: usize,
}

impl DabGeometry {
    // A bilinear cell's determinant is affine, so its minimum is at a corner.
    fn folds(&self, dx: &[f32], dy: &[f32], scale: &[f32]) -> bool {
        let w = self.x1 - self.x0 + 1;
        let delta = |a: usize, b: usize| {
            ((dx[b] - dx[a]) * self.mesh_w, (dy[b] - dy[a]) * self.mesh_h)
        };
        let reversed = |x: (f32, f32), y: (f32, f32)| {
            let det = (1.0 + x.0) * (1.0 + y.1) - x.1 * y.0;
            !det.is_finite() || det <= 0.0
        };
        for row in 0..self.y1 - self.y0 {
            for col in 0..w - 1 {
                let i = row * w + col;
                let top = delta(i, i + 1);
                let bottom = delta(i + w, i + w + 1);
                let left = delta(i, i + w);
                let right = delta(i + 1, i + w + 1);
                if reversed(top, left) || reversed(top, right)
                    || reversed(bottom, left) || reversed(bottom, right)
                {
                    // An old fold outside this dab's support must not block editing nearby.
                    if [i, i + 1, i + w, i + w + 1].iter().any(|&j| scale[j] != 0.0) {
                        return true;
                    }
                }
            }
        }
        false
    }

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
}

/// Reference pressure curve (`pressure_pct in 1..=100 -> [0.0075, 0.7275]`).
#[inline]
pub(super) fn liquify_pressure(pressure_pct: f32) -> f32 {
    let u = ((pressure_pct.clamp(1.0, 100.0) - 1.0) / 99.0).sqrt();
    0.0075 + 0.72 * (1.0 - (0.5 * std::f32::consts::PI * u).cos())
}

struct DabStrengths {
    direction: f32,
    push: f32,
    pucker: f32,
    bloat: f32,
    twirl: f32,
    reconstruct: f32,
    smooth: f32,
    smooth_stride: isize,
    point_diff_x: f32,
    point_diff_y: f32,
}

impl DabStrengths {
    // Push has one constant direction. Square only its scalar speed, never the prior map.
    fn integrate_push(&self, mut scale: Vec<f32>, w: usize, h: usize) -> Vec<f32> {
        const STEPS: usize = 5;
        let mut scratch = vec![0.0; scale.len()];
        for v in &mut scale {
            *v /= (1 << STEPS) as f32;
        }
        for _ in 0..STEPS {
            for (i, &v) in scale.iter().enumerate() {
                if v == 0.0 { continue; }
                let x = (i % w) as f32 + 0.5 - self.point_diff_x * v;
                let y = (i / w) as f32 + 0.5 - self.point_diff_y * v;
                scratch[i] = v + sample_channel_bilinear(
                    &scale, w as u32, h as u32, x / w as f32, y / h as f32,
                );
            }
            std::mem::swap(&mut scale, &mut scratch);
        }
        scale
    }

    fn from_dab(dab: &LiquifyDab, geom: &DabGeometry, pressure_01: f32, gamma: f32) -> Self {
        let s = dab.rate.clamp(DAB_PARAM_RANGE.0, DAB_PARAM_RANGE.1);
        let s4 = s * s * s * s + 0.05;
        let direction = if dab.direction < 0.0 { -1.0 } else { 1.0 };
        let p_pct = (pressure_01 * 100.0).clamp(1.0, 100.0);
        let push = liquify_pressure(p_pct);
        // Preserve optional pressure scaling around the p=50 reference (`LIQUIFY_P50`).
        let p_scale = (push / LIQUIFY_P50).clamp(0.15, 1.85);
        // Reference radial/twirl/reconstruct/smooth speed curves.
        let pucker_base = (LIQUIFY_P50 * (0.01875 * s + 0.05) * (0.45 * s4) * p_scale).clamp(0.0005, 0.35);
        let bloat_base = (pucker_base * (2.0 - gamma).max(0.25)).clamp(0.0005, 0.35);
        let twirl = (LIQUIFY_P50 * s4 * 0.6666 * 0.0575 * p_scale).clamp(0.0005, 0.25);
        let reconstruct = (LIQUIFY_P50 * 0.10 * s4 * p_scale).clamp(0.002, 1.0);
        let smooth = (LIQUIFY_P50 * s4 * p_scale).clamp(0.01, 1.0);
        let smooth_stride = (geom.radius * 0.08).round().clamp(1.0, 8.0) as isize;
        Self {
            direction,
            push,
            pucker: pucker_base,
            bloat: bloat_base,
            twirl,
            reconstruct,
            smooth,
            smooth_stride,
            point_diff_x: dab.dx * geom.mesh_w,
            point_diff_y: dab.dy * geom.mesh_h,
        }
    }
}

struct TexelSample {
    u: f32, v: f32, sx: f32, sy: f32,
    density: f32, freeze_w: f32, edge_w: f32, mask: f32, src_u: f32, src_v: f32,
}

impl LiquifyState {
    pub(super) fn apply_stroke_dab(&mut self, dab: &LiquifyDab, stroke: &mut MaskStroke) -> bool {
        let previous_pin = self.pin_edges;
        self.pin_edges = dab.pin_edges;
        let Some(mut geom) = DabGeometry::from_dab(self.width, self.height, dab) else {
            return false;
        };
        let pressure = dab.pressure.clamp(DAB_PARAM_RANGE.0, DAB_PARAM_RANGE.1);

        // Freeze / Thaw brush paints `freeze` mask directly (1.0 = unfrozen, 0.0 = frozen).
        if matches!(dab.mode, LiquifyBrushMode::Freeze | LiquifyBrushMode::Thaw) {
            self.ensure_density_lut(50.0);
            return self.apply_mask_dab(dab.mode, &geom, pressure, stroke);
        }
        stroke.mode = None;
        let density_pct = if dab.density > 1.0 {
            dab.density
        } else {
            dab.density * 100.0
        };
        let gamma = self.ensure_density_lut(density_pct);

        // Snapshot only the affected bounding box from the previous field so reads inside the
        // circle see the exact prior field (matching `LiquifyRunWarp.frag` sampling `s_texture`).
        // Include cells straddling the support. The upper ceil bounds already lie outside.
        let push = dab.mode == LiquifyBrushMode::Push;
        if push {
            geom.x0 = geom.x0.saturating_sub(1);
            geom.y0 = geom.y0.saturating_sub(1);
        }
        let (bw, bh) = (geom.x1 - geom.x0 + 1, geom.y1 - geom.y0 + 1);
        let mut velocity = if push { vec![0.0; bw * bh] } else { Vec::new() };
        let (mut next_dx, mut next_dy) = (vec![0.0f32; bw * bh], vec![0.0f32; bw * bh]);
        for ry in 0..bh {
            let (src_off, dst_off) = ((geom.y0 + ry) * geom.fw + geom.x0, ry * bw);
            next_dx[dst_off..dst_off + bw].copy_from_slice(&self.dx[src_off..src_off + bw]);
            next_dy[dst_off..dst_off + bw].copy_from_slice(&self.dy[src_off..src_off + bw]);
        }

        let strengths = DabStrengths::from_dab(dab, &geom, pressure, gamma);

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
                    u, v, sx, sy,
                    density: sample_lut(&self.density_lut, d2_rate),
                    freeze_w, edge_w,
                    mask: freeze_w * edge_w * strengths.direction,
                    src_u: self.dx[idx] + u,
                    src_v: self.dy[idx] + v,
                };
                let out_idx = (y - geom.y0) * bw + (x - geom.x0);
                let (new_dx, new_dy) = match dab.mode {
                    LiquifyBrushMode::Reconstruct => eval_reconstruct(&strengths, &sample),
                    LiquifyBrushMode::Smooth => self.eval_smooth(x, y, &strengths, &sample),
                    LiquifyBrushMode::Push => {
                        let scale = sample.density * strengths.push * freeze_w * edge_w;
                        velocity[out_idx] = scale;
                        self.eval_push(&geom, &strengths, u, v, idx, scale)
                    }
                    LiquifyBrushMode::PushLeft => self.eval_push_left(&geom, &strengths, &sample),
                    LiquifyBrushMode::Twirl => self.eval_twirl(&geom, &strengths, &sample),
                    LiquifyBrushMode::Pucker => self.eval_pucker(&geom, &strengths, &sample),
                    LiquifyBrushMode::Bloat => self.eval_bloat(&geom, &strengths, &sample),
                    LiquifyBrushMode::Freeze | LiquifyBrushMode::Thaw => unreachable!(),
                };
                next_dx[out_idx] = new_dx;
                next_dy[out_idx] = new_dy;
                modified = true;
            }
        }

        if push && modified && geom.folds(&next_dx, &next_dy, &velocity) {
            let scale = strengths.integrate_push(velocity, bw, bh);
            for (i, &weight) in scale.iter().enumerate() {
                if weight == 0.0 { continue; }
                let x = geom.x0 + i % bw;
                let y = geom.y0 + i / bw;
                let u = (x as f32 + 0.5) / geom.mesh_w;
                let v = (y as f32 + 0.5) / geom.mesh_h;
                (next_dx[i], next_dy[i]) = self.eval_push(&geom, &strengths, u, v, y * geom.fw + x, weight);
            }
            // Finite grids and sharp freeze boundaries can still reverse a cell.
            if geom.folds(&next_dx, &next_dy, &scale) {
                self.pin_edges = previous_pin;
                return false;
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

    #[inline]
    fn eval_push(&self, g: &DabGeometry, s: &DabStrengths, u: f32, v: f32, idx: usize, scale: f32) -> (f32, f32) {
        let dst_u = u - s.point_diff_x * scale / g.mesh_w;
        let dst_v = v - s.point_diff_y * scale / g.mesh_h;
        let (res_u, res_v) = self.compose_warp(u, v, self.dx[idx] + u, self.dy[idx] + v, dst_u, dst_v);
        (res_u - u, res_v - v)
    }

    #[inline]
    fn eval_push_left(&self, g: &DabGeometry, s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
        // 1:1 LiquifyRunWarp.frag:51-52 — direct raised-cosine density, no `.sqrt()`.
        let scale = t.density * s.push * t.mask;
        let dst_u = t.u - (s.point_diff_y * scale / g.mesh_w);
        let dst_v = t.v + (s.point_diff_x * scale / g.mesh_h);
        let (res_u, res_v) = self.compose_warp(t.u, t.v, t.src_u, t.src_v, dst_u, dst_v);
        (res_u - t.u, res_v - t.v)
    }

    #[inline]
    fn eval_twirl(&self, g: &DabGeometry, s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
        let angle = t.density * s.twirl * t.mask;
        let (sin_a, cos_a) = angle.sin_cos();
        let (dx, dy) = (t.sx - g.cx, t.sy - g.cy);
        let rot_x = dx * cos_a - dy * sin_a;
        let rot_y = dx * sin_a + dy * cos_a;
        let dst_u = (g.cx + rot_x) / g.mesh_w;
        let dst_v = (g.cy + rot_y) / g.mesh_h;
        let (res_u, res_v) = self.compose_warp(t.u, t.v, t.src_u, t.src_v, dst_u, dst_v);
        (res_u - t.u, res_v - t.v)
    }

    #[inline]
    fn eval_pucker(&self, g: &DabGeometry, s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
        // 1:1 LiquifyRunWarp.frag:102-112 — radial pull outward in source space to pinch inward.
        let scale = 1.0 + t.density * s.pucker * t.freeze_w * t.edge_w;
        let (cu, cv) = (g.cx / g.mesh_w, g.cy / g.mesh_h);
        let dst_u = cu + (t.u - cu) * scale;
        let dst_v = cv + (t.v - cv) * scale;
        let (res_u, res_v) = self.compose_warp(t.u, t.v, t.src_u, t.src_v, dst_u, dst_v);
        (res_u - t.u, res_v - t.v)
    }

    #[inline]
    fn eval_bloat(&self, g: &DabGeometry, s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
        // 1:1 LiquifyRunWarp.frag:119 — sample toward center to bloat smoothly outward.
        let scale = (1.0 - t.density * s.bloat * t.freeze_w * t.edge_w).max(0.05);
        let (cu, cv) = (g.cx / g.mesh_w, g.cy / g.mesh_h);
        let dst_u = cu + (t.u - cu) * scale;
        let dst_v = cv + (t.v - cv) * scale;
        let (res_u, res_v) = self.compose_warp(t.u, t.v, t.src_u, t.src_v, dst_u, dst_v);
        (res_u - t.u, res_v - t.v)
    }

    /// Radius-scaled 5-tap Laplacian smooth matching the `<=256` multi-scale smooth pass.
    #[inline]
    fn eval_smooth(&self, x: usize, y: usize, s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
        let w = self.width as usize;
        let h = self.height as usize;
        let stride = s.smooth_stride;
        let read = |ox: isize, oy: isize| {
            let sx = (x as isize + ox).clamp(0, w as isize - 1) as usize;
            let sy = (y as isize + oy).clamp(0, h as isize - 1) as usize;
            let i = sy * w + sx;
            (self.dx[i], self.dy[i])
        };
        let c = read(0, 0);
        let l = read(-stride, 0);
        let r = read(stride, 0);
        let u = read(0, -stride);
        let d = read(0, stride);
        let avg_x = (c.0 + l.0 + r.0 + u.0 + d.0) * 0.2;
        let avg_y = (c.1 + l.1 + r.1 + u.1 + d.1) * 0.2;
        let alpha = (t.density * s.smooth * t.freeze_w * t.edge_w).clamp(0.0, 1.0);
        (c.0 + (avg_x - c.0) * alpha, c.1 + (avg_y - c.1) * alpha)
    }
}

#[inline]
fn eval_reconstruct(s: &DabStrengths, t: &TexelSample) -> (f32, f32) {
    let scale = (t.density * s.reconstruct * t.freeze_w).clamp(0.0, 1.0);
    let dst_u = t.src_u - (t.src_u - t.u) * scale;
    let dst_v = t.src_v - (t.src_v - t.v) * scale;
    (dst_u - t.u, dst_v - t.v)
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
