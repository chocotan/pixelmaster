//! Regularize just the FaceLift contribution along the jaw. A positive
//! Jacobian alone does not stop a contour from acquiring a cusp at a mask edge.
use super::{
    lm194, FaceProtection, Points194, RasterPass, SemanticWarpGuard, Slot, UvMeshField, UvRaster,
};
use crate::warp::dense::LiftLimits;
use rayon::prelude::*;

pub(super) struct LiftInput<'a> {
    pub(super) points: &'a Points194,
    pub(super) attenuation: f32,
    pub(super) requested_sweep: f32,
    pub(super) cheek_fraction: f32,
}

// Calibrated jaw projection. Radii are fractions of temple-to-temple
// width on the field grid. The clamp preserves a bilinear footprint on
// small portraits. Contact translation and contour gains are independent.
struct JawProjection;

enum RimFit {
    Initial,
    SmallFaceResidual,
}

impl JawProjection {
    const KERNEL_WIDTH_RATIO: f32 = 0.35;
    const BAND_WIDTH_RATIO: f32 = 0.17;
    const HALO_WIDTH_RATIO: f32 = 0.046;
    const MIN_HALO_GRID_PX: f32 = 1.5;
    const CONTACT_GAIN: f32 = 0.76;
    const RIM_GAIN: f32 = 0.76;
}

fn ease(t: f32) -> f32 {
    let u = t.clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

impl UvMeshField {
    pub(super) fn prepare_lift(
        &mut self,
        raster: UvRaster<'_>,
        slots: &[Slot],
        protection: Option<FaceProtection<'_>>,
        input: LiftInput<'_>,
    ) {
        if input.attenuation <= 1e-4 {
            return;
        }
        self.raster_group(raster, slots, RasterPass::RawLift, input.attenuation);
        if let Some(view) = protection {
            self.fair_lift(
                input.points,
                view,
                raster.grid_scale,
                input.requested_sweep * input.attenuation,
                input.cheek_fraction,
            );
        }
    }

    fn fair_lift(
        &mut self,
        points: &Points194,
        protection: FaceProtection<'_>,
        scale: (f32, f32),
        demand: f32,
        cheek_fraction: f32,
    ) {
        let jaw = &points[lm194::JAW];
        let FaceProtection {
            semantic: g,
            lift: limits,
        } = protection;
        let (sx, sy) = scale;
        let [cx, cy] = points[lm194::CHIN_TIP];
        let dx = jaw[32][0] - jaw[0][0];
        let dy = jaw[32][1] - jaw[0][1];
        let width = dx.hypot(dy);
        if !width.is_finite() || width <= f32::EPSILON {
            self.xy.fill(0.);
            return;
        }
        let (cos, sin) = (dx / width, dy / width);
        let grid = |p: [f32; 2]| [(p[0] + 0.5) * sx - 0.5, (p[1] + 0.5) * sy - 0.5];
        let [chin_x, chin_y] = grid([cx, cy]);
        let [mid_x, mid_y] = grid([jaw[0][0] + dx * 0.5, jaw[0][1] + dy * 0.5]);
        let face_width_grid_px = width * (sx + sy) * 0.5;

        // Read the existing UV correction at the displaced contour rather than
        // blurring pixels or fitting a new face. All offsets remain in source units.
        let mut knots = [[0.0f32; 4]; 33];
        for (k, &[x, y]) in jaw.iter().enumerate() {
            let (mut u, mut v) = (0., 0.);
            for _ in 0..5 {
                let (a, b) = self.eval(x - u, y - v, sx, sy);
                u += 0.62 * (a - u);
                v += 0.62 * (b - v);
            }
            let [gx, gy] = grid([x, y]);
            let s = (k.abs_diff(16) as f32) / 7.;
            knots[k] = [gx, gy, cos * u + sin * v, (cos * v - sin * u) * ease(s)];
        }
        // Respect independent side strengths. In particular avoid sharpening
        // the opposite jaw when a rigid object sits just below the chin.
        for i in 0..33 {
            let [x, y, _, _] = knots[32 - i];
            let contact = g.jaw_keep_at(x, y);
            let keep = 0.70 + 0.30 * contact;
            knots[i][2] *= keep;
            knots[i][3] *= keep;
        }
        // Compact radial interpolation from adjacent contour samples. Only
        // replace the narrow band around the jaw. Farther out retain the original
        // mesh falloff and in the interior keep the existing organ protection.
        let radius2 = (JawProjection::KERNEL_WIDTH_RATIO * face_width_grid_px).powi(2);
        // A fingertip resting on the cheek can move with it. Share one local
        // translation across the contact instead of clipping the jaw against
        // the hand mask or pulling the nail at different rates on each side.
        let contact = |side: &[[f32; 4]]| {
            let mut sum = [0.0; 3];
            for &[x, y, ..] in side {
                let strength = g.lift_contact_at(x, y);
                sum[0] += x * strength;
                sum[1] += y * strength;
                sum[2] += strength;
            }
            if sum[2] < 0.01 {
                return None;
            }
            let (cx, cy) = (sum[0] / sum[2], sum[1] / sum[2]);
            let mut offset = [0.; 3];
            for &[x, y, u, v] in &knots {
                let weight = (1. - ((x - cx).powi(2) + (y - cy).powi(2)) / radius2)
                    .max(0.)
                    .powi(4);
                offset[0] += u * weight;
                offset[1] += v * weight;
                offset[2] += weight;
            }
            if offset[2] < 1e-5 {
                return None;
            }
            Some((
                cx,
                cy,
                JawProjection::CONTACT_GAIN * offset[0] / offset[2],
                JawProjection::CONTACT_GAIN * offset[1] / offset[2],
                ease(sum[2]),
            ))
        };
        let contacts = [contact(&knots[2..15]), contact(&knots[18..31])];
        let (ox, oy, rw) = (self.ox, self.oy, self.rw);
        // The jaw interpolation extends outward into the hair. Give it an
        // explicit end at the subject boundary, independent of hair color.
        // Keeping the halo in face units avoids a fixed-width seam at zoom.
        let silhouette = image::GrayImage::from_fn(rw as u32, self.rh as u32, |x, y| {
            let fg = g.face_fg_at((ox + x as usize) as f32, (oy + y as usize) as f32);
            image::Luma([u8::from(fg > 0.5) * 255])
        });
        let distance2 = crate::geometry::edt_sq_2d(&silhouette);
        let halo = (face_width_grid_px * JawProjection::HALO_WIDTH_RATIO)
            .max(JawProjection::MIN_HALO_GRID_PX);
        let band = JawProjection::BAND_WIDTH_RATIO * face_width_grid_px;
        self.xy
            .par_chunks_mut(rw * 2)
            .enumerate()
            .for_each(|(y, row)| {
                let py = (y + oy) as f32;
                // Only the narrow band can receive a new vector. In all other
                // rows the existing UV result only needs its semantic guard.
                let mut samples = [[0.; 4]; 33];
                let mut count = 0;
                let mut span = (f32::INFINITY, f32::NEG_INFINITY);
                for &[kx, ky, u, v] in &knots {
                    let dy2 = (py - ky).powi(2);
                    if dy2 < radius2 {
                        samples[count] = [kx, dy2, u, v];
                        count += 1;
                        if dy2 <= band * band {
                            span.0 = span.0.min(kx - band);
                            span.1 = span.1.max(kx + band);
                        }
                    }
                }
                for &(cx, cy, ..) in contacts.iter().flatten() {
                    if (py - cy).abs() <= 0.25 * face_width_grid_px {
                        span.0 = span.0.min(cx - 0.25 * face_width_grid_px);
                        span.1 = span.1.max(cx + 0.25 * face_width_grid_px);
                    }
                }
                for (x, pair) in row.chunks_exact_mut(2).enumerate() {
                    let px = (x + ox) as f32;
                    let in_band = px >= span.0 && px <= span.1;
                    let has_offset = pair[0] != 0. || pair[1] != 0.;
                    if !in_band && !has_offset {
                        continue;
                    }
                    // Let the jaw move freely between the temples. Fade out
                    // towards ears and the frame of glasses in face coordinates.
                    let lateral =
                        ((px - mid_x) * cos + (py - mid_y) * sin).abs() / face_width_grid_px;
                    let support = (1. - ease((lateral - 0.50) / 0.14))
                        * (1. - ease(distance2[y * rw + x].sqrt() / halo));
                    if support <= 0. || limits.is_some_and(|l| l.pinned([px, py])) {
                        pair.fill(0.);
                        continue;
                    }
                    if has_offset {
                        let target_allow = g.face_slim_at(px, py);
                        let tx = pair[0] * sx * target_allow;
                        let ty = pair[1] * sy * target_allow;
                        let source_path_keep = g
                            .face_slim_src_keep_at(px + tx, py + ty)
                            .min(g.face_slim_src_keep_at(px + tx * 0.5, py + ty * 0.5));
                        pair[0] *= target_allow * source_path_keep * support;
                        pair[1] *= target_allow * source_path_keep * support;
                    }
                    if !in_band {
                        continue;
                    }
                    let mut sum = 0.;
                    let (mut u, mut v) = (0., 0.);
                    let mut nearest = radius2;
                    for &[kx, dy2, a, b] in &samples[..count] {
                        let d2 = (px - kx).powi(2) + dy2;
                        if d2 < radius2 {
                            nearest = nearest.min(d2);
                            let weight = (1. - d2 / radius2).powi(4);
                            sum += weight;
                            u += a * weight;
                            v += b * weight;
                        }
                    }
                    let blend = 1. - ease((nearest.sqrt() / face_width_grid_px - 0.06) / 0.11);

                    // In face-local coordinates the center of the chin is not a
                    // lifting handle. Let the masseter carry most of the contraction.
                    let away =
                        ((px - chin_x) * cos + (py - chin_y) * sin).abs() / face_width_grid_px;
                    // The upper cheek should not be the only moving part of
                    // the lower face. Extend the horizontal contraction down
                    // the mandible while tapering the center lift separately.
                    let side = ease((away - 0.025) / 0.285);
                    let lift = ease((away - 0.032) / 0.265);
                    let protection = g.jaw_keep(x + ox, y + oy) * support;
                    if blend > 0. && sum > 0. {
                        let keep = protection * JawProjection::RIM_GAIN / sum;
                        u *= (0.15 + 0.85 * side) * keep;
                        v *= lift * keep;
                        pair[0] += blend * (cos * u - sin * v - pair[0]);
                        pair[1] += blend * (sin * u + cos * v - pair[1]);
                    }
                    for &(cx, cy, u, v, strength) in contacts.iter().flatten() {
                        let r2 = ((px - cx).powi(2) + (py - cy).powi(2))
                            / (face_width_grid_px * face_width_grid_px);
                        if r2 >= 0.27 * 0.27 {
                            continue;
                        }
                        // End contact translation before the chin: the fingertip
                        // follows the cheek, not the other way around.
                        let w = strength
                            * (1. - ease((r2.sqrt() - 0.09) / 0.16))
                            * ease((away - 0.115) / 0.095);
                        pair[0] += w * ((cos * u - sin * v) * protection - pair[0]);
                        pair[1] += w * ((sin * u + cos * v) * protection - pair[1]);
                    }
                }
            });

        self.fair_sampling(jaw, g, scale, width, RimFit::Initial);
        if let Some(limits) = limits {
            self.constrain_lift(limits, scale);
        }
        // Local triangle areas vary with facial proportions. Keep the scale
        // of the projected cheek sweep consistent in face coordinates. Use a
        // single factor for the whole contribution so the two sides retain
        // their relative strength and the contour remains continuous.
        let mut sweep = 0.0;
        let mut visible = 0.0;
        for i in 5..=11 {
            for [x, y] in [jaw[i], jaw[32 - i]] {
                let [gx, gy] = grid([x, y]);
                // An occluded landmark cannot vote for extra gain on the
                // visible cheek merely because the overlay is stationary.
                if limits.is_some_and(|l| l.pinned([gx, gy])) {
                    continue;
                }
                let (u, v) = self.eval(x, y, sx, sy);
                sweep += (cos * u + sin * v).abs();
                let edge = ((gx + 0.5) / self.fw as f32 - 0.5)
                    .abs()
                    .max(((gy + 0.5) / self.fh as f32 - 0.5).abs());
                visible += (2.49 - 4.98 * edge).clamp(0., 1.);
            }
        }
        let nominal = 0.0375 * width * demand * visible;
        if nominal > 0. && sweep > 0. {
            // Keep suppressed or occluded cheeks suppressed. Geometry
            // relaxation still has the final say about compression.
            let deviation = nominal / sweep - 1.;
            let adjust = deviation.clamp(-0.22, 0.30) * ease((deviation.abs() - 0.06) / 0.10);
            let support = if adjust > 0. {
                ease((cheek_fraction - 0.010) / 0.004)
            } else {
                1.
            };
            let gain = 1. + 0.85 * support * adjust * ease((sweep / nominal - 0.30) / 0.35);
            for value in &mut self.xy {
                *value *= gain;
            }
        }
        // On small faces a single field cell covers more than one landmark.
        // Re-evaluate the residual after projecting the neighbouring samples.
        if face_width_grid_px < 48. {
            self.fair_sampling(jaw, g, scale, width, RimFit::SmallFaceResidual);
        }
        if let Some(limits) = limits {
            self.constrain_lift(limits, scale);
        }
    }

    /// The rim fit and contact translation can create motion in cells with
    /// an initially empty UV vector. Check the completed lift contribution
    /// before other atlas operations write to the same buffer.
    fn constrain_lift(&mut self, limits: &LiftLimits, (sx, sy): (f32, f32)) {
        for (i, pair) in self.xy.chunks_exact_mut(2).enumerate() {
            if pair[0] == 0. && pair[1] == 0. {
                continue;
            }
            let x = (i % self.rw + self.ox) as f32;
            let y = (i / self.rw + self.oy) as f32;
            let keep = limits.limit([x, y], [pair[0] * sx, pair[1] * sy]);
            pair[0] *= keep;
            pair[1] *= keep;
        }
    }

    /// A sampled organ or silhouette can still cut through a smooth jaw
    /// vector. Regularize the *additional* direction change along the deformed
    /// jaw, preserving the original shape and stationary samples.
    fn fair_sampling(
        &mut self,
        jaw: &[[f32; 2]],
        guard: &SemanticWarpGuard,
        (sx, sy): (f32, f32),
        width: f32,
        fit: RimFit,
    ) {
        let mut offsets = [[0.; 2]; 33];
        let mut lengths = [0.; 32];
        for (i, &[x, y]) in jaw.iter().enumerate() {
            if i != 0 {
                lengths[i - 1] = (x - jaw[i - 1][0])
                    .hypot(y - jaw[i - 1][1])
                    .max(0.005 * width);
            }
            // Inverse sampling maps the displayed rim back to the source.
            // Iterate on the displayed point, not the original landmark.
            let mut p = [0.; 2];
            for _ in 0..8 {
                let (u, v) = self.eval(x + p[0], y + p[1], sx, sy);
                p[0] -= (p[0] + u) * 0.68;
                p[1] -= (p[1] + v) * 0.68;
            }
            offsets[i] = p;
        }
        let mut need = [0.0f32; 33];
        for i in 1..32 {
            let change = |k: usize| {
                (offsets[i + 1][k] - offsets[i][k]) / lengths[i]
                    - (offsets[i][k] - offsets[i - 1][k]) / lengths[i - 1]
            };
            let strength = ease((change(0).hypot(change(1)) - 0.095) / 0.14);
            for j in i.saturating_sub(2)..=(i + 2).min(32) {
                need[j] = need[j].max(strength * (1.0 - 0.25 * i.abs_diff(j) as f32));
            }
        }
        if !need.iter().any(|&v| v > 0.) {
            return;
        }
        const RELAX: f32 = 0.54;
        let fraction = |i: usize| lengths[i - 1] / (lengths[i - 1] + lengths[i]);
        let mut target = offsets;
        for _ in 0..4 {
            let prev = target;
            for i in 1..32 {
                if need[i] == 0. || offsets[i] == [0.; 2] {
                    continue;
                }
                let u = fraction(i);
                for k in 0..2 {
                    let mean = (1. - u) * prev[i - 1][k] + u * prev[i + 1][k];
                    target[i][k] += need[i] * RELAX * (mean - prev[i][k]);
                }
            }
        }
        // Project the corrections back onto just the local interpolation
        // footprint. Alternate traversal to avoid a left/right bias.
        let radius = (0.054 * width * (sx + sy) * 0.5).max(1.5);
        const SWEEPS: usize = 6;
        for pass in 0..SWEEPS {
            if matches!(fit, RimFit::SmallFaceResidual) && pass == SWEEPS - 2 {
                // A partly pinned bilinear footprint may never reach its target.
                // For the last sweep in each direction, send the unmet correction
                // to the neighbours with the opposite sign and the same weights
                // as the arc-length mean. This reduces the bend at a fixed rim
                // without unlocking a single cell or changing the cheek gain.
                let prev = target;
                for i in 1..32 {
                    if need[i] == 0. {
                        continue;
                    }
                    let t = fraction(i);
                    let [a, b] = prev[i];
                    let (u, v) = self.eval(jaw[i][0] + a, jaw[i][1] + b, sx, sy);
                    for (k, error) in [a + u, b + v].into_iter().enumerate() {
                        // A fully fixed sample skipped the mean fit above.
                        let residual = if offsets[i] == [0.; 2] {
                            need[i] * RELAX * ((1. - t) * prev[i - 1][k] + t * prev[i + 1][k])
                        } else {
                            error
                        };
                        target[i - 1][k] -= (1. - t) * residual;
                        target[i + 1][k] -= t * residual;
                    }
                }
            }
            for j in 1..32 {
                let i = if pass % 2 == 0 { j } else { 32 - j };
                if need[i] == 0. || offsets[i] == [0.; 2] {
                    continue;
                }
                let [a, b] = target[i];
                let (x, y) = (jaw[i][0] + a, jaw[i][1] + b);
                let (u, v) = self.eval(x, y, sx, sy);
                let col = (x + 0.5) * sx - 0.5;
                let row = (y + 0.5) * sy - 0.5;
                let x0 = ((col - radius) as usize).max(self.ox);
                let x1 = ((col + radius + 1.) as usize).min(self.ox + self.rw);
                let y0 = ((row - radius) as usize).max(self.oy);
                let y1 = ((row + radius + 1.) as usize).min(self.oy + self.rh);
                for y in y0..y1 {
                    for x in x0..x1 {
                        let r2 =
                            ((x as f32 - col).powi(2) + (y as f32 - row).powi(2)) / radius.powi(2);
                        let k = ((y - self.oy) * self.rw + x - self.ox) * 2;
                        if r2 >= 1. || (self.xy[k] == 0. && self.xy[k + 1] == 0.) {
                            continue;
                        }
                        let weight = 0.68 * (1. - r2).powi(2) * guard.jaw_keep(x, y);
                        self.xy[k] -= weight * (a + u);
                        self.xy[k + 1] -= weight * (b + v);
                    }
                }
            }
        }
    }
}
