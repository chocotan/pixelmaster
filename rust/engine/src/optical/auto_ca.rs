//! Automatic lateral (transverse) chromatic aberration estimator for unprofiled RAWs.
//!
//! Samples 64×64 blocks across outer quadrants, detects neutral high-contrast edges
//! (rejecting clipped highlights and heavily saturated edges), estimates sub-pixel R/G and B/G
//! shifts projected onto the radial optical axis, and fits a regularized quadratic polynomial
//! `scale(r) = 1.0 + c1 * r^2 + c2 * r^4` for `OPTICAL_LUT_TAPS`.

use half::f16;
use pm_render_contract::OPTICAL_LUT_TAPS;

/// Estimated radial TCA polynomial output ready for optical LUT insertion.
#[derive(Clone, Debug, PartialEq)]
pub struct AutoTcaEstimate {
    pub tca_r_scale: [f64; OPTICAL_LUT_TAPS],
    pub tca_b_scale: [f64; OPTICAL_LUT_TAPS],
}

/// Estimate radial R/G and B/G chromatic magnification scales from `rgba_f16`.
/// Returns `None` if insufficient neutral radial edges exist or fitted shift is negligible.
pub fn estimate_auto_tca_curves(
    rgba_f16: &[u8],
    width: u32,
    height: u32,
    is_linear: bool,
    optical_center_px: [f64; 2],
    inv_r_px: f64,
    r_max: f64,
) -> Option<AutoTcaEstimate> {
    let (w, h) = (width as usize, height as usize);
    if w < 192 || h < 192 || rgba_f16.len() != w * h * 8 || !inv_r_px.is_finite() || inv_r_px <= 0.0 {
        return None;
    }

    // Stride large images down so 45-60MP frames finish in <12 ms while preserving sub-pixel shifts
    // scaled back to full pixel units.
    let stride = (w.max(h) / 1600).max(1);
    let sw = w / stride;
    let sh = h / stride;
    if sw < 128 || sh < 128 {
        return None;
    }

    let load_luma_ch = |sx: usize, sy: usize| -> [f32; 3] {
        let px = (sy * stride) * w + (sx * stride);
        let off = px * 8;
        let to_f = |i: usize| {
            let v = f16::from_le_bytes([rgba_f16[off + i * 2], rgba_f16[off + i * 2 + 1]]).to_f32();
            let v = if v.is_finite() { v.max(0.0) } else { 0.0 };
            if is_linear {
                v.sqrt()
            } else {
                v
            }
        };
        [to_f(0), to_f(1), to_f(2)]
    };

    const BLOCK: usize = 48;
    // Collect `(r^2, shift_ratio_r, shift_ratio_b, weight)` samples per outer block.
    let mut observations: Vec<(f64, f64, f64, f64)> = Vec::new();
    let cx = optical_center_px[0] / stride as f64;
    let cy = optical_center_px[1] / stride as f64;

    let grid_y = (sh.saturating_sub(8)) / BLOCK;
    let grid_x = (sw.saturating_sub(8)) / BLOCK;
    for by in 0..grid_y {
        let y0 = 4 + by * BLOCK;
        let y1 = (y0 + BLOCK).min(sh - 2);
        for bx in 0..grid_x {
            let x0 = 4 + bx * BLOCK;
            let x1 = (x0 + BLOCK).min(sw - 2);
            let mx = (x0 + x1) as f64 * 0.5;
            let my = (y0 + y1) as f64 * 0.5;
            let rx_full = (mx - cx) * stride as f64;
            let ry_full = (my - cy) * stride as f64;
            let r_px = rx_full.hypot(ry_full);
            let r_norm = r_px * inv_r_px;
            // Skip image center (< 0.25 normalized radius) where radial lever arm is tiny.
            if r_norm < 0.25 {
                continue;
            }
            let urx = rx_full / r_px;
            let ury = ry_full / r_px;

            // Lucas-Kanade 1D projection along radial unit vector `u = (urx, ury)`:
            // C(p + delta * u) ≈ C(p) + delta * (∇G · u), so `sum w * g_r * (C - G) / sum w * g_r^2`.
            let mut sum_gg = 0.0_f64;
            let mut sum_gr = 0.0_f64;
            let mut sum_gb = 0.0_f64;
            let mut edge_count = 0usize;

            for sy in (y0 + 1)..(y1 - 1) {
                for sx in (x0 + 1)..(x1 - 1) {
                    let c = load_luma_ch(sx, sy);
                    let max_c = c[0].max(c[1]).max(c[2]);
                    let min_c = c[0].min(c[1]).min(c[2]);
                    // Exclude dark noise floor and near-clipped highlights.
                    if max_c < 0.04 || max_c > 0.90 {
                        continue;
                    }
                    // Exclude strongly chromatic painted edges (we only want neutral contrast edges).
                    if (max_c - min_c) > 0.18 * (max_c + 0.05) {
                        continue;
                    }
                    let gx = (load_luma_ch(sx + 1, sy)[1] - load_luma_ch(sx - 1, sy)[1]) * 0.5;
                    let gy = (load_luma_ch(sx, sy + 1)[1] - load_luma_ch(sx, sy - 1)[1]) * 0.5;
                    let g_rad = gx as f64 * urx + gy as f64 * ury;
                    let g2 = g_rad * g_rad;
                    if g2 < 0.0008 {
                        continue;
                    }
                    edge_count += 1;
                    sum_gg += g2;
                    sum_gr += g_rad * (c[0] - c[1]) as f64;
                    sum_gb += g_rad * (c[2] - c[1]) as f64;
                }
            }

            if edge_count >= 16 && sum_gg > 0.02 {
                // `C(p) ≈ G(p + dr * u)` means pixel R shifted outward by `-dr` in backmap coords.
                let delta_r_px = (-sum_gr / sum_gg) * stride as f64;
                let delta_b_px = (-sum_gb / sum_gg) * stride as f64;
                // Only accept plausible optical TCA (< 4 px at edge).
                if delta_r_px.abs() < 4.5 && delta_b_px.abs() < 4.5 {
                    let ratio_r = delta_r_px / r_px;
                    let ratio_b = delta_b_px / r_px;
                    let weight = sum_gg.min(4.0);
                    observations.push((r_norm * r_norm, ratio_r, ratio_b, weight));
                }
            }
        }
    }

    if observations.len() < 8 {
        return None;
    }

    let fit_poly = |extract: fn(&(f64, f64, f64, f64)) -> f64| -> (f64, f64) {
        // Weighted ridge regression: y ≈ c1 * r^2 + c2 * r^4
        let reg = 1e-4_f64;
        let mut a00 = reg;
        let mut a01 = 0.0_f64;
        let mut a11 = reg;
        let mut b0 = 0.0_f64;
        let mut b1 = 0.0_f64;
        for obs in &observations {
            let x0 = obs.0;
            let x1 = x0 * x0;
            let w = obs.3;
            let y = extract(obs);
            a00 += w * x0 * x0;
            a01 += w * x0 * x1;
            a11 += w * x1 * x1;
            b0 += w * x0 * y;
            b1 += w * x1 * y;
        }
        let det = a00 * a11 - a01 * a01;
        if det.abs() <= 1e-12 {
            return (0.0, 0.0);
        }
        let c1 = (b0 * a11 - b1 * a01) / det;
        let c2 = (a00 * b1 - a01 * b0) / det;
        (c1, c2)
    };

    let (cr1, cr2) = fit_poly(|o| o.1);
    let (cb1, cb2) = fit_poly(|o| o.2);

    let max_shift_r = (cr1 * r_max * r_max + cr2 * r_max.powi(4)).abs();
    let max_shift_b = (cb1 * r_max * r_max + cb2 * r_max.powi(4)).abs();
    // Ignore sub-noise estimates (< 0.02% magnification or suspiciously huge > 0.4%).
    if (max_shift_r < 2e-4 && max_shift_b < 2e-4) || max_shift_r > 4e-3 || max_shift_b > 4e-3 {
        return None;
    }

    let denom = (OPTICAL_LUT_TAPS - 1) as f64;
    let mut tca_r_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    let mut tca_b_scale = [1.0_f64; OPTICAL_LUT_TAPS];
    for i in 0..OPTICAL_LUT_TAPS {
        let r = (i as f64 / denom) * r_max;
        let r2 = r * r;
        let r4 = r2 * r2;
        tca_r_scale[i] = (1.0 + cr1 * r2 + cr2 * r4).clamp(0.996, 1.004);
        tca_b_scale[i] = (1.0 + cb1 * r2 + cb2 * r4).clamp(0.996, 1.004);
    }

    Some(AutoTcaEstimate {
        tca_r_scale,
        tca_b_scale,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_ca_recovers_synthetic_radial_red_and_blue_shifts() {
        let (w, h) = (320u32, 240u32);
        let cx = w as f64 * 0.5;
        let cy = h as f64 * 0.5;
        let half_diag = cx.hypot(cy);
        let inv_r = 1.0 / half_diag;
        let r_max = 1.02;

        // Ground-truth quadratic radial magnification offsets in pixels: R expanded by +0.18%, B shrunk by -0.15%.
        let true_cr = 0.0018;
        let true_cb = -0.0015;
        let pattern = |x: f64, y: f64| -> f32 {
            // Smooth concentric + radial neutral checkerboard blurred slightly so 1px gradient is well-behaved.
            let dx = x - cx;
            let dy = y - cy;
            let rad = dx.hypot(dy);
            let ring = (rad * 0.25).sin();
            let ang = (dx.atan2(dy) * 12.0).sin();
            (0.45 + 0.30 * ring * ang).clamp(0.05, 0.85) as f32
        };

        let mut rgba = vec![0u8; (w * h * 8) as usize];
        let one = f16::from_f32(1.0).to_le_bytes();
        for y in 0..h {
            for x in 0..w {
                let xf = x as f64;
                let yf = y as f64;
                let dx = xf - cx;
                let dy = yf - cy;
                let r2 = ((dx * dx + dy * dy) * inv_r * inv_r).min(1.5);
                let g = pattern(xf, yf);
                // Sample backmapped sensor coordinate: R shifted outward, B inward.
                let r = pattern(cx + dx * (1.0 - true_cr * r2), cy + dy * (1.0 - true_cr * r2));
                let b = pattern(cx + dx * (1.0 - true_cb * r2), cy + dy * (1.0 - true_cb * r2));
                let off = ((y * w + x) as usize) * 8;
                for (c, v) in [r, g, b].into_iter().enumerate() {
                    let bytes = f16::from_f32(v).to_le_bytes();
                    rgba[off + c * 2] = bytes[0];
                    rgba[off + c * 2 + 1] = bytes[1];
                }
                rgba[off + 6..off + 8].copy_from_slice(&one);
            }
        }

        let est = estimate_auto_tca_curves(&rgba, w, h, false, [cx, cy], inv_r, r_max)
            .expect("synthetic radial pattern must yield valid TCA curve");
        let tip_r = est.tca_r_scale[OPTICAL_LUT_TAPS - 1];
        let tip_b = est.tca_b_scale[OPTICAL_LUT_TAPS - 1];
        assert!(tip_r > 1.0005 && tip_r < 1.0035, "expected positive R scale, got {tip_r}");
        assert!(tip_b < 0.9995 && tip_b > 0.9965, "expected negative B scale, got {tip_b}");
    }
}
