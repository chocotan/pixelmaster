//! Sensor detail recovered from the unmasked surroundings of a deep prediction.
use crate::geometry::edt_sq_2d;
use image::{GrayImage, RgbImage};

/// Match surrounding ISO luma micro-grain on Deep LaMa predictions using real 16×16
/// structure-tensor filtered patches harvested from the unmasked 96px ring (avoiding hair/edges)
/// with linearized-sRGB shot-noise scaling clamped to `[0.5, 1.6]`. Falls back to calibrated
/// pseudo-grain when no flat 16×16 patch exists. Skips smooth bokeh/flat zones.
pub(super) fn apply_adaptive_luma_grain(
    original: &RgbImage,
    prediction: &mut RgbImage,
    core_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
) {
    let (w, h) = original.dimensions();
    if w < 8 || h < 8 {
        return;
    }
    let dist_sq = edt_sq_2d(core_mask);
    let wu = w as usize;
    let ring_lo = 4.0f32; // 2px outside mask
    let ring_hi = 196.0f32; // 14px outside mask
    let luma = |img: &RgbImage, x: u32, y: u32| -> f32 {
        let p = img.get_pixel(x, y).0;
        0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
    };
    let mut src_var = 0.0f64;
    let mut pred_var = 0.0f64;
    let mut cnt = 0u64;
    for y in 1..(h - 1) {
        let row = y as usize * wu;
        for x in 1..(w - 1) {
            let d2 = dist_sq[row + x as usize];
            if !(ring_lo..=ring_hi).contains(&d2) {
                continue;
            }
            if protect_mask.is_some_and(|pm| pm.get_pixel(x, y)[0] > 127) {
                continue;
            }
            let c = luma(original, x, y);
            let avg = 0.25
                * (luma(original, x - 1, y)
                    + luma(original, x + 1, y)
                    + luma(original, x, y - 1)
                    + luma(original, x, y + 1));
            let d = c - avg;
            // Ignore strong structural edges (> 14 luma units) so only sensor noise is measured
            if d.abs() > 14.0 {
                continue;
            }
            src_var += (d * d) as f64;
            let pc = luma(prediction, x, y);
            let pavg = 0.25
                * (luma(prediction, x - 1, y)
                    + luma(prediction, x + 1, y)
                    + luma(prediction, x, y - 1)
                    + luma(prediction, x, y + 1));
            let pd = pc - pavg;
            pred_var += (pd * pd) as f64;
            cnt += 1;
        }
    }
    if cnt < 24 {
        return;
    }
    let src_std = (src_var / cnt as f64).sqrt() as f32;
    let pred_std = (pred_var / cnt as f64).sqrt() as f32;
    let deficit = (src_std - pred_std).max(0.0);
    // Do not inject grain into clean/smooth studio or bokeh backgrounds.
    if deficit < 0.45 {
        return;
    }

    let bank = extract_grain_bank_16x16(original, core_mask, protect_mask, &dist_sq, src_std);
    let to_linear_luma = |u8_luma: f32| -> f32 {
        let s = (u8_luma / 255.0).clamp(0.0, 1.0);
        if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };

    if !bank.is_empty() {
        let tile_n = bank.len();
        let gain_scale = (deficit / src_std.max(0.5)).clamp(0.35, 1.0);
        for y in 0..h {
            let row = y as usize * wu;
            for x in 0..w {
                if dist_sq[row + x as usize] > 0.0 {
                    continue;
                }
                if protect_mask.is_some_and(|pm| pm.get_pixel(x, y)[0] > 127) {
                    continue;
                }
                let bx = (x / 16) as usize;
                let by = (y / 16) as usize;
                let tile_idx = (bx.wrapping_mul(31) ^ by.wrapping_mul(97)) % tile_n;
                let (patch_mean_luma, patch) = &bank[tile_idx];
                let lx = (x % 16) as usize;
                let ly = (y % 16) as usize;
                let grain_val = patch[ly * 16 + lx];
                let p = prediction.get_pixel_mut(x, y);
                let pred_luma =
                    0.299 * p.0[0] as f32 + 0.587 * p.0[1] as f32 + 0.114 * p.0[2] as f32;
                let shot_ratio = (to_linear_luma(pred_luma)
                    / to_linear_luma(*patch_mean_luma).max(0.02))
                .sqrt()
                .clamp(0.5, 1.6);
                let delta = grain_val * shot_ratio * gain_scale;
                for c in 0..3 {
                    p.0[c] = (p.0[c] as f32 + delta).round().clamp(0.0, 255.0) as u8;
                }
            }
        }
        return;
    }

    let amp = (deficit * 0.85).min(4.2);
    for y in 0..h {
        let row = y as usize * wu;
        for x in 0..w {
            if dist_sq[row + x as usize] > 0.0 {
                continue;
            }
            if protect_mask.is_some_and(|pm| pm.get_pixel(x, y)[0] > 127) {
                continue;
            }
            let h1 = (x.wrapping_mul(374_761_393) ^ y.wrapping_mul(668_265_263))
                .wrapping_mul(1_274_126_177);
            let h2 = (x.wrapping_mul(2_246_822_519) ^ y.wrapping_mul(3_266_489_917))
                .wrapping_mul(668_265_263);
            let u1 = ((h1 ^ (h1 >> 16)) & 0xFFFF) as f32 / 65535.0;
            let u2 = ((h2 ^ (h2 >> 16)) & 0xFFFF) as f32 / 65535.0;
            let delta = (u1 - u2) * 1.6 * amp;
            let p = prediction.get_pixel_mut(x, y);
            p.0[0] = (p.0[0] as f32 + delta).round().clamp(0.0, 255.0) as u8;
            p.0[1] = (p.0[1] as f32 + delta).round().clamp(0.0, 255.0) as u8;
            p.0[2] = (p.0[2] as f32 + delta).round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Harvest clean 16×16 zero-mean sensor grain patches from the 96px ring outside `core_mask`.
/// Rejects blocks with clipped tones, structure-tensor coherence > 0.05 (hair/edges), or MAD outliers.
pub(super) fn extract_grain_bank_16x16(
    original: &RgbImage,
    core_mask: &GrayImage,
    protect_mask: Option<&GrayImage>,
    dist_sq: &[f32],
    ref_std: f32,
) -> Vec<(f32, [f32; 256])> {
    let (w, h) = original.dimensions();
    let (wu, hu) = (w as usize, h as usize);
    if w < 20 || h < 20 {
        return Vec::new();
    }
    let luma_at = |x: usize, y: usize| -> f32 {
        let p = original.get_pixel(x as u32, y as u32).0;
        0.299 * p[0] as f32 + 0.587 * p[1] as f32 + 0.114 * p[2] as f32
    };
    const MAX_RING_D2: f32 = 96.0 * 96.0;
    let mut candidates: Vec<(f32, f32, [f32; 256])> = Vec::new();
    for y0 in (2..=(hu - 18)).step_by(8) {
        for x0 in (2..=(wu - 18)).step_by(8) {
            let mut valid = true;
            let mut sum_luma = 0.0_f32;
            let mut block = [0.0_f32; 256];
            for dy in 0..16 {
                let py = y0 + dy;
                let row = py * wu;
                for dx in 0..16 {
                    let px = x0 + dx;
                    let d2 = dist_sq[row + px];
                    if d2 < 4.0 || d2 > MAX_RING_D2 {
                        valid = false;
                        break;
                    }
                    if core_mask.get_pixel(px as u32, py as u32)[0] > 0
                        || protect_mask.is_some_and(|pm| pm.get_pixel(px as u32, py as u32)[0] > 0)
                    {
                        valid = false;
                        break;
                    }
                    let l = luma_at(px, py);
                    if l < 8.0 || l > 235.0 {
                        valid = false;
                        break;
                    }
                    block[dy * 16 + dx] = l;
                    sum_luma += l;
                }
                if !valid {
                    break;
                }
            }
            if !valid {
                continue;
            }
            let mean_luma = sum_luma / 256.0;
            // Structure-tensor coherence test on interior 14x14 gradients to reject hair/edges.
            let mut jxx = 0.0_f64;
            let mut jyy = 0.0_f64;
            let mut jxy = 0.0_f64;
            for dy in 1..15 {
                for dx in 1..15 {
                    let gx = (block[dy * 16 + dx + 1] - block[dy * 16 + dx - 1]) as f64 * 0.5;
                    let gy = (block[(dy + 1) * 16 + dx] - block[(dy - 1) * 16 + dx]) as f64 * 0.5;
                    jxx += gx * gx;
                    jyy += gy * gy;
                    jxy += gx * gy;
                }
            }
            let trace = jxx + jyy;
            if trace > 1e-4 {
                let diff = jxx - jyy;
                let coherence = (diff * diff + 4.0 * jxy * jxy) / (trace * trace);
                if coherence > 0.05 {
                    continue;
                }
            }
            // Local 5x5 zero-mean residual isolates sensor grain without low-freq shading gradients.
            let mut residual = [0.0_f32; 256];
            let mut var = 0.0_f32;
            for dy in 0..16 {
                for dx in 0..16 {
                    let mut smooth = 0.0_f32;
                    let mut n = 0.0_f32;
                    for oy in -2_i32..=2 {
                        let sy = (dy as i32 + oy).clamp(0, 15) as usize;
                        for ox in -2_i32..=2 {
                            let sx = (dx as i32 + ox).clamp(0, 15) as usize;
                            smooth += block[sy * 16 + sx];
                            n += 1.0;
                        }
                    }
                    let r = block[dy * 16 + dx] - smooth / n;
                    residual[dy * 16 + dx] = r;
                    var += r * r;
                }
            }
            let block_std = (var / 256.0).sqrt();
            if block_std > 0.25 && block_std <= ref_std.max(1.5) * 2.5 {
                candidates.push((block_std, mean_luma, residual));
            }
            if candidates.len() >= 16 {
                break;
            }
        }
        if candidates.len() >= 16 {
            break;
        }
    }
    candidates
        .into_iter()
        .map(|(_, mean, res)| (mean, res))
        .collect()
}
