use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::{fill_smooth_ellipse, hsv_sat, luma, smoothstep};
use crate::retouch::guards::face_landmarks_in_roi;

/// Pure neural-output safety wrapper for facial shine removal (`StageId::Qyg`).
///
/// Relies entirely on the trained global-context de-oil network to locate genuine
/// specular glare (zero handcrafted luminance/contrast heuristics that could falsely
/// darken fair cheeks, chins, or skin between blush stripes), applying only four
/// deterministic guards:
/// 1. Strict `FaceSkin` semantic mask gating.
/// 2. Darkening-only unidirectional constraint (`dy <= 0`).
/// 3. Smooth sub-threshold noise-floor dead-zone (`1.5..4.6 / 255 -> 0`).
/// 4. Upper-eyelid eyeshadow (`lid_prot`) and high-saturation cheek blush protection.
pub(super) struct FaceDeoilRefiner;

impl DeltaRefiner for FaceDeoilRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        let input_px = ctx.input_px;
        let mask_px = ctx.mask_px;
        let n = edge * edge;

        let mut lid_prot = vec![0.0f32; n];
        if let Some(lm) = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, edge) {
            let pairs: [(&[usize], &[usize]); 2] = [
                (
                    &[35, 36, 37, 38, 39, 40, 41, 42],
                    &[43, 44, 45, 46, 47, 48, 49, 50, 51],
                ),
                (
                    &[89, 90, 91, 92, 93, 94, 95, 96],
                    &[97, 98, 99, 100, 101, 102, 103, 104, 105],
                ),
            ];
            for (eye_idx, brow_idx) in pairs {
                let (mut ex0, mut ex1, mut ey_top) =
                    (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY);
                for &i in eye_idx {
                    ex0 = ex0.min(lm[i][0]);
                    ex1 = ex1.max(lm[i][0]);
                    ey_top = ey_top.min(lm[i][1]);
                }
                let mut by_bot = f32::NEG_INFINITY;
                for &i in brow_idx {
                    by_bot = by_bot.max(lm[i][1]);
                }
                let eye_w = (ex1 - ex0).max(8.0);
                let cx = 0.5 * (ex0 + ex1);
                let cy = 0.5 * (ey_top + by_bot.min(ey_top));
                let rx = eye_w * 0.68;
                let ry = ((ey_top - by_bot).abs() * 0.65).max(eye_w * 0.24);
                fill_smooth_ellipse(&mut lid_prot, edge, cx, cy, rx, ry, 0.78);
            }
        }

        // Median skin saturation for high-saturation cheek blush / editorial makeup protection.
        let mut skin_sats = Vec::with_capacity(n / 4);
        for i in 0..n {
            if mask_px[i] > 0.45 && (i & 3) == 0 {
                let p = i * 3;
                skin_sats.push(hsv_sat(input_px[p], input_px[p + 1], input_px[p + 2]));
            }
        }
        let skin_med_sat = if skin_sats.len() >= 16 {
            skin_sats.sort_by(|a, b| a.total_cmp(b));
            skin_sats[skin_sats.len() / 2]
        } else {
            0.30
        };

        for i in 0..n {
            let p = i * 3;
            let m = mask_px[i];
            if m <= 0.05 {
                delta_512[p] = 0.0;
                delta_512[p + 1] = 0.0;
                delta_512[p + 2] = 0.0;
                continue;
            }
            let (dr, dg, db) = (delta_512[p], delta_512[p + 1], delta_512[p + 2]);
            let dy = -luma(dr, dg, db);
            if dy <= 1e-5 {
                delta_512[p] = 0.0;
                delta_512[p + 1] = 0.0;
                delta_512[p + 2] = 0.0;
                continue;
            }
            let w_dead = smoothstep(0.006, 0.018, dy);
            if w_dead <= 1e-4 {
                delta_512[p] = 0.0;
                delta_512[p + 1] = 0.0;
                delta_512[p + 2] = 0.0;
                continue;
            }
            let (r, g, b) = (input_px[p], input_px[p + 1], input_px[p + 2]);
            let sat = hsv_sat(r, g, b);
            let blush_k = 1.0 - smoothstep(skin_med_sat + 0.06, skin_med_sat + 0.16, sat);
            let w = (w_dead * blush_k * (1.0 - lid_prot[i]) * m).clamp(0.0, 1.0);
            delta_512[p] = (r + dr * w).clamp(0.0, 1.0) - r;
            delta_512[p + 1] = (g + dg * w).clamp(0.0, 1.0) - g;
            delta_512[p + 2] = (b + db * w).clamp(0.0, 1.0) - b;
        }
        None
    }
}
