use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::{box_blur_rgb_2d, luma, smoothstep};
use crate::retouch::features::{Context, Roi};
use crate::retouch::guards::anatomy::BOTH_BROW_LANDMARKS;
use crate::retouch::guards::face_landmarks_in_roi;
use crate::retouch::registry::StageId;

struct UnderEyeZones {
    wocan: Vec<f32>,
    eyebag: Vec<f32>,
    dark_circle: Vec<f32>,
    cheek_ref: Vec<f32>,
}

/// Build anatomically separated under-eye masks in ROI `edge x edge` coordinates:
/// - `wocan`: pretarsal roll directly beneath the lower lash line (`0.0..0.28 * eye_w`)
/// - `eyebag`: structural eye-bag / tear-trough fold below the pretarsal roll
/// - `dark_circle`: infraorbital vascular/pigment discoloration crescent
/// - `cheek_ref`: clean adjacent upper-cheek skin reference band
fn build_under_eye_zones(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Option<UnderEyeZones> {
    let lm = face_landmarks_in_roi(context, roi, rect, edge)?;
    let n = edge * edge;
    let mut wocan = vec![0.0f32; n];
    let mut eyebag = vec![0.0f32; n];
    let mut dark_circle = vec![0.0f32; n];
    let mut cheek_ref = vec![0.0f32; n];

    let eyes = [
        (lm[35], lm[33], lm[39], lm[40], true),
        (lm[89], lm[87], lm[93], lm[94], false),
    ];
    for (p_a, p_low, p_b, p_up, is_left) in eyes {
        let (p_left, p_right) = if p_a[0] <= p_b[0] { (p_a, p_b) } else { (p_b, p_a) };
        let vx = p_right[0] - p_left[0];
        let vy = p_right[1] - p_left[1];
        let eye_w = vx.hypot(vy);
        if !eye_w.is_finite() || eye_w < 8.0 {
            continue;
        }
        let ex = [vx / eye_w, vy / eye_w];
        let mut ey = [-ex[1], ex[0]];
        if (p_low[0] - p_up[0]) * ey[0] + (p_low[1] - p_up[1]) * ey[1] < 0.0 {
            ey = [-ey[0], -ey[1]];
        }
        let c_mid = [
            (p_left[0] + p_right[0]) * 0.5,
            (p_left[1] + p_right[1]) * 0.5,
        ];
        let half_w = eye_w * 0.5;
        let low_sag = ((p_low[0] - c_mid[0]) * ey[0] + (p_low[1] - c_mid[1]) * ey[1]).max(0.0);

        let pad = eye_w * 1.25;
        let x0 = ((c_mid[0] - pad).floor() as isize).max(0) as usize;
        let x1 = ((c_mid[0] + pad).ceil() as isize).min(edge as isize - 1) as usize;
        let y0 = ((c_mid[1] - eye_w * 0.3).floor() as isize).max(0) as usize;
        let y1 = ((c_mid[1] + eye_w * 1.35).ceil() as isize).min(edge as isize - 1) as usize;

        for y in y0..=y1 {
            let row = y * edge;
            for x in x0..=x1 {
                let dx = x as f32 + 0.5 - c_mid[0];
                let dy = y as f32 + 0.5 - c_mid[1];
                let u = (dx * ex[0] + dy * ex[1]) / half_w;
                if u.abs() > 1.20 {
                    continue;
                }
                let v = dx * ey[0] + dy * ey[1];
                let y_lid = low_sag * (1.0 - (u * u).min(1.0));
                let d_rel = (v - y_lid) / eye_w;
                if d_rel <= 0.0 || d_rel > 1.05 {
                    continue;
                }
                let inner_side = if is_left { u } else { -u };
                let u_env = |limit: f32| -> f32 {
                    let t = (1.0 - (u / limit).powi(2)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                };

                if u.abs() < 1.02 && d_rel < 0.45 {
                    let v_keep = if d_rel <= 0.28 {
                        1.0
                    } else {
                        smoothstep(0.44, 0.28, d_rel)
                    };
                    let u_keep = if u.abs() <= 0.72 {
                        1.0
                    } else {
                        smoothstep(1.02, 0.72, u.abs())
                    };
                    let w = (v_keep * u_keep).clamp(0.0, 1.0);
                    if w > wocan[row + x] {
                        wocan[row + x] = w;
                    }
                }
                if u.abs() < 1.12 && d_rel > 0.24 && d_rel < 0.78 {
                    let center_d = 0.46 - 0.04 * inner_side.clamp(-1.0, 1.0);
                    let g = (-((d_rel - center_d) / 0.145).powi(2)).exp();
                    let inner_boost = (1.0 + 0.15 * inner_side.clamp(-0.5, 1.0)).clamp(0.85, 1.15);
                    let w = (g * u_env(1.12) * inner_boost).clamp(0.0, 1.0);
                    if w > eyebag[row + x] {
                        eyebag[row + x] = w;
                    }
                }
                if u.abs() < 1.08 && d_rel > 0.03 && d_rel < 0.64 {
                    let center_d = 0.28 - 0.05 * inner_side.clamp(-1.0, 1.0);
                    let g = (-((d_rel - center_d) / 0.17).powi(2)).exp();
                    let inner_boost = (1.0 + 0.20 * inner_side.clamp(-0.5, 1.0)).clamp(0.85, 1.2);
                    let w = (g * u_env(1.08) * inner_boost).clamp(0.0, 1.0);
                    if w > dark_circle[row + x] {
                        dark_circle[row + x] = w;
                    }
                }
                if u.abs() < 0.85 && d_rel > 0.66 && d_rel < 0.98 {
                    let w = u_env(0.85);
                    if w > cheek_ref[row + x] {
                        cheek_ref[row + x] = w;
                    }
                }
            }
        }
    }
    Some(UnderEyeZones {
        wocan,
        eyebag,
        dark_circle,
        cheek_ref,
    })
}

/// Refiner for under-eye stages (`Hyq`, `Qyd`, `Qwc`): above-brow safety belt,
/// cheek-matched vascular neutralization (`Hyq`) / tear-trough lift (`Qyd`), and `wocan` protection.
pub(super) struct UnderEyeRefiner;

impl DeltaRefiner for UnderEyeRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        let input_px = ctx.input_px;
        let mask_px = ctx.mask_px;

        if let Some(lm) = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, edge) {
            let brow_y = BOTH_BROW_LANDMARKS
                .iter()
                .map(|&i| lm[i][1])
                .fold(f32::NEG_INFINITY, f32::max);
            let eye_y = 0.5 * (lm[33][1] + lm[87][1]);
            let band = (eye_y - brow_y).abs().max(12.0);
            let y_zero = brow_y;
            let y_full = brow_y + band * 0.65;
            if y_full > y_zero + 1.0 {
                for y in 0..edge {
                    let yf = y as f32 + 0.5;
                    if yf >= y_full {
                        break;
                    }
                    let keep = if yf <= y_zero {
                        0.0
                    } else {
                        smoothstep(y_zero, y_full, yf)
                    };
                    let row = y * edge * 3;
                    for x in 0..edge * 3 {
                        delta_512[row + x] *= keep;
                    }
                }
            }
        }

        let zones = build_under_eye_zones(ctx.context, ctx.roi, ctx.rect, edge)?;

        if matches!(ctx.stage, StageId::Hyq | StageId::Qyd) {
            let mut cur_rgb = vec![0.0f32; edge * edge * 3];
            for i in 0..cur_rgb.len() {
                cur_rgb[i] = (input_px[i] + delta_512[i]).clamp(0.0, 1.0);
            }
            let low_rgb = box_blur_rgb_2d(&cur_rgb, edge, 7);

            let (mut sum_r, mut sum_g, mut sum_b, mut sum_w) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for i in 0..edge * edge {
                let w = zones.cheek_ref[i] * mask_px[i];
                if w > 0.25 {
                    let wf = w as f64;
                    sum_r += low_rgb[i * 3] as f64 * wf;
                    sum_g += low_rgb[i * 3 + 1] as f64 * wf;
                    sum_b += low_rgb[i * 3 + 2] as f64 * wf;
                    sum_w += wf;
                }
            }
            if sum_w > 20.0 {
                let ref_r = (sum_r / sum_w) as f32;
                let ref_g = (sum_g / sum_w) as f32;
                let ref_b = (sum_b / sum_w) as f32;
                let ref_y = luma(ref_r, ref_g, ref_b).max(0.08);
                let (ref_rn, ref_gn, ref_bn) = (ref_r / ref_y, ref_g / ref_y, ref_b / ref_y);

                if ctx.stage == StageId::Hyq {
                    for i in 0..edge * edge {
                        let w = zones.dark_circle[i] * mask_px[i];
                        if w <= 1e-4 {
                            continue;
                        }
                        let (lr, lg, lb) = (low_rgb[i * 3], low_rgb[i * 3 + 1], low_rgb[i * 3 + 2]);
                        let ly = luma(lr, lg, lb).max(0.05);
                        let target_y = ly + (ref_y - ly).clamp(0.0, 0.20) * 0.20;
                        let blend = (w * 0.38).clamp(0.0, 0.45);
                        let add_r = ((target_y * ref_rn).clamp(0.0, 1.0) - lr) * blend;
                        let add_g = ((target_y * ref_gn).clamp(0.0, 1.0) - lg) * blend;
                        let add_b = ((target_y * ref_bn).clamp(0.0, 1.0) - lb) * blend;
                        let p = i * 3;
                        delta_512[p] =
                            (input_px[p] + delta_512[p] + add_r).clamp(0.0, 1.0) - input_px[p];
                        delta_512[p + 1] = (input_px[p + 1] + delta_512[p + 1] + add_g)
                            .clamp(0.0, 1.0)
                            - input_px[p + 1];
                        delta_512[p + 2] = (input_px[p + 2] + delta_512[p + 2] + add_b)
                            .clamp(0.0, 1.0)
                            - input_px[p + 2];
                    }
                } else {
                    let wide_rgb = box_blur_rgb_2d(&cur_rgb, edge, 15);
                    for i in 0..edge * edge {
                        let w = zones.eyebag[i] * mask_px[i];
                        if w <= 1e-4 {
                            continue;
                        }
                        let (lr, lg, lb) = (low_rgb[i * 3], low_rgb[i * 3 + 1], low_rgb[i * 3 + 2]);
                        let ly = luma(lr, lg, lb).max(0.05);
                        let (wr, wg, wb) =
                            (wide_rgb[i * 3], wide_rgb[i * 3 + 1], wide_rgb[i * 3 + 2]);
                        let flat_w = (w * 0.35).clamp(0.0, 0.45);
                        let shadow_lift = (ref_y - ly).clamp(0.0, 0.20) * 0.30 * w;
                        let add_r = (wr - lr) * flat_w + shadow_lift * ref_rn;
                        let add_g = (wg - lg) * flat_w + shadow_lift * ref_gn;
                        let add_b = (wb - lb) * flat_w + shadow_lift * ref_bn;
                        let p = i * 3;
                        delta_512[p] =
                            (input_px[p] + delta_512[p] + add_r).clamp(0.0, 1.0) - input_px[p];
                        delta_512[p + 1] = (input_px[p + 1] + delta_512[p + 1] + add_g)
                            .clamp(0.0, 1.0)
                            - input_px[p + 1];
                        delta_512[p + 2] = (input_px[p + 2] + delta_512[p + 2] + add_b)
                            .clamp(0.0, 1.0)
                            - input_px[p + 2];
                    }
                }
            }
        }

        let w_scale = if ctx.stage == StageId::Hyq { 0.55f32 } else { 1.0f32 };
        if (w_scale - 1.0).abs() > 1e-4 {
            Some(zones.wocan.into_iter().map(|v| v * w_scale).collect())
        } else {
            Some(zones.wocan)
        }
    }
}
