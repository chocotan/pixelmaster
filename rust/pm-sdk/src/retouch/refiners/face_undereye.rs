#[cfg(test)]
#[path = "face_undereye_tests.rs"]
mod tests;

use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::smoothstep;
use crate::retouch::features::{Context, Roi};
use crate::retouch::guards::anatomy::BOTH_BROW_LANDMARKS;
use crate::retouch::guards::face_landmarks_in_roi;
use crate::retouch::registry::StageId;

struct UnderEyeZones {
    wocan: Vec<f32>,
    eyebag_gate: Vec<f32>,
    dark_circle_gate: Vec<f32>,
}

/// Existing below-lash safety corridors and independent pretarsal protection in ROI pixels.
fn build_under_eye_zones(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Option<UnderEyeZones> {
    let lm = face_landmarks_in_roi(context, roi, rect, edge)?;
    Some(under_eye_zones(&lm, edge))
}

fn under_eye_zones(lm: &[[f32; 2]], edge: usize) -> UnderEyeZones {
    let n = edge * edge;
    let mut wocan = vec![0.0f32; n];
    let mut eyebag_gate = vec![0.0f32; n];
    let mut dark_circle_gate = vec![0.0f32; n];

    let radix = lm[72];
    let bridge_end = lm[80];
    let eye_l_mid = [(lm[35][0] + lm[39][0]) * 0.5, (lm[35][1] + lm[39][1]) * 0.5];
    let eye_r_mid = [(lm[89][0] + lm[93][0]) * 0.5, (lm[89][1] + lm[93][1]) * 0.5];
    let ie = (eye_r_mid[0] - eye_l_mid[0])
        .hypot(eye_r_mid[1] - eye_l_mid[1])
        .max(12.0);
    let bdx = bridge_end[0] - radix[0];
    let bdy = bridge_end[1] - radix[1];
    let blen2 = (bdx * bdx + bdy * bdy).max(1.0);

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

                if u.abs() < 1.02 && d_rel < 0.45 {
                    let v_keep = if d_rel <= 0.28 {
                        1.0
                    } else {
                        1.0 - smoothstep(0.28, 0.44, d_rel)
                    };
                    let u_keep = if u.abs() <= 0.72 {
                        1.0
                    } else {
                        1.0 - smoothstep(0.72, 1.02, u.abs())
                    };
                    let w = (v_keep * u_keep).clamp(0.0, 1.0);
                    if w > wocan[row + x] {
                        wocan[row + x] = w;
                    }
                }
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let t_nose = (((px - radix[0]) * bdx + (py - radix[1]) * bdy) / blen2).clamp(0.0, 1.0);
                let nose_dist = (px - (radix[0] + bdx * t_nose)).hypot(py - (radix[1] + bdy * t_nose));
                let nose_guard = smoothstep(ie * 0.13, ie * 0.21, nose_dist);

                let corridor_gate = |d0: f32, d1: f32, d2: f32, d3: f32, u_in: f32, u_out: f32| -> f32 {
                    if u.abs() >= u_out.max(u_in) || d_rel <= d0 || d_rel >= d3 {
                        return 0.0;
                    }
                    let top_fade = smoothstep(d0, d1, d_rel);
                    let bot_fade = 1.0 - smoothstep(d2, d3, d_rel);
                    let lat_fade = if inner_side > 0.0 {
                        1.0 - smoothstep(u_in - 0.30, u_in, inner_side)
                    } else {
                        1.0 - smoothstep(u_out - 0.31, u_out, -inner_side)
                    };
                    (top_fade * bot_fade * lat_fade * nose_guard).clamp(0.0, 1.0)
                };
                let eb_gw = corridor_gate(0.13, 0.24, 0.56, 0.78, 1.02, 1.15);
                if eb_gw > eyebag_gate[row + x] {
                    eyebag_gate[row + x] = eb_gw;
                }
                let dc_gw = corridor_gate(0.09, 0.19, 0.52, 0.74, 1.00, 1.12);
                if dc_gw > dark_circle_gate[row + x] {
                    dark_circle_gate[row + x] = dc_gw;
                }
            }
        }
    }
    UnderEyeZones {
        wocan,
        eyebag_gate,
        dark_circle_gate,
    }
}

/// Preserve trained RGB endpoint deltas, applying only anatomical safety and wocan protection.
pub(super) struct UnderEyeRefiner;

impl DeltaRefiner for UnderEyeRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;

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
        let gate = match ctx.stage {
            StageId::Hyq => Some(&zones.dark_circle_gate),
            StageId::Qyd => Some(&zones.eyebag_gate),
            _ => None,
        };
        if let Some(gate) = gate {
            for (i, &g) in gate.iter().enumerate() {
                let rgb = &mut delta_512[i * 3..i * 3 + 3];
                if g == 0.0 || ctx.mask_px[i] == 0.0 {
                    rgb.fill(0.0);
                } else if g < 1.0 {
                    for d in rgb {
                        *d *= g;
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
