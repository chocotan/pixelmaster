#[cfg(test)]
#[path = "face_undereye_tests.rs"]
mod tests;

use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::smoothstep;
use crate::retouch::guards::anatomy as lm_geom;
use crate::retouch::guards::{face_landmarks_in_roi, HeadFrame, HeadRollBelt};
use crate::retouch::registry::StageId;

struct UnderEyeZones {
    wocan: Vec<f32>,
    eyebag_gate: Vec<f32>,
    dark_circle_gate: Vec<f32>,
}

#[cfg(test)]
fn under_eye_zones(lm: &[[f32; 2]], edge: usize) -> UnderEyeZones {
    prepare_under_eye_zones(lm, edge, &[StageId::EyeBag, StageId::EyeDarkCircles])
}

/// Pretarsal protection is shared. Only allocate the below-lash corridors
/// consumed by this endpoint, with an empty plane for each unused gate.
fn prepare_under_eye_zones(lm: &[[f32; 2]], edge: usize, stages: &[StageId]) -> UnderEyeZones {
    let n = edge * edge;
    let mut wocan = vec![0.0f32; n];
    let plane = |id| {
        if stages.contains(&id) {
            vec![0.0f32; n]
        } else {
            Vec::new()
        }
    };
    let mut eyebag_gate = plane(StageId::EyeBag);
    let mut dark_circle_gate = plane(StageId::EyeDarkCircles);
    let pretarsal_only = eyebag_gate.is_empty() && dark_circle_gate.is_empty();

    let radix = lm_geom::nose_bridge_top(lm);
    let bridge_end = lm_geom::nose_subnasale(lm);
    let (lo, li, lt, lb) = (
        lm_geom::left_eye_outer(lm),
        lm_geom::left_eye_inner(lm),
        lm_geom::left_eye_top(lm),
        lm_geom::left_eye_bottom(lm),
    );
    let (ri, ro, rt, rb) = (
        lm_geom::right_eye_inner(lm),
        lm_geom::right_eye_outer(lm),
        lm_geom::right_eye_top(lm),
        lm_geom::right_eye_bottom(lm),
    );
    let eye_l_mid = [(lo[0] + li[0]) * 0.5, (lo[1] + li[1]) * 0.5];
    let eye_r_mid = [(ri[0] + ro[0]) * 0.5, (ri[1] + ro[1]) * 0.5];
    let ie = (eye_r_mid[0] - eye_l_mid[0])
        .hypot(eye_r_mid[1] - eye_l_mid[1])
        .max(12.0);
    let bdx = bridge_end[0] - radix[0];
    let bdy = bridge_end[1] - radix[1];
    let blen2 = (bdx * bdx + bdy * bdy).max(1.0);

    let eyes = [(lo, lb, li, lt, true), (ri, rb, ro, rt, false)];
    for (p_a, p_low, p_b, p_up, is_left) in eyes {
        let (p_left, p_right) = if p_a[0] <= p_b[0] {
            (p_a, p_b)
        } else {
            (p_b, p_a)
        };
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
        let d_scale = eye_w.max(ie * 0.42);
        let low_sag = ((p_low[0] - c_mid[0]) * ey[0] + (p_low[1] - c_mid[1]) * ey[1]).max(0.0);

        let pad = d_scale * 1.35;
        let x0_i = ((c_mid[0] - pad).floor() as isize).max(0);
        let x1_i = ((c_mid[0] + pad).ceil() as isize).min(edge as isize - 1);
        let y0_i = ((c_mid[1] - d_scale * 0.35).floor() as isize).max(0);
        let y1_i = ((c_mid[1] + d_scale * 1.40).ceil() as isize).min(edge as isize - 1);
        if x0_i > x1_i || y0_i > y1_i {
            continue;
        }
        let (x0, x1, y0, y1) = (x0_i as usize, x1_i as usize, y0_i as usize, y1_i as usize);

        for y in y0..=y1 {
            let row = y * edge;
            for x in x0..=x1 {
                let dx = x as f32 + 0.5 - c_mid[0];
                let dy = y as f32 + 0.5 - c_mid[1];
                let u = (dx * ex[0] + dy * ex[1]) / half_w;
                if u.abs() > 1.24 {
                    continue;
                }
                let v = dx * ey[0] + dy * ey[1];
                let y_lid = low_sag * (1.0 - (u * u).min(1.0));
                let d_rel = (v - y_lid) / d_scale;
                if d_rel <= 0.0 || d_rel > 1.05 {
                    continue;
                }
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
                if pretarsal_only {
                    continue;
                }
                let inner_side = if is_left { u } else { -u };
                let px = x as f32 + 0.5;
                let py = y as f32 + 0.5;
                let t_nose =
                    (((px - radix[0]) * bdx + (py - radix[1]) * bdy) / blen2).clamp(0.0, 1.0);
                let nose_dist =
                    (px - (radix[0] + bdx * t_nose)).hypot(py - (radix[1] + bdy * t_nose));
                let nose_guard = smoothstep(ie * 0.13, ie * 0.21, nose_dist);

                let corridor_gate =
                    |d0: f32, d1: f32, d2: f32, d3: f32, u_in: f32, u_out: f32| -> f32 {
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
                if let Some(value) = eyebag_gate.get_mut(row + x) {
                    let weight = corridor_gate(0.13, 0.24, 0.56, 0.78, 1.02, 1.15);
                    if weight > *value {
                        *value = weight;
                    }
                }
                if let Some(value) = dark_circle_gate.get_mut(row + x) {
                    let weight = corridor_gate(0.09, 0.19, 0.58, 0.82, 1.10, 1.18);
                    if weight > *value {
                        *value = weight;
                    }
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

        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, edge)?;
        if let Some(frame) =
            HeadFrame::from_landmarks(&lm, HeadFrame::eye_mid(&lm), lm_geom::nose_subnasale(&lm))
        {
            let brow_v = lm_geom::max_brow_v(&lm, &frame);
            let eye_v = 0.5
                * (frame.proj_v(lm_geom::left_eye_bottom(&lm))
                    + frame.proj_v(lm_geom::right_eye_bottom(&lm)));
            let band = (eye_v - brow_v).abs().max(12.0);
            let v_zero = brow_v;
            let v_full = brow_v + band * 0.65;
            if v_full > v_zero + 1.0 {
                HeadRollBelt::KeepBelow { v_zero, v_full }.apply(&frame, edge, delta_512);
            }
        }

        let zones = prepare_under_eye_zones(&lm, edge, &[ctx.stage]);
        let gate = match ctx.stage {
            StageId::EyeDarkCircles => Some(&zones.dark_circle_gate),
            StageId::EyeBag => Some(&zones.eyebag_gate),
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

        let w_scale = if ctx.stage == StageId::EyeDarkCircles {
            0.95f32
        } else {
            1.0f32
        };
        if (w_scale - 1.0).abs() > 1e-4 {
            Some(zones.wocan.into_iter().map(|v| v * w_scale).collect())
        } else {
            Some(zones.wocan)
        }
    }
}
