use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::{box_blur_gray_2d, smoothstep};
use crate::retouch::guards::{face_landmarks_in_roi, HeadFrame, HeadRollBelt};

/// Anatomical below-mouth belt + sculpted 17-point mandible jawline shadow mask (`StageId::Sxb`).
pub(super) struct DoubleChinRefiner;

impl DeltaRefiner for DoubleChinRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        let mask_px = ctx.mask_px;
        let lm = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, edge)?;
        let nose = lm[80];
        let frame = HeadFrame::from_landmarks(&lm, nose, lm[0])?;
        let mouth_mid = [(lm[52][0] + lm[61][0]) * 0.5, (lm[52][1] + lm[61][1]) * 0.5];
        let mouth_proj = frame.proj_v(mouth_mid).max(frame.inter_eye * 0.14);

        HeadRollBelt::KeepBelow {
            v_zero: 0.0,
            v_full: mouth_proj,
        }
        .apply(&frame, edge, delta_512);

        // 17-point lower jawline chain: left jaw angle -> chin tip (0) -> right jaw angle.
        const JAW_CHAIN: [usize; 17] = [
            16, 2, 3, 4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20, 19, 18, 32,
        ];
        let jaw_w = (lm[32][0] - lm[16][0])
            .hypot(lm[32][1] - lm[16][1])
            .max(frame.inter_eye * 1.1);
        let off_down = jaw_w * 0.055;
        let sigma = (jaw_w * 0.062).max(4.0);
        let inv_2sig2 = 0.5 / (sigma * sigma);
        let mut pts = [[0.0f32; 2]; 17];
        let mut shifted = [[0.0f32; 2]; 17];
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        for (k, &idx) in JAW_CHAIN.iter().enumerate() {
            pts[k] = lm[idx];
            shifted[k] = [
                lm[idx][0] + frame.ey[0] * off_down,
                lm[idx][1] + frame.ey[1] * off_down,
            ];
            min_x = min_x.min(shifted[k][0]);
            max_x = max_x.max(shifted[k][0]);
            min_y = min_y.min(shifted[k][1]);
            max_y = max_y.max(shifted[k][1]);
        }
        let pad = sigma * 3.2;
        let x0 = ((min_x - pad).floor() as isize).max(0) as usize;
        let x1 = ((max_x + pad).ceil() as isize).min(edge as isize - 1) as usize;
        let y0 = ((min_y - pad).floor() as isize).max(0) as usize;
        let y1 = ((max_y + pad).ceil() as isize).min(edge as isize - 1) as usize;
        let mut raw = vec![0.0f32; edge * edge];
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            let row = y * edge;
            for x in x0..=x1 {
                let m = mask_px[row + x];
                if m <= 0.05 {
                    continue;
                }
                let px = x as f32 + 0.5;
                if frame.proj_v([px, py]) < mouth_proj * 0.85 {
                    continue;
                }
                let mut best_d2 = f32::INFINITY;
                let mut best_t = 0.0f32;
                let mut best_jaw = pts[8];
                for seg in 0..16 {
                    let a = shifted[seg];
                    let b = shifted[seg + 1];
                    let (abx, aby) = (b[0] - a[0], b[1] - a[1]);
                    let ab2 = (abx * abx + aby * aby).max(1e-4);
                    let u = (((px - a[0]) * abx + (py - a[1]) * aby) / ab2).clamp(0.0, 1.0);
                    let qx = a[0] + abx * u;
                    let qy = a[1] + aby * u;
                    let d2 = (px - qx) * (px - qx) + (py - qy) * (py - qy);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_t = (seg as f32 + u) / 16.0;
                        best_jaw = [
                            pts[seg][0] + (pts[seg + 1][0] - pts[seg][0]) * u,
                            pts[seg][1] + (pts[seg + 1][1] - pts[seg][1]) * u,
                        ];
                    }
                }
                if best_d2 > pad * pad {
                    continue;
                }
                let dy_below =
                    (px - best_jaw[0]) * frame.ey[0] + (py - best_jaw[1]) * frame.ey[1];
                let below_gate = smoothstep(-jaw_w * 0.015, jaw_w * 0.030, dy_below);
                if below_gate <= 1e-4 {
                    continue;
                }
                let end_taper = (std::f32::consts::PI * best_t).sin().max(0.0).powf(0.65);
                let ribbon = (-best_d2 * inv_2sig2).exp();
                raw[row + x] = (ribbon * below_gate * end_taper * m).clamp(0.0, 1.0);
            }
        }
        Some(box_blur_gray_2d(&raw, edge, 3))
    }
}
