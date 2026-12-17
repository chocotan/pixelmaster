use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::{
    box_blur_gray_2d, dilate_blur_2d, luma, normalized_masked_blur_rgb, smoothstep,
};
use crate::retouch::features::{Context, Roi};
use crate::retouch::guards::{face_landmarks_in_roi, sunlit_cliff_keep, HeadFrame, HeadRollBelt};
use rayon::prelude::*;

#[cfg(test)]
mod scalar_reference;
#[cfg(test)]
mod tests;

/// 17-point lower jawline chain: left jaw angle -> chin tip (0) -> right jaw angle.
const JAW_CHAIN: [usize; 17] = [
    16, 2, 3, 4, 5, 6, 7, 8, 0, 24, 23, 22, 21, 20, 19, 18, 32,
];

struct HandCapsule {
    a: [f32; 2],
    b: [f32; 2],
    rad: f32,
}

struct JawSubmentalGeom {
    frame: HeadFrame,
    mouth_proj: f32,
    jaw_w: f32,
    pts: [[f32; 2]; 17],
    shifted: [[f32; 2]; 17],
    sigma: f32,
    inv_2sig2: f32,
    pad2: f32,
}

impl JawSubmentalGeom {
    fn from_landmarks(lm: &[[f32; 2]]) -> Option<Self> {
        if lm.len() != 106 {
            return None;
        }
        let nose = lm[80];
        let frame = HeadFrame::from_landmarks(lm, nose, lm[0])?;
        let mouth_mid = [(lm[52][0] + lm[61][0]) * 0.5, (lm[52][1] + lm[61][1]) * 0.5];
        let mouth_proj = frame.proj_v(mouth_mid).max(frame.inter_eye * 0.14);
        let jaw_w = (lm[32][0] - lm[16][0])
            .hypot(lm[32][1] - lm[16][1])
            .max(frame.inter_eye * 1.1);
        let off_down = jaw_w * 0.026;
        let sigma = (jaw_w * 0.032).max(2.5);
        let inv_2sig2 = 0.5 / (sigma * sigma);
        let pad = sigma * 3.2;
        let mut pts = [[0.0f32; 2]; 17];
        let mut shifted = [[0.0f32; 2]; 17];
        for (k, &idx) in JAW_CHAIN.iter().enumerate() {
            pts[k] = lm[idx];
            shifted[k] = [
                lm[idx][0] + frame.ey[0] * off_down,
                lm[idx][1] + frame.ey[1] * off_down,
            ];
        }
        Some(Self {
            frame,
            mouth_proj,
            jaw_w,
            pts,
            shifted,
            sigma,
            inv_2sig2,
            pad2: pad * pad,
        })
    }

    fn from_canvas(context: &Context, roi: Roi) -> Option<Self> {
        let face_id = context.analysis.slot_faces.get(roi.slot).copied().unwrap_or(-1);
        let fid = usize::try_from(face_id).ok()?;
        let face = context.analysis.context.faces.get(fid)?;
        if face.landmarks.len() != 106 {
            return None;
        }
        let mut pts = Vec::with_capacity(106);
        for &[sx, sy] in &face.landmarks {
            if !sx.is_finite() || !sy.is_finite() {
                return None;
            }
            let uv = context.source_to_output([sx as f64, sy as f64])?;
            pts.push([
                (uv[0] * context.canvas.0 as f64) as f32,
                (uv[1] * context.canvas.1 as f64) as f32,
            ]);
        }
        Self::from_landmarks(&pts)
    }

    /// Evaluate `(submental_fold_band, submental_yy_band, mandible_ribbon)` at `[px, py]`.
    #[inline]
    fn eval(&self, px: f32, py: f32) -> (f32, f32, f32) {
        let v = self.frame.proj_v([px, py]);
        if v < self.mouth_proj * 0.85 {
            return (0.0, 0.0, 0.0);
        }
        let u_abs = self.frame.proj_u([px, py]).abs();
        if u_abs > self.jaw_w * 0.78 {
            return (0.0, 0.0, 0.0);
        }
        let mut best_d2 = f32::INFINITY;
        let mut best_t = 0.0f32;
        let mut best_jaw = self.pts[8];
        for seg in 0..16 {
            let a = self.shifted[seg];
            let b = self.shifted[seg + 1];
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
                    self.pts[seg][0] + (self.pts[seg + 1][0] - self.pts[seg][0]) * u,
                    self.pts[seg][1] + (self.pts[seg + 1][1] - self.pts[seg][1]) * u,
                ];
            }
        }
        let dy_below =
            (px - best_jaw[0]) * self.frame.ey[0] + (py - best_jaw[1]) * self.frame.ey[1];
        let mouth_band = smoothstep(
            self.mouth_proj + self.frame.inter_eye * 0.05,
            self.mouth_proj + self.frame.inter_eye * 0.22,
            v,
        );
        let jaw_below_fold = smoothstep(-self.jaw_w * 0.015, self.jaw_w * 0.025, dy_below);
        let jaw_below_yy = smoothstep(-self.jaw_w * 0.004, self.jaw_w * 0.024, dy_below)
            * (1.0 - smoothstep(self.jaw_w * 0.036, self.jaw_w * 0.145, dy_below));
        let neck_fade = 1.0 - smoothstep(self.jaw_w * 0.34, self.jaw_w * 0.54, dy_below);
        let lat_fade = 1.0 - smoothstep(self.jaw_w * 0.54, self.jaw_w * 0.74, u_abs);

        let common = mouth_band * neck_fade * lat_fade;
        let fold_band = (common * jaw_below_fold).clamp(0.0, 1.0);
        let yy_band = (common * jaw_below_yy).clamp(0.0, 1.0);
        let ribbon = if best_d2 <= self.pad2 && yy_band > 1e-4 {
            let end_taper = (std::f32::consts::PI * best_t).sin().max(0.0).powf(0.85);
            ((-best_d2 * self.inv_2sig2).exp() * yy_band * end_taper).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (fold_band, yy_band, ribbon)
    }
}

fn hand_capsules(
    context: &Context,
    roi: Roi,
    to_coord: impl Fn([f64; 2]) -> Option<[f32; 2]>,
    ref_scale: f32,
) -> Vec<HandCapsule> {
    let face_id = context.analysis.slot_faces.get(roi.slot).copied().unwrap_or(-1);
    let Some(pose) = context.pose_for_slot(roi.slot, face_id) else {
        return Vec::new();
    };
    let kps = &pose.keypoints;
    let mut caps = Vec::new();
    for (el_i, wr_i) in [(7usize, 9usize), (8usize, 10usize)] {
        let wr = kps[wr_i];
        if wr[2] < 0.28 || !wr[0].is_finite() || !wr[1].is_finite() {
            continue;
        }
        let Some(wp) = to_coord([wr[0] as f64, wr[1] as f64]) else { continue; };
        let el = kps[el_i];
        if el[2] >= 0.25 && el[0].is_finite() && el[1].is_finite() {
            let Some(ep) = to_coord([el[0] as f64, el[1] as f64]) else { continue; };
            let (vx, vy) = (wp[0] - ep[0], wp[1] - ep[1]);
            let len = vx.hypot(vy).max(ref_scale * 0.35);
            caps.push(HandCapsule {
                a: [ep[0] + 0.35 * vx, ep[1] + 0.35 * vy],
                b: [wp[0] + 0.32 * vx, wp[1] + 0.32 * vy],
                rad: (len * 0.22).max(ref_scale * 0.14).max(6.0),
            });
        } else {
            caps.push(HandCapsule {
                a: wp,
                b: wp,
                rad: (ref_scale * 0.22).max(8.0),
            });
        }
    }
    caps
}

#[inline]
fn eval_hand_keep(caps: &[HandCapsule], px: f32, py: f32) -> f32 {
    let mut keep = 1.0f32;
    for cap in caps {
        let (vx, vy) = (cap.b[0] - cap.a[0], cap.b[1] - cap.a[1]);
        let l2 = vx * vx + vy * vy;
        let t = if l2 > 1e-4 {
            (((px - cap.a[0]) * vx + (py - cap.a[1]) * vy) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d = (px - (cap.a[0] + vx * t)).hypot(py - (cap.a[1] + vy * t));
        if d <= cap.rad * 0.78 {
            return 0.0;
        }
        if d < cap.rad * 1.35 {
            keep *= smoothstep(cap.rad * 0.78, cap.rad * 1.35, d);
        }
    }
    keep
}

#[inline]
fn eval_semantic_keep(context: &Context, gx: f64, gy: f64, slot: usize) -> (f32, f32, f32) {
    let clothes = context.mask(gx, gy, slot, 1);
    let mouth = context
        .mask(gx, gy, slot, 8)
        .max(context.mask(gx, gy, slot, 9))
        .max(context.mask(gx, gy, slot, 10))
        .max(context.mask(gx, gy, slot, 14));
    if clothes > 0.005 || mouth > 0.005 {
        return (0.0, clothes, mouth);
    }
    let skin = context.mask(gx, gy, slot, 2);
    if skin <= 0.0 {
        return (0.0, clothes, mouth);
    }
    let hair = context.mask(gx, gy, slot, 5);
    let mut other = 0.0f32;
    for s in 0..4 {
        if s != slot {
            other = other.max(context.mask(gx, gy, s, 0));
        }
    }
    let skin_keep = (skin / 0.25).clamp(0.0, 1.0);
    let hair_keep = 1.0 - smoothstep(0.15, 0.55, hair);
    let other_keep = 1.0 - smoothstep(0.05, 0.35, other);
    ((skin_keep * hair_keep * other_keep).clamp(0.0, 1.0), clothes, mouth)
}

/// Apply final target-resolution safety clamping `(1 - clothes_mask) * submental_skin_band * (1 - mouth_hand_mask)`
/// AFTER blur and upsampling to BOTH main `Sxb` delta and `sxb_yy` (`wocan_mask`) shadow mask.
/// Writes a per-pixel gate (`1.0` inside safe band, `0.0` outside) into `body_mask_out`.
pub(crate) fn apply_sxb_target_safety_gate(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    delta_roi: &mut [f32],
    mut wocan_mask_roi: Option<&mut [f32]>,
    body_mask_out: &mut [f32],
) {
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    if rw == 0 || rh == 0 {
        return;
    }
    let geom = JawSubmentalGeom::from_canvas(context, roi);
    let ref_scale = geom
        .as_ref()
        .map_or((rw.max(rh) as f32 * 0.5).max(32.0), |g| g.jaw_w);
    let hands = hand_capsules(
        context,
        roi,
        |src_xy| {
            let uv = context.source_to_output(src_xy)?;
            Some([
                (uv[0] * context.canvas.0 as f64) as f32,
                (uv[1] * context.canvas.1 as f64) as f32,
            ])
        },
        ref_scale,
    );
    let ox = (l + context.origin[0]) as f64;
    let oy = (t + context.origin[1]) as f64;
    let slot = roi.slot;

    let apply_row = |ly: usize,
                     d_row: &mut [f32],
                     mut w_row: Option<&mut [f32]>,
                     b_row: &mut [f32]| {
        let gy = oy + ly as f64;
        let py_f = gy as f32 + 0.5;
        for lx in 0..rw {
            let d = lx * 3;
            let has_delta = d_row[d] != 0.0 || d_row[d + 1] != 0.0 || d_row[d + 2] != 0.0;
            let has_wocan = w_row.as_ref().is_some_and(|w| w[lx] > 0.0);
            if !has_delta && !has_wocan {
                b_row[lx] = 0.0;
                continue;
            }
            let gx = ox + lx as f64;
            let (sem_keep, _, _) = eval_semantic_keep(context, gx, gy, slot);
            if sem_keep <= 1e-4 {
                d_row[d] = 0.0;
                d_row[d + 1] = 0.0;
                d_row[d + 2] = 0.0;
                if let Some(w) = w_row.as_deref_mut() {
                    w[lx] = 0.0;
                }
                b_row[lx] = 0.0;
                continue;
            }
            let px_f = gx as f32 + 0.5;
            let hand_keep = eval_hand_keep(&hands, px_f, py_f);
            let (band_fold, band_yy) = if let Some(ref g) = geom {
                let (bf, by, _) = g.eval(px_f, py_f);
                (bf, by)
            } else {
                (1.0, 1.0)
            };
            let delta_gate = (sem_keep * hand_keep * band_fold).clamp(0.0, 1.0);
            let yy_gate = (sem_keep * hand_keep * band_yy).clamp(0.0, 1.0);
            if delta_gate <= 1e-4 {
                d_row[d] = 0.0;
                d_row[d + 1] = 0.0;
                d_row[d + 2] = 0.0;
            } else if delta_gate < 1.0 {
                d_row[d] *= delta_gate;
                d_row[d + 1] *= delta_gate;
                d_row[d + 2] *= delta_gate;
            }
            if let Some(w) = w_row.as_deref_mut() {
                if yy_gate <= 1e-4 {
                    w[lx] = 0.0;
                } else {
                    w[lx] = (w[lx] * yy_gate).clamp(0.0, 1.0);
                }
            }
            b_row[lx] = if delta_gate > 1e-4 || yy_gate > 1e-4 {
                1.0
            } else {
                0.0
            };
        }
    };

    if let Some(wm) = wocan_mask_roi.as_deref_mut() {
        delta_roi
            .par_chunks_exact_mut(rw * 3)
            .zip(wm.par_chunks_exact_mut(rw))
            .zip(body_mask_out.par_chunks_exact_mut(rw))
            .enumerate()
            .for_each(|(ly, ((d_row, w_row), b_row))| {
                apply_row(ly, d_row, Some(w_row), b_row);
            });
    } else {
        delta_roi
            .par_chunks_exact_mut(rw * 3)
            .zip(body_mask_out.par_chunks_exact_mut(rw))
            .enumerate()
            .for_each(|(ly, (d_row, b_row))| {
                apply_row(ly, d_row, None, b_row);
            });
    }
}

fn prepare_submental_semantics(
    ctx: &RefineCtx<'_>,
    sem_keep: &mut [f32],
    clothes_raw: &mut [f32],
    mouth_raw: &mut [f32],
) {
    let edge = ctx.edge;
    if edge == 0 {
        return;
    }
    let [l, t, r, b] = ctx.rect;
    let rw = (r.saturating_sub(l)).max(1) as f64;
    let rh = (b.saturating_sub(t)).max(1) as f64;
    let ox = (l + ctx.context.origin[0]) as f64;
    let oy = (t + ctx.context.origin[1]) as f64;
    let edge_f = edge as f64;
    sem_keep
        .par_chunks_exact_mut(edge)
        .zip(clothes_raw.par_chunks_exact_mut(edge))
        .zip(mouth_raw.par_chunks_exact_mut(edge))
        .enumerate()
        .for_each(|(y, ((sem_row, clothes_row), mouth_row))| {
            let gy = oy + (y as f64 + 0.5) * rh / edge_f - 0.5;
            for x in 0..edge {
                let gx = ox + (x as f64 + 0.5) * rw / edge_f - 0.5;
                let (sk, cl, mo) = eval_semantic_keep(ctx.context, gx, gy, ctx.roi.slot);
                sem_row[x] = sk;
                clothes_row[x] = cl;
                mouth_row[x] = mo;
            }
        });
}

fn prepare_submental_safety(
    ctx: &RefineCtx<'_>,
    sem_keep: &[f32],
    geom: &JawSubmentalGeom,
    hands: &[HandCapsule],
    fold_safety: &mut [f32],
    yy_safety: &mut [f32],
    skin_ref_w: &mut [f32],
    raw_yy: &mut [f32],
) {
    let edge = ctx.edge;
    if edge == 0 {
        return;
    }
    fold_safety
        .par_chunks_exact_mut(edge)
        .zip(yy_safety.par_chunks_exact_mut(edge))
        .zip(skin_ref_w.par_chunks_exact_mut(edge))
        .zip(raw_yy.par_chunks_exact_mut(edge))
        .enumerate()
        .for_each(|(y, (((fold_row, yy_row), skin_row), raw_row))| {
            let py = y as f32 + 0.5;
            let row = y * edge;
            for x in 0..edge {
                let i = row + x;
                let m = ctx.mask_px[i];
                let sk = sem_keep[i];
                if m <= 0.02 || sk <= 1e-4 {
                    continue;
                }
                let px = x as f32 + 0.5;
                let hk = eval_hand_keep(hands, px, py);
                if hk <= 1e-4 {
                    continue;
                }
                let clean = (sk * hk).clamp(0.0, 1.0);
                skin_row[x] = (m * clean).clamp(0.0, 1.0);
                let (bf, by, rib) = geom.eval(px, py);
                fold_row[x] = (bf * clean).clamp(0.0, 1.0);
                yy_row[x] = (by * clean).clamp(0.0, 1.0);
                if rib > 1e-4 && m > 0.05 {
                    raw_row[x] = (rib * m * clean).clamp(0.0, 1.0);
                }
            }
        });
}

/// Anatomical below-mouth belt + sculpted 17-point mandible jawline shadow mask (`StageId::Sxb`),
/// supplemented with detail-preserving local low-frequency submental fold luminance leveling and
/// strict `(1 - clothes) * submental_skin_band * (1 - mouth_hand)` safety clamping.
pub(super) struct DoubleChinRefiner;

impl DeltaRefiner for DoubleChinRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        let n = edge * edge;
        let input_px = ctx.input_px;
        let [l, t, r, b] = ctx.rect;
        let rw = (r.saturating_sub(l)).max(1) as f64;
        let rh = (b.saturating_sub(t)).max(1) as f64;
        let ox = (l + ctx.context.origin[0]) as f64;
        let oy = (t + ctx.context.origin[1]) as f64;
        let edge_f = edge as f64;

        let mut sem_keep = vec![0.0f32; n];
        let mut clothes_raw = vec![0.0f32; n];
        let mut mouth_raw = vec![0.0f32; n];
        prepare_submental_semantics(ctx, &mut sem_keep, &mut clothes_raw, &mut mouth_raw);
        let clothes_dil = dilate_blur_2d(&clothes_raw, edge, 3, 2);
        let mouth_dil = dilate_blur_2d(&mouth_raw, edge, 3, 2);
        for i in 0..n {
            if sem_keep[i] <= 0.0 {
                continue;
            }
            let cl_b = 1.0 - smoothstep(0.02, 0.30, clothes_dil[i]);
            let mo_b = 1.0 - smoothstep(0.02, 0.30, mouth_dil[i]);
            sem_keep[i] *= cl_b * mo_b;
        }

        let Some(lm) = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, edge) else {
            for i in 0..n {
                let keep = sem_keep[i];
                if keep < 1.0 {
                    let p = i * 3;
                    delta_512[p] *= keep;
                    delta_512[p + 1] *= keep;
                    delta_512[p + 2] *= keep;
                }
            }
            return None;
        };
        let Some(geom) = JawSubmentalGeom::from_landmarks(&lm) else {
            return None;
        };

        HeadRollBelt::KeepBelow {
            v_zero: 0.0,
            v_full: geom.mouth_proj,
        }
        .apply(&geom.frame, edge, delta_512);

        let hands = hand_capsules(
            ctx.context,
            ctx.roi,
            |src_xy| {
                let uv = ctx.context.source_to_output(src_xy)?;
                let gx = uv[0] * ctx.context.canvas.0 as f64;
                let gy = uv[1] * ctx.context.canvas.1 as f64;
                Some([
                    ((gx - ox) * edge_f / rw) as f32,
                    ((gy - oy) * edge_f / rh) as f32,
                ])
            },
            geom.jaw_w,
        );

        let mut fold_safety = vec![0.0f32; n];
        let mut yy_safety = vec![0.0f32; n];
        let mut skin_ref_w = vec![0.0f32; n];
        let mut raw_yy = vec![0.0f32; n];
        prepare_submental_safety(
            ctx,
            &sem_keep,
            &geom,
            &hands,
            &mut fold_safety,
            &mut yy_safety,
            &mut skin_ref_w,
            &mut raw_yy,
        );

        // Detail-preserving local low-frequency fold luminance leveling inside the verified
        // submental band, supplementing weak `sxb.onnx` output while keeping pore high-frequency detail.
        let mut cur_rgb = vec![0.0f32; n * 3];
        for i in 0..n {
            let p = i * 3;
            let fs = fold_safety[i];
            for c in 0..3 {
                cur_rgb[p + c] = (input_px[p + c] + delta_512[p + c] * fs).clamp(0.0, 1.0);
            }
        }
        let r_fine = (geom.jaw_w * 0.032).round().clamp(4.0, 12.0) as usize;
        let r_wide = (geom.jaw_w * 0.16).round().clamp(18.0, 48.0) as usize;
        let (fine_rgb, fine_den) = normalized_masked_blur_rgb(&cur_rgb, &skin_ref_w, edge, r_fine);
        let (wide_rgb, wide_den) = normalized_masked_blur_rgb(&cur_rgb, &skin_ref_w, edge, r_wide);

        for i in 0..n {
            let fs = fold_safety[i];
            let p = i * 3;
            if fs <= 1e-4 {
                delta_512[p] = 0.0;
                delta_512[p + 1] = 0.0;
                delta_512[p + 2] = 0.0;
                continue;
            }
            let mut r = cur_rgb[p];
            let mut g = cur_rgb[p + 1];
            let mut b = cur_rgb[p + 2];
            if fine_den[i] > 1e-4 && wide_den[i] > 1e-4 {
                let fine_y = luma(fine_rgb[p], fine_rgb[p + 1], fine_rgb[p + 2]).max(0.04);
                let (wr, wg, wb) = (wide_rgb[p], wide_rgb[p + 1], wide_rgb[p + 2]);
                let wide_y = luma(wr, wg, wb).max(0.04);
                let deficit = (wide_y - fine_y).max(0.0);
                if deficit > 1e-4 {
                    let cliff_keep = sunlit_cliff_keep(deficit, 0.28, 0.20);
                    let lift_y = (deficit * 0.72 * cliff_keep * fs).clamp(0.0, 0.22);
                    r = (r + lift_y * (wr / wide_y)).clamp(0.0, 1.0);
                    g = (g + lift_y * (wg / wide_y)).clamp(0.0, 1.0);
                    b = (b + lift_y * (wb / wide_y)).clamp(0.0, 1.0);
                }
            }
            delta_512[p] = (r - input_px[p]) * fs;
            delta_512[p + 1] = (g - input_px[p + 1]) * fs;
            delta_512[p + 2] = (b - input_px[p + 2]) * fs;
        }

        // Estimate clean neighboring neck skin reference luminance (excluding clothes/beard/highlights)
        // so dark submental folds never double-darken into a muddy gray ring.
        let mut neck_sum = 0.0f32;
        let mut neck_cnt = 0u32;
        for i in 0..n {
            if skin_ref_w[i] > 0.5 && yy_safety[i] > 0.25 {
                let p = i * 3;
                let y = luma(cur_rgb[p], cur_rgb[p + 1], cur_rgb[p + 2]);
                if y > 0.14 && y < 0.88 {
                    neck_sum += y;
                    neck_cnt += 1;
                }
            }
        }
        let neck_ref_y = if neck_cnt >= 16 {
            neck_sum / neck_cnt as f32
        } else {
            0.48
        };

        // Re-clamp blurred `wocan_512` strictly inside the submental safety band so blur never
        // leaks dark pixels onto white collars, clothes, mouth, hands, or upper jawline.
        let mut blurred = box_blur_gray_2d(&raw_yy, edge, 3);
        for i in 0..n {
            let p = i * 3;
            let px_y = luma(cur_rgb[p], cur_rgb[p + 1], cur_rgb[p + 2]);
            let headroom = smoothstep(0.14, 0.46, px_y)
                * (0.55 + 0.45 * smoothstep(neck_ref_y * 0.70, neck_ref_y * 1.05, px_y));
            let v = (blurred[i] * yy_safety[i] * headroom).clamp(0.0, 1.0);
            blurred[i] = if v < 1e-4 { 0.0 } else { v };
        }
        Some(blurred)
    }
}
