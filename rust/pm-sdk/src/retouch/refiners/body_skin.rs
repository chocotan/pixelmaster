use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::{luma, normalized_masked_blur_rgb};
use crate::retouch::guards::{silhouette_interior_coverage, smooth_edge_keep, sunlit_cliff_keep};

/// Halo-free, edge-preserving high-low frequency body smoothing (`StageId::BodyHlSmooth`).
///
/// 1. Suppresses U-Net boundary ringing along skin-to-clothes/bg silhouettes and sunlit cliffs.
/// 2. Preserves the neural `body_hlsmooth.onnx` interior delta at full low-frequency dynamic range
///    (without tiny radius-3 `[min, max]` truncation) while clamping safely to avoid ringing.
/// 3. Combines with normalized-masked HLF low-frequency leveling (`r=4` vs `r=16`, zero clothes/bg
///    bleed) and subtle bilateral micro-smoothing so broad shoulder/chest blotches smooth cleanly.
pub(super) struct BodyHlSmoothRefiner;

impl DeltaRefiner for BodyHlSmoothRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        let input_px = ctx.input_px;
        let mask_px = ctx.mask_px;
        let n = edge * edge;

        let mut lum = vec![0.0f32; n];
        for i in 0..n {
            let p = i * 3;
            lum[i] = luma(input_px[p], input_px[p + 1], input_px[p + 2]);
        }
        let (skin_w, mask_cov) = silhouette_interior_coverage(mask_px, edge, 0.15, 3);

        // Pre-apply edge-guarded neural delta so masked HLF operates seamlessly with body_hlsmooth.onnx.
        let mut nn_rgb = vec![0.0f32; n * 3];
        let mut edge_keeps = vec![0.0f32; n];
        for i in 0..n {
            let p = i * 3;
            let ek = smooth_edge_keep(mask_cov[i], 0.45, 0.88);
            edge_keeps[i] = ek;
            let m = mask_px[i];
            let nn_w = 0.92 * ek * m;
            nn_rgb[p] = (input_px[p] + (delta_512[p] * nn_w).clamp(-0.18, 0.18)).clamp(0.0, 1.0);
            nn_rgb[p + 1] =
                (input_px[p + 1] + (delta_512[p + 1] * nn_w).clamp(-0.18, 0.18)).clamp(0.0, 1.0);
            nn_rgb[p + 2] =
                (input_px[p + 2] + (delta_512[p + 2] * nn_w).clamp(-0.18, 0.18)).clamp(0.0, 1.0);
        }

        // Normalized masked HLF decomposition (strictly interior skin — zero clothes/bg halo).
        let (low_rgb, low_den) = normalized_masked_blur_rgb(&nn_rgb, &skin_w, edge, 4);
        let (wide_rgb, wide_den) = normalized_masked_blur_rgb(&nn_rgb, &skin_w, edge, 16);

        let inv_2sig2 = 0.5f32 / (0.075f32 * 0.075f32);
        let mut out_delta = vec![0.0f32; n * 3];

        for y in 0..edge {
            let y0 = y.saturating_sub(3);
            let y1 = (y + 3).min(edge - 1);
            let row = y * edge;
            for x in 0..edge {
                let i = row + x;
                let m = mask_px[i];
                if m <= 0.10 {
                    continue;
                }
                let x0 = x.saturating_sub(3);
                let x1 = (x + 3).min(edge - 1);
                let p = i * 3;
                let (r0, g0, b0) = (input_px[p], input_px[p + 1], input_px[p + 2]);
                let (nr0, ng0, nb0) = (nn_rgb[p], nn_rgb[p + 1], nn_rgb[p + 2]);
                let y_c = lum[i];

                // Local edge-preserving bilateral smooth for fine skin noise/pores
                let (mut sr, mut sg, mut sb, mut sw) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                let (mut y_lo, mut y_hi) = (y_c, y_c);
                for ny in y0..=y1 {
                    let nrow = ny * edge;
                    let dy_s = (ny as isize - y as isize) as f32;
                    for nx in x0..=x1 {
                        let ni = nrow + nx;
                        let nm = mask_px[ni];
                        if nm <= 0.25 {
                            continue;
                        }
                        let np = ni * 3;
                        let ny_l = lum[ni];
                        let dx_s = (nx as isize - x as isize) as f32;
                        let d2_sp = dx_s * dx_s + dy_s * dy_s;
                        if d2_sp <= 9.5 {
                            y_lo = y_lo.min(ny_l);
                            y_hi = y_hi.max(ny_l);
                        }
                        let dl = ny_l - y_c;
                        let w = nm * (-dl * dl * inv_2sig2 - d2_sp * 0.055).exp();
                        sr += nn_rgb[np] * w;
                        sg += nn_rgb[np + 1] * w;
                        sb += nn_rgb[np + 2] * w;
                        sw += w;
                    }
                }
                let (br, bg, bb) = if sw > 1e-4 {
                    (sr / sw, sg / sw, sb / sw)
                } else {
                    (nr0, ng0, nb0)
                };

                let ek = edge_keeps[i];
                let cliff_keep = sunlit_cliff_keep((y_hi - y_lo).max(0.0), 0.14, 0.11);
                let bi_w = 0.58 * m * cliff_keep;

                // Wide low-frequency blotch/shadow leveling (edge-stopped across strong shadows)
                let (mut lf_r, mut lf_g, mut lf_b) = (0.0f32, 0.0f32, 0.0f32);
                if low_den[i] > 1e-4 && wide_den[i] > 1e-4 {
                    let (lr, lg, lb) = (low_rgb[p], low_rgb[p + 1], low_rgb[p + 2]);
                    let (wr, wg, wb) = (wide_rgb[p], wide_rgb[p + 1], wide_rgb[p + 2]);
                    let lf_stop =
                        sunlit_cliff_keep((luma(wr, wg, wb) - luma(lr, lg, lb)).abs(), 0.24, 0.18);
                    let lf_pull = 0.48 * m * ek * lf_stop;
                    lf_r = ((wr - lr) * lf_pull).clamp(-0.14, 0.14);
                    lf_g = ((wg - lg) * lf_pull).clamp(-0.14, 0.14);
                    lf_b = ((wb - lb) * lf_pull).clamp(-0.14, 0.14);
                }

                let fin_r = (nr0 + (br - nr0) * bi_w + lf_r).clamp(0.0, 1.0);
                let fin_g = (ng0 + (bg - ng0) * bi_w + lf_g).clamp(0.0, 1.0);
                let fin_b = (nb0 + (bb - nb0) * bi_w + lf_b).clamp(0.0, 1.0);
                out_delta[p] = (fin_r - r0).clamp(-0.22, 0.22);
                out_delta[p + 1] = (fin_g - g0).clamp(-0.22, 0.22);
                out_delta[p + 2] = (fin_b - b0).clamp(-0.22, 0.22);
            }
        }
        delta_512.copy_from_slice(&out_delta);
        None
    }
}

/// Halo-free low-frequency tonal leveling for body neutral gray (`StageId::BodyNeutralGray`):
/// uses normalized masked blur for BOTH `low` and `wide` so dark clothes/background outside
/// the skin mask never bleed into the skin edge to create a bright silhouette rim halo.
pub(super) struct BodyNeutralGrayRefiner;

impl DeltaRefiner for BodyNeutralGrayRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        let input_px = ctx.input_px;
        let mask_px = ctx.mask_px;
        let n = edge * edge;

        let (skin_w, mask_cov) = silhouette_interior_coverage(mask_px, edge, 0.15, 3);
        let mut cur_rgb = vec![0.0f32; n * 3];
        for i in 0..n {
            let p = i * 3;
            let edge_keep = smooth_edge_keep(mask_cov[i], 0.50, 0.90);
            cur_rgb[p] = (input_px[p] + delta_512[p] * edge_keep).clamp(0.0, 1.0);
            cur_rgb[p + 1] = (input_px[p + 1] + delta_512[p + 1] * edge_keep).clamp(0.0, 1.0);
            cur_rgb[p + 2] = (input_px[p + 2] + delta_512[p + 2] * edge_keep).clamp(0.0, 1.0);
        }
        let (low_rgb, low_den) = normalized_masked_blur_rgb(&cur_rgb, &skin_w, edge, 3);
        let (wide_rgb, wide_den) = normalized_masked_blur_rgb(&cur_rgb, &skin_w, edge, 16);

        for i in 0..n {
            let m = mask_px[i];
            let p = i * 3;
            if m <= 0.10 || low_den[i] <= 1e-4 || wide_den[i] <= 1e-4 {
                delta_512[p] = 0.0;
                delta_512[p + 1] = 0.0;
                delta_512[p + 2] = 0.0;
                continue;
            }
            let (lr, lg, lb) = (low_rgb[p], low_rgb[p + 1], low_rgb[p + 2]);
            let (wr, wg, wb) = (wide_rgb[p], wide_rgb[p + 1], wide_rgb[p + 2]);
            let edge_stop = sunlit_cliff_keep((luma(wr, wg, wb) - luma(lr, lg, lb)).abs(), 0.22, 0.18);
            let pull = 0.28 * m * edge_stop;
            let fin_r = (cur_rgb[p] + (wr - lr) * pull).clamp(0.0, 1.0);
            let fin_g = (cur_rgb[p + 1] + (wg - lg) * pull).clamp(0.0, 1.0);
            let fin_b = (cur_rgb[p + 2] + (wb - lb) * pull).clamp(0.0, 1.0);
            delta_512[p] = fin_r - input_px[p];
            delta_512[p + 1] = fin_g - input_px[p + 1];
            delta_512[p + 2] = fin_b - input_px[p + 2];
        }
        None
    }
}

/// Pose-anchored upper/lower garment split mask for `#84a` (`ClothesCoarse` / `ClothesDetail`):
/// returns `0.0` for upper clothing (above waistline) and `1.0` for lower clothing (below waistline),
/// smoothly feathered across the hip/waist transition so top and bottom wrinkle sliders work
/// independently in 1ms with zero extra ONNX inference.
pub(super) struct ClothesSplitRefiner;

impl DeltaRefiner for ClothesSplitRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, _delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        let [_l, t, _r, b] = ctx.rect;
        let rh = (b.saturating_sub(t)).max(1) as f64;
        let oy = (t + ctx.context.origin[1]) as f64;
        let edge_f = edge as f64;
        let slot = ctx.roi.slot;
        let face_id = ctx.context.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
        let pose = ctx
            .context
            .analysis
            .context
            .poses
            .iter()
            .find(|p| {
                (face_id >= 0 && p.face_index == Some(face_id as usize))
                    || p.person_id as usize == slot
            })
            .or_else(|| ctx.context.analysis.context.poses.first());

        let mut split_y = edge as f32 * 0.52;
        let mut half = (edge as f32 * 0.08).max(6.0);
        if let Some(p) = pose {
            let valid = |idx: usize| -> Option<[f64; 2]> {
                let k = p.keypoints[idx];
                (k[2] > 0.20 && k[0].is_finite() && k[1].is_finite())
                    .then_some([k[0] as f64, k[1] as f64])
            };
            let to_roi_y = |src_xy: [f64; 2]| -> f32 {
                let uv = ctx.context.crop.source_to_output(src_xy);
                let gy = uv[1] * ctx.context.canvas.1 as f64;
                ((gy - oy) * edge_f / rh) as f32
            };
            let sh_y = match (valid(5), valid(6)) {
                (Some(a), Some(b)) => Some(0.5 * (to_roi_y(a) + to_roi_y(b))),
                (Some(a), None) | (None, Some(a)) => Some(to_roi_y(a)),
                _ => None,
            };
            let hip_y = match (valid(11), valid(12)) {
                (Some(a), Some(b)) => Some(0.5 * (to_roi_y(a) + to_roi_y(b))),
                (Some(a), None) | (None, Some(a)) => Some(to_roi_y(a)),
                _ => None,
            };
            if let (Some(sy), Some(hy)) = (sh_y, hip_y) {
                let torso_h = (hy - sy).abs().max(edge as f32 * 0.12);
                split_y = hy - 0.14 * torso_h;
                half = (0.10 * torso_h).max(6.0);
            }
        }
        let mut mask = vec![0.0f32; edge * edge];
        let lo = split_y - half;
        let hi = split_y + half;
        for y in 0..edge {
            let w = crate::retouch::dsp::smoothstep(lo, hi, y as f32 + 0.5);
            let row = y * edge;
            for x in 0..edge {
                mask[row + x] = w;
            }
        }
        Some(mask)
    }
}
