//! Native upright lip-wrinkle removal (`lip_wrinkles.onnx`).
//!
//! LiplineV0 crop and residual with SDK semantic protection.
//! 1. Fits 194-point Umeyama similarity transform to the pinned `1152x1536` LiplineV0 template.
//! 2. Builds upright mouth crop (`H x 512`, `H = 384` if `mh * scale <= 384` else `512`) with
//!    a zero border, enforcing visibility (`<= 9` occluded among 12 mouth landmarks) and
//!    mouth-parse overlap (`>= 0.10`) gates.
//! 3. Runs `lip_wrinkles.onnx` (`t6 [1,3,H,512] -> t33 [1,4,H,512]`), decodes `rep = (ch0..2 + 1) * 127.5`
//!    and `m = (ch3 + 1) * 127.5`, gates by `min(m, fp_lip_dil4)` with strict `hair >= 0.25` and
//!    `3x3`-dilated `teeth >= 0.25` zeroing, applies `0.75` small-ROI attenuation when
//!    `max(rw, rh) < 300`, and inverse-warps the residual cleanly to the native mouth ROI.

use super::affine::Affine2x3;
use super::*;
use crate::masks::hlf::fill_polygon_u8;
use crate::retouch::dsp::morphology::{dilate_box_u8, erode_box_u8};
use anyhow::ensure;
use pm_ai::cw_v6::{self, CW_V6_H_SHORT, CW_V6_H_TALL, CW_V6_W};
use pm_render_contract::semantics::LocalToneSemantic as Sem;

mod projection;
mod source_mip;

const TEMPLATE_SHA: &str = "a70b1f67f9e89d48190644fe0b711c786e89fef56aa443caaba9b6ee371e978e";
const VIS_IDX: [usize; 12] = [73, 75, 77, 78, 79, 81, 83, 85, 87, 89, 91, 93];

fn morph_close_5x5_u8(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let d = dilate_box_u8(src, w, h, 2);
    erode_box_u8(&d, w, h, 2)
}

struct FaceCwV6 {
    rect: [u32; 4],
    role_scale: f32,
    roi_src: Vec<u8>,
    /// Native ROI full-strength (`degree=100`) float delta in u8 units (`3 * rw * rh`).
    delta_roi: Vec<f32>,
    out_roi: Vec<u8>,
}

pub(in crate::retouch) struct CwV6 {
    faces: Vec<FaceCwV6>,
    full: [u32; 2],
    source_mip_axes: Option<[bool; 2]>,
    applied_degree: Option<u32>,
}

impl CwV6 {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(cw_v6::is_installed)
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        self.full
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| (f.roi_src.len() + f.out_roi.len() + f.delta_roi.len() * 4) as u64)
            .sum()
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active_px = 0usize;
        let mut max_u8 = 0u8;
        for f in &self.faces {
            for d in f.delta_roi.chunks_exact(3) {
                let u = d[0].abs().max(d[1].abs()).max(d[2].abs()).round().min(255.0) as u8;
                if u >= 1 {
                    active_px += 1;
                    if u > max_u8 {
                        max_u8 = u;
                    }
                }
            }
        }
        (self.faces.len(), active_px, max_u8)
    }

    pub(in crate::retouch) fn detect<F>(
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: F,
        cancel: &CancellationToken,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        cancel.check()?;
        ensure!(
            full.0 > 0 && full.1 > 0 && ctx.canvas.0 > 0 && ctx.canvas.1 > 0,
            "CW v6 requires nonempty native and semantic canvases"
        );
        let tpl = affine::load_template(
            cw_v6::template_path(dir),
            TEMPLATE_SHA,
            "missing CW v6 LM194 template",
            "CW v6 requires pinned LiplineV0 194 template",
        )?;
        let orientation = ctx.orientation();
        // A reversed pixel centre maps to N-1-x, but a half-open ROI boundary
        // maps to N-x. Carry that one-pixel offset before clipping the bounds.
        let [edge_x, edge_y] = orientation.reversed_axes().map(i64::from);
        let sx = full.0 as f32 / ctx.analysis.source_width.max(1) as f32;
        let sy = full.1 as f32 / ctx.analysis.source_height.max(1) as f32;
        let sem_sx = ctx.canvas.0 as f64 / full.0 as f64;
        let sem_sy = ctx.canvas.1 as f64 / full.1 as f64;

        let mut faces = Vec::new();
        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, StageId::LipWrinkles);
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(lm194) = face.landmarks_194.as_deref().filter(|p| p.len() == 194) else {
                continue;
            };
            // Visibility gate (`cw_v6_pipeline.py:133-134`).
            if let Some(vis) = face.visibility_142.as_deref().filter(|v| v.len() >= 142) {
                let low_vis = VIS_IDX.iter().filter(|&&i| vis[i] < 0.9).count();
                if low_vis > 9 {
                    continue;
                }
            }
            let Some(slot) = ctx
                .slot_faces
                .iter()
                .take(ctx.slot_count())
                .position(|&idx| idx >= 0 && idx as usize == fi)
            else {
                continue;
            };

            let Ok(pts) = affine::projected_lm194(ctx, full, [sx, sy], lm194) else {
                continue;
            };
            if !pts.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }

            let Ok(fit) = affine::fit_horizontal(&pts, &tpl, orientation.mirrored(), "CW v6") else {
                continue;
            };
            let m_align = fit.into_affine();
            let Some(m_inv) = affine::inverse_lip_or_neck(m_align) else {
                continue;
            };

            // Canonical mouth bounding box (`cw_v6_pipeline.py:115-130`).
            let (mut x0, mut y0, mut x1, mut y1) =
                (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            let mut mouth_canon = [[0.0_f64; 2]; 22];
            for (k, &pt) in pts[73..95].iter().enumerate() {
                let p = m_align.apply(f64::from(pt[0]), f64::from(pt[1]));
                mouth_canon[k] = p;
                x0 = x0.min(p[0]);
                y0 = y0.min(p[1]);
                x1 = x1.max(p[0]);
                y1 = y1.max(p[1]);
            }
            let rw0 = (x1 - x0).max(1.0);
            let rh0 = (y1 - y0).max(1.0);
            x0 = (x0 - 0.1 * rw0).max(0.0);
            x1 = (x1 + 0.1 * rw0).min(1152.0);
            y0 = (y0 - 0.1 * rh0).max(0.0);
            y1 = (y1 + 0.1 * rh0).min(1536.0);
            let mw = (x1 - x0).max(1.0);
            let mh = (y1 - y0).max(1.0);
            let cx = x0 + 0.5 * mw;
            let cy = y0 + 0.5 * mh;
            let scale = 435.2 / mw.max(mh);
            let half = 256.0 / scale;

            let (mut s_x0, mut s_y0, mut s_x1, mut s_y1) =
                (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
            for (ccx, ccy) in [
                (cx - half, cy - half),
                (cx + half, cy - half),
                (cx + half, cy + half),
                (cx - half, cy + half),
            ] {
                let p = m_inv.apply(ccx, ccy);
                s_x0 = s_x0.min(p[0]);
                s_y0 = s_y0.min(p[1]);
                s_x1 = s_x1.max(p[0]);
                s_y1 = s_y1.max(p[1]);
            }
            let rx0 = (s_x0.floor() as i64 + edge_x).clamp(0, full.0 as i64) as u32;
            let ry0 = (s_y0.floor() as i64 + edge_y).clamp(0, full.1 as i64) as u32;
            let rx1 = (s_x1.ceil() as i64 + edge_x).clamp(0, full.0 as i64) as u32;
            let ry1 = (s_y1.ceil() as i64 + edge_y).clamp(0, full.1 as i64) as u32;
            if rx1.saturating_sub(rx0) < 8 || ry1.saturating_sub(ry0) < 8 {
                continue;
            }
            let rect = [rx0, ry0, rx1, ry1];
            let (rw, rh) = ((rx1 - rx0) as usize, (ry1 - ry0) as usize);

            let use_384 = (mh * scale) <= 384.0;
            let h = if use_384 { CW_V6_H_SHORT } else { CW_V6_H_TALL };
            let shift = if use_384 { -64.0 } else { 0.0 };
            let t_src = Affine2x3 {
                m: [[1.0, 0.0, rx0 as f64], [0.0, 1.0, ry0 as f64]],
            };
            let t_pat = Affine2x3 {
                m: [
                    [scale, 0.0, 256.0 - cx * scale],
                    [0.0, scale, 256.0 + shift - cy * scale],
                ],
            };
            let m_crop = t_pat.compose(&m_align.compose(&t_src));
            let Some(m_crop_inv) = affine::inverse_lip_or_neck(m_crop) else {
                continue;
            };

            // Sample lip/oral/teeth/hair semantics directly in the upright crop space.
            let n_crop = h * CW_V6_W;
            let mut env_raw = vec![0u8; n_crop];
            let mut hair_block = vec![0u8; n_crop];
            let mut teeth_bin = vec![0u8; n_crop];
            let mut oral_only_block = vec![0u8; n_crop];
            env_raw
                .par_chunks_exact_mut(CW_V6_W)
                .zip(hair_block.par_chunks_exact_mut(CW_V6_W))
                .zip(teeth_bin.par_chunks_exact_mut(CW_V6_W))
                .zip(oral_only_block.par_chunks_exact_mut(CW_V6_W))
                .enumerate()
                .for_each(|(y, (((e_row, h_row), t_row), o_row))| {
                    let yf = y as f64;
                    for x in 0..CW_V6_W {
                        let [rx, ry] = m_crop_inv.apply(x as f64, yf);
                        let fx = rx0 as f64 + rx;
                        let fy = ry0 as f64 + ry;
                        if fx < 0.0 || fy < 0.0 || fx >= full.0 as f64 || fy >= full.1 as f64 {
                            continue;
                        }
                        let pt = ctx.semantic_point((fx + 0.5) * sem_sx - 0.5, (fy + 0.5) * sem_sy - 0.5);
                        let lip = pt.mask(slot, Sem::Lips.as_usize());
                        let oral = pt.mask(slot, Sem::OralCavity.as_usize());
                        let teeth = pt.mask(slot, Sem::Teeth.as_usize());
                        let mouth = pt.mask(slot, Sem::Mouth.as_usize());
                        let hair = pt.mask(slot, Sem::Hair.as_usize());
                        let env = (lip + oral + teeth).max(mouth).clamp(0.0, 1.0);
                        e_row[x] = (env * 255.0).round() as u8;
                        h_row[x] = u8::from(hair >= 0.25);
                        t_row[x] = u8::from(teeth >= 0.25);
                        o_row[x] = u8::from(oral >= 0.50 && lip < 0.20);
                    }
                });

            // `judgeProcess` mouth polygon overlap check (`cw_v6_pipeline.py:171-179`).
            let judge_env = morph_close_5x5_u8(&env_raw, CW_V6_W, h);
            let mut mouth_poly = vec![0u8; n_crop];
            let poly_pts: Vec<[f32; 2]> = mouth_canon
                .iter()
                .map(|p| {
                    [
                        ((p[0] - cx) * scale + 256.0) as f32,
                        ((p[1] - cy) * scale + 256.0 + shift) as f32,
                    ]
                })
                .collect();
            fill_polygon_u8(&mut mouth_poly, CW_V6_W, h, &poly_pts, 1);
            let mut poly_sum = 0usize;
            let mut hit_sum = 0usize;
            for i in 0..n_crop {
                if mouth_poly[i] != 0 {
                    poly_sum += 1;
                    if judge_env[i] > 120 {
                        hit_sum += 1;
                    }
                }
            }
            if (hit_sum as f64 / poly_sum.max(1) as f64) < 0.10 {
                continue;
            }

            let twice = morph_close_5x5_u8(&judge_env, CW_V6_W, h);
            let mut fp_dil4 = twice;
            for _ in 0..4 {
                fp_dil4 = dilate_box_u8(&fp_dil4, CW_V6_W, h, 2);
            }
            let teeth_dil = dilate_box_u8(&teeth_bin, CW_V6_W, h, 1);

            let roi_src = fetch(rect)?;
            ensure!(roi_src.len() == rw * rh * 3, "CW v6 ROI RGB mismatch");
            // The affine is ROI-local. Use the same zero border and 1/32-pixel
            // interpolation grid for the RGB crop and residual reconstruction.
            let crop = affine::warp_rgb(
                &roi_src,
                [0, 0, rw as u32, rh as u32],
                m_crop_inv.coefficients(),
                CW_V6_W,
                h,
            );

            cancel.check()?;
            let mut t6 = vec![0.0_f32; 3 * n_crop];
            let inv127 = 1.0_f32 / 127.5_f32;
            for i in 0..n_crop {
                t6[i] = (f32::from(crop[i * 3]) - 127.5) * inv127;
                t6[n_crop + i] = (f32::from(crop[i * 3 + 1]) - 127.5) * inv127;
                t6[2 * n_crop + i] = (f32::from(crop[i * 3 + 2]) - 127.5) * inv127;
            }
            let t33 = cw_v6::infer_in(dir, h, &t6)?;

            // Decode `rep` and `m`, apply compact bbox & strict lip/teeth/hair protection.
            let mut mask_u8 = vec![0u8; n_crop];
            let (mut bx0, mut by0, mut bx1, mut by1) = (CW_V6_W, h, 0usize, 0usize);
            for y in 0..h {
                let row = y * CW_V6_W;
                for x in 0..CW_V6_W {
                    let i = row + x;
                    let mm = ((t33[3 * n_crop + i] + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
                    if mm > 1 {
                        bx0 = bx0.min(x);
                        by0 = by0.min(y);
                        bx1 = bx1.max(x + 1);
                        by1 = by1.max(y + 1);
                    }
                    mask_u8[i] = mm;
                }
            }
            let use_bbox = if bx1 > bx0 && by1 > by0 {
                let l = bx0.saturating_sub(4);
                let t = by0.saturating_sub(4);
                let r = (bx1 + 4).min(CW_V6_W);
                let b = (by1 + 4).min(h);
                if (r - l) * (b - t) < (n_crop * 9) / 10 {
                    Some((l, t, r, b))
                } else {
                    None
                }
            } else {
                Some((0, 0, 0, 0))
            };

            let atten = if rw.max(rh) < 300 { 0.75_f32 } else { 1.0_f32 };
            let mut delta_crop = vec![0.0_f32; n_crop * 3];
            for y in 0..h {
                let row = y * CW_V6_W;
                for x in 0..CW_V6_W {
                    if let Some((l, t, r, b)) = use_bbox {
                        if x < l || x >= r || y < t || y >= b {
                            continue;
                        }
                    }
                    let i = row + x;
                    if hair_block[i] != 0 || teeth_dil[i] != 0 || oral_only_block[i] != 0 {
                        continue;
                    }
                    let alpha = mask_u8[i].min(fp_dil4[i]);
                    if alpha == 0 {
                        continue;
                    }
                    let wt = (f32::from(alpha) / 255.0) * atten;
                    let k = i * 3;
                    for c in 0..3 {
                        let rep = ((t33[c * n_crop + i] + 1.0) * 127.5).round().clamp(0.0, 255.0);
                        let src_v = f32::from(crop[k + c]);
                        delta_crop[k + c] = (rep - src_v) * wt;
                    }
                }
            }

            // Inverse warp crop residual -> native ROI (`dst -> src` is `m_crop`).
            let to_crop = m_crop.coefficients();
            let mut delta_roi = vec![0.0; rw * rh * 3];
            delta_roi.par_chunks_exact_mut(rw * 3).enumerate().for_each(|(y, row)| {
                for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                    rgb.copy_from_slice(&affine::sample_delta(
                        &delta_crop, CW_V6_W, h, to_crop, x as f64, y as f64,
                    ));
                }
            });
            let out_roi = roi_src.clone();
            faces.push(FaceCwV6 {
                rect,
                role_scale,
                roi_src,
                delta_roi,
                out_roi,
            });
        }

        let (w, h) = (ctx.analysis.source_width, ctx.analysis.source_height);
        let oriented_size = orientation.axes(w, h);
        Ok(Self {
            faces,
            full: [full.0, full.1],
            source_mip_axes: (full == oriented_size).then_some(orientation.reversed_axes()),
            applied_degree: None,
        })
    }

    pub(in crate::retouch) fn apply(&mut self, degree: f32, cancel: &CancellationToken) -> Result<()> {
        let strength = (degree / 100.0).clamp(0.0, 1.0);
        let key = strength.to_bits();
        if self.applied_degree == Some(key) {
            return Ok(());
        }
        // A cancellation between faces leaves mixed output until all faces
        // have been recomputed, even if the next request restores the old value.
        self.applied_degree = None;
        for f in &mut self.faces {
            cancel.check()?;
            let f_strength = strength * f.role_scale;
            if f_strength <= 0.005 {
                f.out_roi.copy_from_slice(&f.roi_src);
                continue;
            }
            f.out_roi
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| {
                    let v = f32::from(f.roi_src[i]) + f.delta_roi[i] * f_strength;
                    *dst = v.round_ties_even().clamp(0.0, 255.0) as u8;
                });
        }
        self.applied_degree = Some(key);
        Ok(())
    }

    pub(in crate::retouch) fn has_active_faces(&self) -> bool {
        !self.faces.is_empty()
    }

    #[cfg(test)]
    pub(in crate::retouch) fn synthetic_for_test(
        full: [u32; 2],
        rect: [u32; 4],
        roi_src: Vec<u8>,
        delta_roi: Vec<f32>,
    ) -> Self {
        let out_roi: Vec<u8> = roi_src
            .iter()
            .zip(&delta_roi)
            .map(|(&s, &d)| (f32::from(s) + d).round_ties_even().clamp(0.0, 255.0) as u8)
            .collect();
        Self {
            faces: vec![FaceCwV6 {
                rect,
                role_scale: 1.0,
                roi_src,
                delta_roi,
                out_roi,
            }],
            full,
            source_mip_axes: None,
            applied_degree: Some(1.0_f32.to_bits()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_cw_v6(full: [u32; 2], rect: [u32; 4], stripe_xs: &[usize], delta_val: i32) -> CwV6 {
        let rw = (rect[2] - rect[0]) as usize;
        let rh = (rect[3] - rect[1]) as usize;
        let roi_src = vec![100u8; rw * rh * 3];
        let mut out_roi = roi_src.clone();
        let mut delta_roi = vec![0.0_f32; rw * rh * 3];
        for y in 0..rh {
            for &x in stripe_xs {
                let k = (y * rw + x) * 3;
                for c in 0..3 {
                    delta_roi[k + c] = delta_val as f32;
                    out_roi[k + c] = (100 + delta_val).clamp(0, 255) as u8;
                }
            }
        }
        CwV6 {
            faces: vec![FaceCwV6 {
                rect,
                role_scale: 1.0,
                roi_src,
                delta_roi,
                out_roi,
            }],
            full,
            source_mip_axes: None,
            applied_degree: Some(1.0_f32.to_bits()),
        }
    }

    #[test]
    fn down_projection_conserves_energy_on_thin_vertical_stripe() -> Result<()> {
        // 1px vertical stripe (+64 u8) at x = 1 inside a 16x16 native ROI downsampled 4x -> 4x4.
        // Nearest-neighbor at pixel centers (1.5, 5.5, ...) would sample x=2 and drop the stripe to 0!
        let cw = synthetic_cw_v6([16, 16], [0, 0, 16, 16], &[1], 64);
        let expected_native_energy = 16.0 * 64.0;

        let mut frame = Frame {
            width: 4,
            height: 4,
            rgba: vec![100u8; 4 * 4 * 4],
            gpu_ms: 0.0,
            mip: 0,
        };
        cw.project(&mut frame, [4, 4], [0, 0], &CancellationToken::default())?;
        // Each row's x=0 pixel averages 1 stripe column (+64) + 3 zero columns -> +16 u8.
        let mut u8_energy = 0.0_f64;
        for y in 0..4usize {
            assert_eq!(frame.rgba[(y * 4) * 4], 116);
            assert_eq!(frame.rgba[(y * 4 + 1) * 4], 100);
            for x in 0..4usize {
                u8_energy += f64::from(frame.rgba[(y * 4 + x) * 4] as i32 - 100) * 16.0;
            }
        }
        assert!((u8_energy - expected_native_energy).abs() < 1e-6);

        // Also test non-integer scale (16x16 -> 7x7) on a 2px vertical stripe in project_rgb_f32.
        let cw2 = synthetic_cw_v6([16, 16], [0, 0, 16, 16], &[3, 4], 40);
        let mut rgb = vec![100.0_f32 / 255.0; 7 * 7 * 3];
        cw2.project_rgb_f32(&mut rgb, 7, 0, 7, [7, 7], [0, 0])?;
        let sx = 16.0 / 7.0;
        let sy = 16.0 / 7.0;
        let f32_energy: f64 = rgb
            .chunks_exact(3)
            .map(|p| (f64::from(p[0]) * 255.0 - 100.0) * sx * sy)
            .sum();
        let expected_2px = 2.0 * 16.0 * 40.0;
        assert!(
            (f32_energy - expected_2px).abs() < 1e-2,
            "area down-projection must conserve stripe energy: got {f32_energy}, expected {expected_2px}"
        );
        Ok(())
    }

    #[test]
    fn one_to_one_bilinear_projection_is_exact_including_region_origin() -> Result<()> {
        let cw = synthetic_cw_v6([20, 16], [4, 3, 14, 11], &[0, 5, 9], 32);
        let mut frame = Frame {
            width: 12,
            height: 10,
            rgba: vec![100u8; 12 * 10 * 4],
            gpu_ms: 0.0,
            mip: 0,
        };
        cw.project(&mut frame, [20, 16], [3, 2], &CancellationToken::default())?;
        for y in 0..10usize {
            let gy = 2 + y;
            for x in 0..12usize {
                let gx = 3 + x;
                let inside = (4..14).contains(&gx) && (3..11).contains(&gy);
                let on_stripe = inside && [0, 5, 9].contains(&(gx - 4));
                let expected = if on_stripe { 132 } else { 100 };
                assert_eq!(frame.rgba[(y * 12 + x) * 4], expected, "mismatch at ({gx},{gy})");
            }
        }

        let mut rgb = vec![100.0_f32 / 255.0; 12 * 10 * 3];
        cw.project_rgb_f32(&mut rgb, 12, 0, 10, [20, 16], [3, 2])?;
        for y in 0..10usize {
            let gy = 2 + y;
            for x in 0..12usize {
                let gx = 3 + x;
                let inside = (4..14).contains(&gx) && (3..11).contains(&gy);
                let on_stripe = inside && [0, 5, 9].contains(&(gx - 4));
                let expected = if on_stripe { 132.0 / 255.0 } else { 100.0 / 255.0 };
                assert!(
                    (rgb[(y * 12 + x) * 3] - expected).abs() < 1e-6,
                    "f32 mismatch at ({gx},{gy})"
                );
            }
        }
        Ok(())
    }
}
