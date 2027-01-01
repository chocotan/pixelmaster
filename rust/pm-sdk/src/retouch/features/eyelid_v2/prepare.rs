//! Select visible eyes, prepare upright masks and cache the remover output for later edits.
use super::sampling::{
    resize_bicubic_rgb, rgb_to_nchw, sat8_round_even, warp_affine_bicubic_u8_rgb, Affine2x3,
};
use super::{
    CancellationToken, Context, EyeCache, EyelidV2, FaceCache, Orientation, SparseSubParams,
    StageId,
};
use crate::masks::hlf::fill_polygon_u8;
use anyhow::{ensure, Context as _, Result};
use pm_ai::eyelid_v2::{self, GENERATOR_SIZE, REMOVER_PIXELS, REMOVER_SIZE};
use pm_ai::session::standalone::StandaloneTarget;
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::{fs, path::Path};

const TEMPLATE_SHA: &str = "5d7b42206ba5c96a73c128b0bb3ed1030509d44bb224a4900695c45d6144e8ac";
const EYE_IDS_L: [usize; 14] = [18, 19, 20, 21, 22, 23, 24, 25, 26, 0, 5, 6, 7, 8];
const EYE_IDS_R: [usize; 14] = [44, 43, 42, 41, 40, 39, 38, 37, 36, 14, 15, 16, 17, 9];
const UPPER_LID_L: [usize; 5] = [18, 19, 20, 21, 22];
const UPPER_LID_R: [usize; 5] = [40, 39, 38, 37, 36];
const LOWER_BROW_L: [usize; 5] = [0, 8, 7, 6, 5];
const LOWER_BROW_R: [usize; 5] = [14, 15, 16, 17, 9];
const EYE_CONTOUR_L: [usize; 8] = [18, 19, 20, 21, 22, 23, 24, 25];
const EYE_CONTOUR_R: [usize; 8] = [36, 37, 38, 39, 40, 41, 42, 43];
const BROW_L: [usize; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8];
const BROW_R: [usize; 9] = [9, 10, 11, 12, 13, 14, 15, 16, 17];

type Points194 = [[f32; 2]; 194];

fn digest_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn load_template_1024(dir: &Path) -> Result<Points194> {
    let path = eyelid_v2::template_path(dir).context("missing eyelid_v2 1024 LM194 template")?;
    let raw = fs::read(&path)?;
    ensure!(
        raw.len() == 194 * 8 && digest_hex(&raw) == TEMPLATE_SHA,
        "eyelid_v2 requires pinned 1024 LM194 template ({})",
        path.display()
    );
    let mut pts = [[0.0_f32; 2]; 194];
    for (v, bytes) in pts.iter_mut().flatten().zip(raw.chunks_exact(4)) {
        *v = f32::from_le_bytes(bytes.try_into().unwrap());
    }
    ensure!(
        pts.iter().flatten().all(|v| v.is_finite()),
        "eyelid_v2 non-finite template"
    );
    Ok(pts)
}

fn eye_rect(pts: &[[f32; 2]], ids: &[usize], w: usize, h: usize, margin: f64) -> [usize; 4] {
    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &i in ids {
        let p = pts[i];
        min_x = min_x.min(f64::from(p[0]));
        min_y = min_y.min(f64::from(p[1]));
        max_x = max_x.max(f64::from(p[0]));
        max_y = max_y.max(f64::from(p[1]));
    }
    let lo_x = min_x - margin;
    let lo_y = min_y - margin;
    let hi_x = max_x + margin;
    let hi_y = max_y + margin;
    let side = (hi_x - lo_x).max(hi_y - lo_y);
    let cx = 0.5 * (lo_x + hi_x);
    let cy = 0.5 * (lo_y + hi_y);
    let x = (cx - 0.5 * side)
        .clamp(0.0, w.saturating_sub(1) as f64)
        .trunc() as usize;
    let y = (cy - 0.5 * side)
        .clamp(0.0, h.saturating_sub(1) as f64)
        .trunc() as usize;
    let side_i = (side.trunc() as isize).max(1) as usize;
    let rw = side_i.min(w.saturating_sub(x));
    let rh = side_i.min(h.saturating_sub(y));
    [x, y, rw, rh]
}

fn polygon_area(pts: &[[f32; 2]], ids: &[usize]) -> f64 {
    let n = ids.len();
    let mut sum = 0.0_f64;
    for i in 0..n {
        let a = pts[ids[i]];
        let b = pts[ids[(i + 1) % n]];
        sum += f64::from(a[0]) * f64::from(b[1]) - f64::from(b[0]) * f64::from(a[1]);
    }
    0.5 * sum.abs()
}

/// Landmark visibility describes the contour, including the lash line when an
/// eye is closed. Require actual sclera/iris coverage in each remover crop.
fn visible_eye(
    ctx: &Context,
    slot: usize,
    full: (u32, u32),
    [l, t, r, b]: [u32; 4],
    area: f64,
    cancel: &CancellationToken,
) -> Result<bool> {
    let sx = f64::from(ctx.canvas.0) / f64::from(full.0);
    let sy = f64::from(ctx.canvas.1) / f64::from(full.1);
    let mut visible = 0usize;
    for y in t..b {
        if y & 63 == 0 {
            cancel.check()?;
        }
        let cy = (y as f64 + 0.5) * sy - 0.5;
        for x in l..r {
            let cx = (x as f64 + 0.5) * sx - 0.5;
            let probability = ctx.mask(cx, cy, slot, Sem::Eyes.as_usize());
            visible += usize::from(sat8_round_even(probability * 255.0) > 100);
        }
    }
    let coverage = visible as f64 / area;
    pm_ai::portrait_trace::event(
        "eyelid_visibility",
        || serde_json::json!({"slot":slot, "rect":[l,t,r,b], "visible":visible, "area":area, "coverage":coverage}),
    );
    Ok(coverage >= 0.6)
}

/// Build common upper-lid skin protection mask over `face_rect`, combining SegNeXt22 facial skin
/// minus `(Eyes | Brows | Hair | Glasses | Clothes | Background)` with landmark eyeball exclusion.
fn build_common_eye_mask(
    ctx: &Context,
    slot: Option<usize>,
    face_rect: [u32; 4],
    full: (u32, u32),
    orientation: Orientation,
    pts: &[[f32; 2]],
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    let [l, t, r, b] = face_rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let mut mask = vec![255u8; rw * rh];
    if let Some(slot) = slot {
        let scale_x = ctx.canvas.0 as f64 / full.0.max(1) as f64;
        let scale_y = ctx.canvas.1 as f64 / full.1.max(1) as f64;
        mask.par_chunks_exact_mut(rw)
            .enumerate()
            .try_for_each(|(y, row)| -> Result<()> {
                if y & 63 == 0 {
                    cancel.check()?;
                }
                for (x, out) in row.iter_mut().enumerate() {
                    let (ox, oy) = orientation.canvas_pixel(
                        (full.0 as usize, full.1 as usize),
                        l as usize + x,
                        t as usize + y,
                    );
                    let cx = (ox as f64 + 0.5) * scale_x - 0.5;
                    let cy = (oy as f64 + 0.5) * scale_y - 0.5;
                    let point = ctx.semantic_point(cx, cy);
                    let skin = point.mask(slot, Sem::FaceSkin.as_usize());
                    let mut excl = 0.0_f32;
                    for owner in 0..ctx.slot_count() {
                        excl = excl.max(point.max_mask(
                            owner,
                            &[
                                Sem::Eyes,
                                Sem::Brows,
                                Sem::Hair,
                                Sem::Clothes,
                                Sem::Background,
                                Sem::Lips,
                                Sem::Teeth,
                            ],
                        ));
                        for fine in [
                            FineSemantic::EyeGlasses,
                            FineSemantic::LeftHand,
                            FineSemantic::RightHand,
                        ] {
                            excl = excl.max(point.fine_mask(owner, fine));
                        }
                    }
                    let allow = (skin * (1.0 - (excl * 1.5).clamp(0.0, 1.0))).clamp(0.0, 1.0);
                    *out = sat8_round_even(allow * 255.0);
                }
                Ok(())
            })?;
    } else {
        // Fallback landmark-only protection when face has no semantic person slot.
        for brow in [&BROW_L[..], &BROW_R[..]] {
            let poly: Vec<[f32; 2]> = brow
                .iter()
                .map(|&i| [pts[i][0] - l as f32, pts[i][1] - t as f32])
                .collect();
            fill_polygon_u8(&mut mask, rw, rh, &poly, 0);
        }
    }
    // Always exclude the eye aperture, including when semantic parsing is absent.
    for contour in [&EYE_CONTOUR_L[..], &EYE_CONTOUR_R[..]] {
        let poly: Vec<[f32; 2]> = contour
            .iter()
            .map(|&i| [pts[i][0] - l as f32, pts[i][1] - t as f32])
            .collect();
        fill_polygon_u8(&mut mask, rw, rh, &poly, 0);
    }
    Ok(mask)
}

/// Work directly from the original face crop for each eye. Both eyes are
/// removed before either generator tile is sampled from the clean face.
fn remover_delta(
    dir: &Path,
    target: &mut StandaloneTarget,
    src: &[u8],
    face_width: usize,
    [x, y, w, h]: [usize; 4],
) -> Result<Vec<f32>> {
    let padded = (100..=REMOVER_SIZE).contains(&w) && (100..=REMOVER_SIZE).contains(&h);
    let (stride, dx, dy, pixels) = if padded {
        (
            REMOVER_SIZE,
            (REMOVER_SIZE - w) / 2,
            (REMOVER_SIZE - h) / 2,
            REMOVER_PIXELS,
        )
    } else {
        (w, 0, 0, w * h)
    };
    let mut crop = vec![0u8; pixels * 3];
    for row in 0..h {
        let start = ((y + row) * face_width + x) * 3;
        let dst = ((dy + row) * stride + dx) * 3;
        crop[dst..dst + w * 3].copy_from_slice(&src[start..start + w * 3]);
    }
    let canvas = if padded {
        crop
    } else {
        resize_bicubic_rgb(&crop, w, h, REMOVER_SIZE, REMOVER_SIZE, sat8_round_even)
    };
    let delta = eyelid_v2::infer_remover_on(dir, &rgb_to_nchw(&canvas), target)?;
    if padded {
        let mut out = Vec::with_capacity(w * h * 3);
        for row in 0..h {
            let start = ((dy + row) * stride + dx) * 3;
            out.extend_from_slice(&delta[start..start + w * 3]);
        }
        Ok(out)
    } else {
        Ok(resize_bicubic_rgb(
            &delta,
            REMOVER_SIZE,
            REMOVER_SIZE,
            w,
            h,
            std::convert::identity,
        ))
    }
}

/// Preserve byte quantization at the intermediate 1024 face grid. Sample
/// just the region needed by the generator plus the cubic interpolation halo.
fn generator_tile(
    clean: &[u8],
    (face_w, face_h): (usize, usize),
    face_to_local: Affine2x3,
    [ax, ay, aw, ah]: [usize; 4],
) -> Vec<u8> {
    let l = ax.saturating_sub(1);
    let t = ay.saturating_sub(1);
    let w = (ax + aw + 2).min(1024) - l;
    let h = (ay + ah + 2).min(1024) - t;
    let aligned = warp_affine_bicubic_u8_rgb(clean, face_w, face_h, face_to_local, [l, t, w, h]);
    let eye_to_patch = Affine2x3 {
        m: [
            [aw as f64 / GENERATOR_SIZE as f64, 0.0, (ax - l) as f64],
            [0.0, ah as f64 / GENERATOR_SIZE as f64, (ay - t) as f64],
        ],
    };
    warp_affine_bicubic_u8_rgb(
        &aligned,
        w,
        h,
        eye_to_patch,
        [0, 0, GENERATOR_SIZE, GENERATOR_SIZE],
    )
}

impl EyelidV2 {
    pub(in crate::retouch) fn detect<F>(
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        crop: pm_engine::crop::CropSettings,
        degree: f32,
        sub: SparseSubParams,
        mut fetch: F,
        cancel: &CancellationToken,
        target: &mut StandaloneTarget,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        let tpl = load_template_1024(dir)?;
        // Preserve the original corner ordering for both model passes. Only
        // discrete orientation is undone; straightening and warps stay applied.
        let orientation = Orientation::new((crop.quarter_turns, crop.flip_h, crop.flip_v));
        let canvas = (full.0 as usize, full.1 as usize);
        let (fw, fh) = orientation.axes(canvas.0, canvas.1);
        let sx = full.0 as f32 / ctx.analysis.source_width.max(1) as f32;
        let sy = full.1 as f32 / ctx.analysis.source_height.max(1) as f32;
        let cpu_only = eyelid_v2::target_is_cpu(target);
        let mut faces = Vec::new();

        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, StageId::EyelidEnhance);
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(lm194) = face.landmarks_194.as_deref().filter(|p| p.len() >= 142) else {
                continue;
            };
            if !lm194.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }
            let mut pts = Vec::with_capacity(lm194.len());
            for &[x, y] in lm194 {
                let p = if ctx.geometry.is_identity() {
                    [x * sx, y * sy]
                } else {
                    let uv = ctx.geometry.source_to_output_norm(x + 0.5, y + 0.5)?;
                    orientation.upright_pixel_center(full, uv)
                };
                pts.push(p);
            }
            let yaw_deg = face.pose_euler.map_or(0.0_f32, |e| e[1]);
            if yaw_deg.abs() > 55.0 {
                continue;
            }
            // Geometric profile gate: bilateral nose-to-jaw asymmetry (`> 0.72` ≈ `> 55°` yaw)
            // catches pure 85°–90° side profiles even when Stage-1 pose_euler under-estimates yaw.
            let dl = (pts[54][0] - pts[109][0]).hypot(pts[54][1] - pts[109][1]);
            let dr = (pts[54][0] - pts[141][0]).hypot(pts[54][1] - pts[141][1]);
            let asym = (dl - dr).abs() / (dl + dr).max(1.0);
            if asym > 0.72 {
                continue;
            }
            let Ok(f_mat) = Affine2x3::fit_similarity(&pts, &tpl) else {
                continue;
            };
            let q_pts: Vec<[f32; 2]> = pts.iter().map(|&p| f_mat.apply_f32(p)).collect();
            let ew_l_ref = (pts[22][0] - pts[18][0]).hypot(pts[22][1] - pts[18][1]);
            let ew_r_ref = (pts[36][0] - pts[40][0]).hypot(pts[36][1] - pts[40][1]);
            let ew_max_ref = ew_l_ref.max(ew_r_ref).max(1.0);

            struct PendingEye {
                is_left: bool,
                rem_rect: [usize; 4],
                aligned_rect: [usize; 4],
                inv_rect: [usize; 4],
                m_mat: Affine2x3,
                upper_pts_256: [[f32; 2]; 5],
                lower_brow_256: [[f32; 2]; 5],
            }
            let slot = ctx.slot_faces[..ctx.slot_count()]
                .iter()
                .position(|&idx| idx == fi as i32);
            let mut pending = Vec::new();
            for is_left in [true, false] {
                let ids = if is_left {
                    &EYE_IDS_L[..]
                } else {
                    &EYE_IDS_R[..]
                };
                let r_rect = eye_rect(&pts, ids, fw, fh, 10.0);
                if r_rect[2].min(r_rect[3]) < 31 {
                    continue;
                }
                let (ew, eh) = if is_left {
                    (
                        ew_l_ref,
                        (pts[24][0] - pts[20][0]).hypot(pts[24][1] - pts[20][1]),
                    )
                } else {
                    (
                        ew_r_ref,
                        (pts[42][0] - pts[38][0]).hypot(pts[42][1] - pts[38][1]),
                    )
                };
                if ew / ew_max_ref < 0.40 {
                    continue;
                }
                let ratio = if eh > 1e-4 { ew / eh } else { 999.0 };
                if ratio.abs() > 11.0 {
                    continue;
                }
                let contour = if is_left {
                    &EYE_CONTOUR_L[..]
                } else {
                    &EYE_CONTOUR_R[..]
                };
                if let Some(vis) = face.visibility_142.as_deref().filter(|v| v.len() >= 142) {
                    let mean_vis =
                        contour.iter().map(|&i| vis[i]).sum::<f32>() / contour.len() as f32;
                    if mean_vis < 0.50 {
                        continue;
                    }
                }
                let area = polygon_area(&pts, contour);
                if area <= 10.0 {
                    continue;
                }
                if let Some(slot) = slot {
                    let [x, y, w, h] = r_rect;
                    let rect = orientation
                        .canvas_rect(canvas, [x, y, x + w, y + h])
                        .map(|v| v as u32);
                    if !visible_eye(ctx, slot, full, rect, area, cancel)? {
                        continue;
                    }
                }
                let [ax, ay, aw, ah] = eye_rect(&q_pts, ids, 1024, 1024, 25.0);
                let aw_s = aw.max(1) as f64;
                let ah_s = ah.max(1) as f64;
                let e_mat = Affine2x3 {
                    m: [
                        [256.0 / aw_s, 0.0, -256.0 * ax as f64 / aw_s],
                        [0.0, 256.0 / ah_s, -256.0 * ay as f64 / ah_s],
                    ],
                };
                let m_mat = Affine2x3::compose(e_mat, f_mat);
                let Ok(m_inv) = m_mat.inverse() else {
                    continue;
                };
                let (mut bx0, mut by0) = (f64::INFINITY, f64::INFINITY);
                let (mut bx1, mut by1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
                for (cx, cy) in [
                    (0.0_f32, 0.0_f32),
                    (0.0, 255.0),
                    (255.0, 0.0),
                    (255.0, 255.0),
                ] {
                    let mapped = m_inv.apply_f32([cx, cy]);
                    bx0 = bx0.min(f64::from(mapped[0]));
                    by0 = by0.min(f64::from(mapped[1]));
                    bx1 = bx1.max(f64::from(mapped[0]));
                    by1 = by1.max(f64::from(mapped[1]));
                }
                let x0 = (bx0.floor() as isize).clamp(0, fw as isize) as usize;
                let y0 = (by0.floor() as isize).clamp(0, fh as isize) as usize;
                let x1 = ((bx1.floor() as isize) + 1).clamp(0, fw as isize) as usize;
                let y1 = ((by1.floor() as isize) + 1).clamp(0, fh as isize) as usize;
                if x1 <= x0 || y1 <= y0 {
                    continue;
                }
                let up_ids = if is_left { UPPER_LID_L } else { UPPER_LID_R };
                let br_ids = if is_left { LOWER_BROW_L } else { LOWER_BROW_R };
                let upper_pts_256 = std::array::from_fn(|k| m_mat.apply_f32(pts[up_ids[k]]));
                let lower_brow_256 = std::array::from_fn(|k| m_mat.apply_f32(pts[br_ids[k]]));
                pending.push(PendingEye {
                    is_left,
                    rem_rect: r_rect,
                    aligned_rect: [ax, ay, aw, ah],
                    inv_rect: [x0, y0, x1 - x0, y1 - y0],
                    m_mat,
                    upper_pts_256,
                    lower_brow_256,
                });
            }
            if pending.is_empty() {
                continue;
            }

            // Include the footprints of both bicubic lookups in the source ROI.
            let mut face_to_local = f_mat.inverse()?;
            let [a, b, _] = face_to_local.m[0];
            let pad = (2.0 + 2.0 * (a.abs() + b.abs())).ceil() as usize;
            let (mut ul, mut ut, mut ur, mut ub) = (fw, fh, 0usize, 0usize);
            for pe in &pending {
                for r in [pe.rem_rect, pe.inv_rect] {
                    ul = ul.min(r[0]);
                    ut = ut.min(r[1]);
                    ur = ur.max(r[0] + r[2]);
                    ub = ub.max(r[1] + r[3]);
                }
            }
            ul = ul.saturating_sub(pad);
            ut = ut.saturating_sub(pad);
            ur = (ur + pad).min(fw);
            ub = (ub + pad).min(fh);
            if ur <= ul || ub <= ut {
                continue;
            }
            let face_rect = [ul as u32, ut as u32, ur as u32, ub as u32];
            let face_w = ur - ul;
            let face_h = ub - ut;
            let output_rect = orientation
                .canvas_rect(canvas, [ul, ut, ur, ub])
                .map(|v| v as u32);
            let rgb = fetch(output_rect)?;
            ensure!(
                rgb.len() == face_w * face_h * 3,
                "eyelid_v2 ROI RGB size mismatch"
            );
            let src = if orientation == Orientation::default() {
                rgb
            } else {
                let size = orientation.axes(face_w, face_h);
                let mut pixels = Vec::with_capacity(rgb.len());
                for y in 0..face_h {
                    for x in 0..face_w {
                        let p = 3 * orientation.canvas_index(size, x, y);
                        pixels.extend_from_slice(&rgb[p..p + 3]);
                    }
                }
                pixels
            };

            let mcommon =
                build_common_eye_mask(ctx, slot, face_rect, full, orientation, &pts, cancel)?;

            // Stage 1: run Remover once per valid eye and build clean local canvas.
            let mut clean = src.clone();
            let mut dr_list = Vec::with_capacity(pending.len());
            for pe in &pending {
                cancel.check()?;
                let lx = pe.rem_rect[0] - ul;
                let ly = pe.rem_rect[1] - ut;
                let rw = pe.rem_rect[2];
                let rh = pe.rem_rect[3];
                let dr = remover_delta(dir, target, &src, face_w, [lx, ly, rw, rh])?;
                for y in 0..rh {
                    for x in 0..rw {
                        let ck = ((ly + y) * face_w + (lx + x)) * 3;
                        let dk = (y * rw + x) * 3;
                        for c in 0..3 {
                            let v = f32::from(clean[ck + c]) + dr[dk + c] * 255.0;
                            clean[ck + c] = sat8_round_even(v);
                        }
                    }
                }
                dr_list.push(dr);
            }

            face_to_local.m[0][2] -= ul as f64;
            face_to_local.m[1][2] -= ut as f64;
            let shift_local_to_full = Affine2x3 {
                m: [[1.0, 0.0, ul as f64], [0.0, 1.0, ut as f64]],
            };
            let mut eyes = Vec::with_capacity(pending.len());
            for (pe, dr) in pending.into_iter().zip(dr_list) {
                let local_to_eye = Affine2x3::compose(pe.m_mat, shift_local_to_full);
                let tile_clean_u8 =
                    generator_tile(&clean, (face_w, face_h), face_to_local, pe.aligned_rect);
                let tile_clean_nchw = rgb_to_nchw(&tile_clean_u8);
                eyes.push(EyeCache {
                    is_left: pe.is_left,
                    rem_local: [
                        pe.rem_rect[0] - ul,
                        pe.rem_rect[1] - ut,
                        pe.rem_rect[2],
                        pe.rem_rect[3],
                    ],
                    inv_local: [
                        pe.inv_rect[0] - ul,
                        pe.inv_rect[1] - ut,
                        pe.inv_rect[2],
                        pe.inv_rect[3],
                    ],
                    dr,
                    tile_clean_u8,
                    tile_clean_nchw,
                    local_to_eye,
                    upper_pts_256: pe.upper_pts_256,
                    lower_brow_256: pe.lower_brow_256,
                });
            }
            if !eyes.is_empty() {
                faces.push(FaceCache {
                    rect: output_rect,
                    role_scale,
                    src,
                    mcommon,
                    eyes,
                    delta: Vec::new(),
                });
            }
        }

        let mut this = Self {
            dir: dir.to_path_buf(),
            cpu_only,
            faces,
            full,
            orientation,
            applied: None,
        };
        // Execute initial Stage 2 directly under the active `StandaloneTarget` retry loop so any
        // GPU init/runtime error degrades cleanly before committing the stage cache.
        this.apply_inner(degree, sub, cancel, Some(target))?;
        Ok(this)
    }
}
