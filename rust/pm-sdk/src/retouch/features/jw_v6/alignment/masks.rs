//! JW locates the neck from cleaned semantic support. A separate protection
//! mask gates the HD residual, including hair fringes and competing owners.
use super::{affine, Affine2x3, CancellationToken, Context, Result, JW_HD_H, JW_HD_W};
use crate::masks::hlf::fill_polygon_u8;
use crate::retouch::dsp::dilate_blur_2d;
use pm_ai::body_parser::FineSemantic;
use pm_render_contract::semantics::LocalToneSemantic as Sem;
use rayon::prelude::*;

pub(super) const VIEW_SIDE: usize = 384;
const PROTECTION_KERNEL: usize = 25;
const POLY_IDS: [usize; 8] = [108, 120, 110, 0, 9, 140, 130, 108];

pub(super) struct ViewMasks {
    pub(super) vx: f64,
    pub(super) vy: f64,
    pub(super) d: f64,
    pub(super) neck_clean_384: Vec<u8>,
    protect_384: Vec<u8>,
    pub(super) face_size: [f64; 2],
}

/// BodySkin can continue down to a necklace below the parser crop. Use the
/// owner's shoulder line only as a backstop for the *output* mask. With missing
/// shoulders or an implausible pose, retain the neck and torso probabilities.
fn shoulder_line(
    ctx: &Context,
    slot: usize,
    lm142: &[[f32; 2]],
    upright_to_canvas: Affine2x3,
) -> Option<[f64; 3]> {
    let pose = ctx.pose_for_slot(slot, ctx.slot_faces[slot])?;
    let to_upright = affine::inverse_lip_or_neck(upright_to_canvas)?;
    let shoulder = |[x, y, confidence]: [f32; 3]| {
        // Match the visible clavicle ROI's confidence requirement. A pose
        // still needs both shoulders, the correct owner and plausible span.
        if confidence < 0.30 || ![x, y, confidence].iter().all(|v| v.is_finite()) {
            return None;
        }
        let [u, v] = ctx.source_to_output([f64::from(x), f64::from(y)])?;
        Some(to_upright.apply(
            u * f64::from(ctx.canvas.0) - 0.5,
            v * f64::from(ctx.canvas.1) - 0.5,
        ))
    };
    let [x0, y0] = shoulder(pose.keypoints[5])?;
    let [x1, y1] = shoulder(pose.keypoints[6])?;
    let [x, y] = lm142[125].map(f64::from);
    let [l, t] = lm142[109].map(f64::from);
    let [r, b] = lm142[141].map(f64::from);
    let (dx, dy) = (x1 - x0, y1 - y0);
    let length = dx.hypot(dy);
    if length < 0.65 * (r - l).hypot(b - t) || length < 1.0 {
        return None;
    }
    let sign = (dx * (y - y0) - dy * (x - x0)).signum();
    let (a, b_line) = (sign * dy / length, -sign * dx / length);
    let c = -a * x0 - b_line * y0;
    // The jaw centre and chin must lie on the same side. Do not discard
    // genuine lower-neck lines when a raised shoulder crosses the face.
    if a * (l + r) * 0.5 + b_line * (t + b) * 0.5 >= a * x + b_line * y
        || a * x + b_line * y + c >= 0.0
    {
        return None;
    }
    Some([a, b_line, c])
}

pub(super) fn build_view_masks(
    ctx: &Context,
    slot: usize,
    lm142: &[[f32; 2]],
    upright_size: (u32, u32),
    upright_to_canvas: Affine2x3,
    cancel: &CancellationToken,
) -> Result<Option<ViewMasks>> {
    let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
    let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for p in lm142 {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    }
    let (min_x, min_y) = (min_x.floor(), min_y.floor());
    let (max_x, max_y) = (max_x.floor() + 1.0, max_y.floor() + 1.0);
    let bw = (max_x - min_x) as f64;
    let bh = (max_y - min_y) as f64;
    let (fw, fh) = (upright_size.0 as f64, upright_size.1 as f64);
    let d = fw.min(fh).min((bw.max(bh) * 2.0).round().max(64.0));
    if d < 16.0 {
        return Ok(None);
    }
    let vx = ((min_x as f64 + max_x as f64 - d) * 0.5)
        .round()
        .clamp(0.0, (fw - d).max(0.0));
    let vy = ((min_y as f64 + max_y as f64 - d) * 0.5 + 0.18 * bh)
        .round()
        .clamp(0.0, (fh - d).max(0.0));

    let inv_s = d / VIEW_SIDE as f64;

    let mut neck_raw = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut person = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut hair = vec![0f32; VIEW_SIDE * VIEW_SIDE];
    let mut occ = vec![0u8; VIEW_SIDE * VIEW_SIDE];

    neck_raw
        .par_chunks_exact_mut(VIEW_SIDE)
        .zip(person.par_chunks_exact_mut(VIEW_SIDE))
        .zip(hair.par_chunks_exact_mut(VIEW_SIDE))
        .zip(occ.par_chunks_exact_mut(VIEW_SIDE))
        .enumerate()
        .try_for_each(|(y, (((n_row, p_row), hair_row), occ_row))| -> Result<()> {
            if y & 31 == 0 {
                cancel.check()?;
            }
            let uy = vy + (y as f64 + 0.5) * inv_s - 0.5;
            for x in 0..VIEW_SIDE {
                let ux = vx + (x as f64 + 0.5) * inv_s - 0.5;
                let [cx, cy] = upright_to_canvas.apply(ux, uy);
                let pt = ctx.semantic_point(cx, cy);
                let nk = pt.mask(slot, Sem::NeckSkin.as_usize());
                let pr = pt.mask(slot, Sem::WholePerson.as_usize());
                // The face parser's lower crop is extended with connected
                // BodySkin. Resolve that overlap against the independent
                // torso plane before it can move the centroid onto the chest.
                let mut blocked = pt
                    .fine_mask(slot, FineSemantic::Torso)
                    .max(pt.mask(slot, Sem::AllFace.as_usize()));
                let mut org = 0.0_f32;
                for owner in 0..ctx.slot_count() {
                    hair_row[x] = hair_row[x].max(pt.mask(owner, Sem::Hair.as_usize()));
                    blocked = blocked
                        .max(hair_row[x])
                        .max(pt.mask(owner, Sem::Clothes.as_usize()))
                        .max(pt.fine_mask(owner, FineSemantic::EyeGlasses))
                        .max(pt.fine_mask(owner, FineSemantic::LeftHand))
                        .max(pt.fine_mask(owner, FineSemantic::RightHand))
                        .max(pt.fine_mask(owner, FineSemantic::LeftLowArm))
                        .max(pt.fine_mask(owner, FineSemantic::RightLowArm));
                    if owner != slot && pt.mask(owner, Sem::WholePerson.as_usize()) >= 0.35 {
                        let competing = pt
                            .mask(owner, Sem::AllSkin.as_usize())
                            .max(pt.mask(owner, Sem::Hair.as_usize()))
                            .max(pt.mask(owner, Sem::Clothes.as_usize()));
                        blocked = blocked.max(competing);
                    }
                    for sem in [Sem::Eyes, Sem::Brows, Sem::Lips, Sem::Mouth, Sem::Teeth] {
                        org = (org + pt.mask(owner, sem.as_usize())).min(1.0);
                    }
                }
                n_row[x] = (nk * 255.0).round().clamp(0.0, 255.0) as u8;
                p_row[x] = (pr * 255.0).round().clamp(0.0, 255.0) as u8;
                let blocked_u = (blocked * 255.0).round().clamp(0.0, 255.0) as u8;
                let org_u = (org * 255.0).round().clamp(0.0, 255.0) as u8;
                occ_row[x] = blocked_u.max(org_u);
            }
            Ok(())
        })?;

    let guard = crate::retouch::dsp::morphology::dilate_box_u8(&occ, VIEW_SIDE, VIEW_SIDE, 1);
    // Thin strands over the neck can carry only a single nonzero hair
    // confidence level. Require nearby definite hair before protecting
    // the adjacent soft silhouette; do not erode the entire neck.
    let hair_core = dilate_blur_2d(&hair, VIEW_SIDE, PROTECTION_KERNEL, 0);
    for (h, core) in hair.iter_mut().zip(hair_core) {
        *h = f32::from(*h > 0. && core >= 0.5);
    }
    let fringe = dilate_blur_2d(&hair, VIEW_SIDE, PROTECTION_KERNEL / 2, 0);
    let mut face_poly = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let scale_v = VIEW_SIDE as f64 / d;
    let poly_384: Vec<[f32; 2]> = POLY_IDS
        .iter()
        .map(|&id| {
            [
                ((lm142[id][0] as f64 - vx) * scale_v) as f32,
                ((lm142[id][1] as f64 - vy) * scale_v) as f32,
            ]
        })
        .collect();
    fill_polygon_u8(&mut face_poly, VIEW_SIDE, VIEW_SIDE, &poly_384, 255);

    let mut neck_clean_384 = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut protect_384 = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let shoulders = shoulder_line(ctx, slot, lm142, upright_to_canvas);
    for i in 0..VIEW_SIDE * VIEW_SIDE {
        let non_person = if person[i] <= 128 { 255u8 } else { 0u8 };
        protect_384[i] = if fringe[i] > 0. {
            255
        } else {
            face_poly[i].max(occ[i]).max(non_person)
        };
        if let Some([a, b, c]) = shoulders {
            let x = vx + (i % VIEW_SIDE) as f64 * inv_s;
            let y = vy + (i / VIEW_SIDE) as f64 * inv_s;
            if a * x + b * y + c >= 0.0 {
                protect_384[i] = 255;
            }
        }
        if person[i] > 200 && face_poly[i] == 0 {
            let g = f32::from(guard[i]) / 255.0;
            neck_clean_384[i] = (f32::from(neck_raw[i]) * (1.0 - g))
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }

    Ok(Some(ViewMasks {
        vx,
        vy,
        d,
        neck_clean_384,
        protect_384,
        face_size: [bw, bh],
    }))
}

impl ViewMasks {
    /// Missing support is black and missing protection is white. Keep both
    /// hard tests on the original bytes before using the soft protection.
    pub(super) fn warp_to_hd(&self, hd_to_upright: Affine2x3) -> (Vec<u8>, Vec<f32>) {
        let scale_v = VIEW_SIDE as f64 / self.d;
        let upright_to_384 = Affine2x3 {
            m: [
                [scale_v, 0.0, -self.vx * scale_v],
                [0.0, scale_v, -self.vy * scale_v],
            ],
        };
        let hd_to_384 = upright_to_384.compose(&hd_to_upright);

        let hd = [JW_HD_W, JW_HD_H];
        let neck_hd =
            affine::warp_affine_u8::<1>(&self.neck_clean_384, [VIEW_SIDE; 2], hd, hd_to_384, 0);
        let prot_hd =
            affine::warp_affine_u8::<1>(&self.protect_384, [VIEW_SIDE; 2], hd, hd_to_384, 255);
        let prot_soft = crate::retouch::dsp::blur::box_blur_reflected(
            &prot_hd,
            JW_HD_W,
            JW_HD_H,
            PROTECTION_KERNEL,
        );
        let mut alpha_hd = vec![0.0_f32; JW_HD_W * JW_HD_H];
        for i in 0..alpha_hd.len() {
            if neck_hd[i] >= 16 && prot_hd[i] < 128 {
                alpha_hd[i] = (1.0 - prot_soft[i].round() / 255.0).clamp(0.0, 1.0);
            }
        }
        (neck_hd, alpha_hd)
    }
}
