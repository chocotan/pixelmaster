use std::collections::VecDeque;

use anyhow::Result;
use pm_ai::body_parser::LocalToneSemantic as Sem;
use rayon::prelude::*;

use crate::retouch::dsp::{box_blur_gray_2d, dilate_blur_2d, smoothstep};
use crate::retouch::features::qyg_v21::{glasses_guard, hand_guard_with_margin, GLASSES_CUTOFF, HAND_CUTOFF};
use crate::retouch::features::rois::{eye_sclera_and_iris_core, SemanticPoint};
use crate::retouch::features::{Context, MaskMode, Roi};
use crate::retouch::guards::{
    face_landmarks_in_roi, rasterize_eyelash_rim_protection,
    rasterize_strict_mole_landmark_protection,
};

type Checkpoint<'a> = &'a (dyn Fn() -> Result<()> + Sync);

#[derive(Clone, Copy)]
struct RoiGrid { x0: u32, y0: u32, rw: usize, rh: usize, edge: usize }

impl RoiGrid {
    fn new(rect: [u32; 4], origin: [u32; 2], edge: usize) -> Self {
        Self { x0: rect[0] + origin[0], y0: rect[1] + origin[1], rw: (rect[2] - rect[0]) as usize, rh: (rect[3] - rect[1]) as usize, edge }
    }
    #[inline]
    fn x(self, ix: usize) -> f64 { self.x0 as f64 + (ix as f64 + 0.5) * self.rw as f64 / self.edge as f64 - 0.5 }
    #[inline]
    fn y(self, iy: usize) -> f64 { self.y0 as f64 + (iy as f64 + 0.5) * self.rh as f64 / self.edge as f64 - 0.5 }

    fn proxy_half_extent(self, context: &Context, x: f64, y: f64) -> [f32; 2] {
        let dx = self.rw as f64 / (2.0 * self.edge as f64);
        let dy = self.rh as f64 / (2.0 * self.edge as f64);
        let left = context.output_to_warped_source(x - dx, y);
        let right = context.output_to_warped_source(x + dx, y);
        let top = context.output_to_warped_source(x, y - dy);
        let bottom = context.output_to_warped_source(x, y + dy);
        let a = &context.analysis;
        let span = |i: usize| (right[i] - left[i]).abs() + (bottom[i] - top[i]).abs();
        [
            (span(0) * 0.5 * a.proxy_width as f64 / a.source_width as f64) as f32,
            (span(1) * 0.5 * a.proxy_height as f64 / a.source_height as f64) as f32,
        ]
    }
}

fn sample_pair_grid(
    context: &Context, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
    sample_px: impl Fn(&SemanticPoint<'_>) -> (f32, f32) + Sync,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let grid = RoiGrid::new(rect, context.origin, edge);
    let (mut a, mut b) = (vec![0.0f32; edge * edge], vec![0.0f32; edge * edge]);
    a.par_chunks_exact_mut(edge).zip(b.par_chunks_exact_mut(edge))
        .enumerate().try_for_each(|(y, (ra, rb))| -> Result<()> {
            checkpoint()?;
            let py = grid.y(y);
            for x in 0..edge {
                let (va, vb) = sample_px(&context.semantic_point(grid.x(x), py));
                ra[x] = va;
                rb[x] = vb;
            }
            Ok(())
        })?;
    Ok((a, b))
}

#[inline]
fn sample_eyelid_semantics(point: &SemanticPoint<'_>, slot: usize) -> (f32, f32, f32, f32) {
    (
        point.mask(slot, Sem::FaceSkin as usize),
        point.mask(slot, Sem::EyeWhite as usize),
        point.mask(slot, Sem::Iris as usize),
        point.mask(slot, Sem::Brows as usize),
    )
}

#[inline]
pub(super) fn eyelid_crease_excluded(point: &SemanticPoint<'_>, slot: usize, max_sclera: f32, max_iris: f32) -> bool {
    let (face_skin, sclera, iris, brow) = sample_eyelid_semantics(point, slot);
    sclera > max_sclera || iris > max_iris || brow > 0.45 || face_skin < 0.15
}

#[inline]
fn eyelid_crease_keep(
    point: &SemanticPoint<'_>, slot: usize, base: f32, max_sclera: f32, max_iris: f32, eye_lo: f32,
) -> Option<f32> {
    let (face_skin, sclera, iris, brow) = sample_eyelid_semantics(point, slot);
    if sclera > max_sclera || iris > max_iris || brow > 0.45 || face_skin < 0.15 { return None; }
    let skin_pos = smoothstep(0.15, 0.50, face_skin);
    let eye_excl = smoothstep(eye_lo, max_sclera, sclera.max(iris));
    let brow_excl = smoothstep(0.18, 0.45, brow);
    Some(base * skin_pos * (1.0 - eye_excl) * (1.0 - brow_excl))
}

/// Training-aligned upper-eyelid crease soft elliptical arc band matching
/// `gen_eyelid_full_dataset.py` (`center=(128,135), axes=(56,25), 202..338 deg`,
/// dilated 21x13 + Gaussian sigma=4.5 in 256x256 space), aligned to the face eye axis
/// and gated away from sclera/iris/eyebrows.
pub(super) fn sample_eyelid_crease(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
) -> Result<Vec<f32>> {
    let grid = RoiGrid::new(rect, context.origin, edge);
    let [cos_a, sin_a] = context.eye_axis_in_output(roi.slot);
    let scale = edge as f32 / 256.0;
    let (cx, cy, ax, ay) = (edge as f32 * 0.5, edge as f32 * (135.0 / 256.0), 56.0 * scale, 25.0 * scale);
    let arc_pts: [[f32; 2]; 49] = std::array::from_fn(|k| {
        let rad = (202.0 + (338.0 - 202.0) * (k as f32 / 48.0)).to_radians();
        [ax * rad.cos(), ay * rad.sin()]
    });
    let (inv_rx, inv_ry) = (1.0 / (10.5 * scale).max(1.0), 1.0 / (6.5 * scale).max(1.0));
    let blur_r = (4.5 * scale).round().clamp(1.0, 8.0) as usize;
    let mut raw_arc = vec![0.0f32; edge * edge];
    raw_arc.par_chunks_exact_mut(edge).enumerate().try_for_each(|(y, row)| -> Result<()> {
        checkpoint()?;
        let (dy0, py) = ((y as f32 + 0.5) - cy, grid.y(y));
        for (x, dst) in row.iter_mut().enumerate() {
            let dx0 = (x as f32 + 0.5) - cx;
            let (lx, ly) = (dx0 * cos_a + dy0 * sin_a, -dx0 * sin_a + dy0 * cos_a);
            if lx.abs() > ax + 24.0 * scale || ly > 16.0 * scale || ly < -(ay + 24.0 * scale) { continue; }
            let best_e2 = arc_pts.iter().fold(f32::INFINITY, |acc, pt| {
                let (ex, ey) = ((lx - pt[0]) * inv_rx, (ly - pt[1]) * inv_ry);
                acc.min(ex * ex + ey * ey)
            });
            if best_e2 >= 4.0 { continue; }
            let point = context.semantic_point(grid.x(x), py);
            let Some(skin_keep) = eyelid_crease_keep(&point, roi.slot, 1.0, 0.18, 0.12, 0.04) else { continue };
            if skin_keep <= 1e-4 { continue; }
            let band = if best_e2 <= 1.0 { 1.0 } else {
                let d = best_e2.sqrt() - 1.0;
                (-0.5 * d * d * 2.2).exp()
            };
            *dst = (band * skin_keep).clamp(0.0, 1.0);
        }
        Ok(())
    })?;
    let mut mask = box_blur_gray_2d(&raw_arc, edge, blur_r);
    // Re-apply positive face-skin and hard sclera/iris/brow exclusion after blur.
    mask.par_chunks_exact_mut(edge).enumerate().try_for_each(|(y, row)| -> Result<()> {
        checkpoint()?;
        let py = grid.y(y);
        for (x, v) in row.iter_mut().enumerate() {
            let c = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
            if c < (1.0 / 255.0) { *v = 0.0; continue; }
            let point = context.semantic_point(grid.x(x), py);
            *v = eyelid_crease_keep(&point, roi.slot, c, 0.12, 0.08, 0.02).map_or(0.0, |g| {
                let g = g.clamp(0.0, 1.0);
                if g < (1.0 / 255.0) { 0.0 } else { g }
            });
        }
        Ok(())
    })?;
    Ok(mask)
}

/// Chest support and the separate black RGB cutout use the same crop.
pub(super) fn sample_clavicle(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    use crate::masks::hlf::fill_polygon_u8;
    use pm_ai::anatomy::lm194;
    let (mut skin, mut cutout) = sample_pair_grid(context, rect, edge, checkpoint, |point| {
        let (chest, owned) = point.clavicle_parts(roi.slot);
        (u8::from(chest) as f32, u8::from(!owned) as f32)
    })?;
    let mut jaws = vec![0u8; edge * edge];
    for slot in 0..context.slot_count() {
        if let Some(lm) = face_landmarks_in_roi(context, Roi { slot, ..roi }, rect, edge) {
            if let Some(jaw) = lm.get(lm194::JAW) {
                fill_polygon_u8(&mut jaws, edge, edge, jaw, 1);
            }
        }
    }
    for (i, value) in jaws.into_iter().enumerate() {
        if value != 0 {
            skin[i] = 0.0;
            cutout[i] = 1.0;
        }
    }
    // Gaussian 5x5, sigma=0, reflect101, then reapply the categorical veto.
    let mut tmp = vec![0.0; edge * edge];
    let last = edge - 1;
    let taps: Vec<_> = (0..edge).map(|i| {
        [-2, -1, 0, 1, 2].map(|d| {
            let j = (i as isize + d).unsigned_abs();
            if j > last { (2 * last).saturating_sub(j) } else { j }
        })
    }).collect();
    let filter = |[a, b, c, d, e]: [f32; 5]| (a + 4.0 * b + 6.0 * c + 4.0 * d + e) / 16.0;
    for (src, dst) in skin.chunks_exact(edge).zip(tmp.chunks_exact_mut(edge)) {
        for (x, v) in dst.iter_mut().enumerate() {
            *v = filter(taps[x].map(|i| src[i]));
        }
    }
    for (y, row) in skin.chunks_exact_mut(edge).enumerate() {
        checkpoint()?;
        let offsets = taps[y].map(|i| i * edge);
        for (x, v) in row.iter_mut().enumerate() {
            if *v > 0.0 {
                *v = (255.0 * filter(offsets.map(|i| tmp[i + x]))).round() / 255.0;
            }
        }
    }
    Ok((skin, cutout))
}

/// Preserve soft skin context as input. Hard cuts across a fold can remove its
/// prediction, so clothing and hair veto the decoded result before resampling.
pub(super) fn sample_armpit(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
) -> Result<Vec<f32>> {
    let grid = RoiGrid::new(rect, context.origin, edge);
    let center = edge / 5..edge * 4 / 5;
    let mut mask = vec![0.0; edge * edge];
    let exposed = mask.par_chunks_exact_mut(edge)
        .enumerate()
        .map(|(y, skin)| -> Result<usize> {
            checkpoint()?;
            let mut count = 0;
            for (x, value) in skin.iter_mut().enumerate() {
                let point = context.semantic_point(grid.x(x), grid.y(y));
                let face = point.mask(roi.slot, Sem::AllFace as usize);
                *value = point.mask(roi.slot, Sem::BodySkin as usize) * (1.0 - (1.25 * face).min(1.0));
                if center.contains(&y) && center.contains(&x) && *value > 50.0 / 255.0
                    && point.mask(roi.slot, Sem::WholePerson as usize) > 200.0 / 255.0
                {
                    count += 1;
                }
            }
            Ok(count)
        })
        .sum::<Result<usize>>()?;
    if exposed * 100 < center.len() * center.len() {
        mask.fill(0.0);
    }
    Ok(mask)
}

impl Context {
    /// Keep the dual-head model's input intact. Loose cuffs can be labeled
    /// as both hand and clothing even where the body score is high.
    pub(in crate::retouch::features) fn protect_body_neutral_cuffs(
        &self, slot: usize, rect: [u32; 4], edge: usize, delta: &mut [f32], checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        use pm_ai::body_parser::FineSemantic::{LeftHand, RightHand};
        if self.analysis.fine_masks[slot].is_none() {
            return Ok(());
        }
        let grid = RoiGrid::new(rect, self.origin, edge);
        delta.par_chunks_exact_mut(3 * edge).enumerate().try_for_each(|(y, row)| {
            checkpoint()?;
            let py = grid.y(y);
            for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                if rgb == [0.; 3] { continue; }
                let point = self.semantic_point(grid.x(x), py);
                let garment = point.mask(slot, Sem::Clothes as usize);
                // Fade only mixed hand/garment pixels, from the body support
                // floor to the garment veto used for covered extremities.
                if garment >= 0.05
                    && [LeftHand, RightHand].into_iter().any(|side| point.fine_mask(slot, side) >= 0.5)
                {
                    let keep = 1.0 - smoothstep(0.05, 0.10, garment);
                    for v in rgb { *v *= keep; }
                }
            }
            Ok(())
        })
    }

    /// The hand model was trained with the full body-skin plane. Preserve that
    /// input but reject corrections on other body parts inside a wrist crop.
    pub(in crate::retouch::features) fn protect_hand_neutral(
        &self, slot: usize, rect: [u32; 4], edge: usize, delta: &mut [f32], checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        use pm_ai::body_parser::FineSemantic::*;
        let grid = RoiGrid::new(rect, self.origin, edge);
        delta.par_chunks_exact_mut(edge * 3).enumerate().try_for_each(|(y, row)| -> Result<()> {
            checkpoint()?;
            for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                if rgb == [0.; 3] { continue; }
                let pt = self.semantic_point(grid.x(x), grid.y(y));
                // Missing or uncertain hand parsing can occur on small hands
                // and at the transition across the wrist.
                if pt.fine_mask(slot, LeftHand) + pt.fine_mask(slot, RightHand) >= 0.5 { continue; }
                if [Sem::NeckSkin, Sem::AllFace, Sem::Hair, Sem::Clothes, Sem::Background]
                    .into_iter().any(|s| pt.mask(slot, s as usize) >= 0.5)
                    || [LeftUpArm, RightUpArm, Torso, LeftUpLeg, RightUpLeg, LeftLowLeg, RightLowLeg]
                        .into_iter().any(|part| pt.fine_mask(slot, part) >= 0.5)
                {
                    rgb.fill(0.);
                }
            }
            Ok(())
        })
    }

    /// A wrist crop can include a bare thigh, neck or upper arm. Preserve
    /// BodySkin as the model input and restrict the decoded correction to
    /// the owner's hands and forearms before caching or upsampling it.
    pub(in crate::retouch::features) fn protect_hand_veins(
        &self, slot: usize, rect: [u32; 4], edge: usize, delta: &mut [f32], checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        use pm_ai::body_parser::FineSemantic::{LeftHand, LeftLowArm, RightHand, RightLowArm};
        let grid = RoiGrid::new(rect, self.origin, edge);
        let occluded = |i| {
            let px = self.slot_pixel(i, slot);
            f32::from([Sem::Clothes, Sem::AllFace, Sem::Hair].into_iter()
                .any(|part| px[part as usize] >= 128))
        };
        delta.par_chunks_exact_mut(3 * edge).enumerate().try_for_each(|(y, row)| {
            checkpoint()?;
            let py = grid.y(y);
            for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                if rgb.iter().all(|&v| v == 0.0) { continue; }
                let px = grid.x(x);
                let p = self.semantic_point(px, py);
                let limb = [LeftHand, LeftLowArm, RightHand, RightLowArm].into_iter()
                    .map(|part| p.fine_mask(slot, part)).sum::<f32>();
                if limb < 0.05 || p.mask(slot, Sem::WholePerson as usize) <= 128.0 / 255.0 {
                    rgb.fill(0.0);
                    continue;
                }
                // A bilinear tap spans a full grid step on each side. Count
                // intersecting proxy cells, including the half-cell at cuffs.
                let extent = grid.proxy_half_extent(self, px, py).map(|r| 2.0 * r + 0.5);
                if p.face_occlusion(&occluded, extent) >= 1.0 {
                    rgb.fill(0.0);
                }
            }
            Ok(())
        })
    }

    pub(in crate::retouch::features) fn protect_armpit(
        &self, roi: Roi, rect: [u32; 4], edge: usize, delta: &mut [f32], checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        let grid = RoiGrid::new(rect, self.origin, edge);
        let mut veto = vec![0.0; edge * edge];
        veto.par_chunks_exact_mut(edge).enumerate().try_for_each(|(y, row)| -> Result<()> {
            checkpoint()?;
            for (x, v) in row.iter_mut().enumerate() {
                let point = self.semantic_point(grid.x(x), grid.y(y));
                if !point.armpit_allowed(roi.slot) { *v = 1.0; }
            }
            Ok(())
        })?;
        // The canonical correction passes through two interpolation steps
        // on large photos. Cover both taps at hair and sleeve boundaries.
        for (rgb, block) in delta.chunks_exact_mut(3).zip(dilate_blur_2d(&veto, edge, 2, 0)) {
            if block > 0.0 { rgb.fill(0.0); }
        }
        Ok(())
    }
}

pub(super) fn sample_tattoo_body_skin(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    sample_pair_grid(context, rect, edge, checkpoint, |point| {
        let person = point.mask(roi.slot, Sem::WholePerson as usize);
        let clothes = point.mask(roi.slot, Sem::Clothes as usize);
        let hair = point.mask(roi.slot, Sem::Hair as usize);
        let face = point.mask(roi.slot, Sem::AllFace as usize);
        let body = point.mask(roi.slot, Sem::BodySkin as usize);
        let skin = (body * (1.0 - (face * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
        let excl = clothes.max(hair).max(face).max((1.0 - person.max(body)).clamp(0.0, 1.0));
        (skin, excl)
    })
}

/// Strictly fill interior enclosed black-ink holes inside naked body skin (`BodySkin \ AllFace`)
/// while never expanding into clothes, cuffs, hair, face, or background.
pub(super) fn tattoo_fill_ink_holes(mask: &[f32], tattoo_excl_roi: &[f32], edge: usize) -> Vec<f32> {
    let n = edge * edge;
    let (mut outside, mut queue) = (vec![false; n], VecDeque::with_capacity(edge * 4));
    let is_skin = |idx: usize| mask[idx] >= 0.22;
    let is_excl = |idx: usize| tattoo_excl_roi[idx] >= 0.32;
    for i in 0..n {
        let (x, y) = (i % edge, i / edge);
        if (x == 0 || y == 0 || x + 1 == edge || y + 1 == edge || is_excl(i)) && !is_skin(i) {
            outside[i] = true;
            queue.push_back(i);
        }
    }
    while let Some(idx) = queue.pop_front() {
        let (x, y) = (idx % edge, idx / edge);
        for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
            if nx < edge && ny < edge {
                let ni = ny * edge + nx;
                if !outside[ni] && !is_skin(ni) {
                    outside[ni] = true;
                    queue.push_back(ni);
                }
            }
        }
    }
    let (mut is_hole, mut filled) = (vec![false; n], mask.to_vec());
    for i in 0..n {
        if !is_skin(i) && !outside[i] && !is_excl(i) { is_hole[i] = true; filled[i] = 1.0; }
    }
    let closed = dilate_blur_2d(&filled, edge, 2, 1);
    (0..n).map(|i| {
        let excl = tattoo_excl_roi[i];
        if excl >= 0.25 { return 0.0; }
        let cand = if is_hole[i] { 1.0 } else if !outside[i] && mask[i] == 0.0 { closed[i] } else { mask[i] };
        let v = (cand * (1.0 - (excl / 0.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
        if v < (1.0 / 255.0) { 0.0 } else { v }
    }).collect()
}

pub(super) struct MakeupRemovalChannels {
    all_face: Vec<f32>,
    strict_prot: Vec<f32>,
    eyes_slit: Vec<f32>,
    hair: Vec<f32>,
    open_eye_px: usize,
}

/// Keep cheeks, brows and lips as targets. The portrait's makeup protection
/// switch does not apply to removal, but anatomy and occluders stay protected.
pub(super) fn sample_makeup_removal(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    checkpoint: Checkpoint<'_>,
) -> Result<MakeupRemovalChannels> {
    let grid = RoiGrid::new(rect, context.origin, edge);
    let n = edge * edge;
    let mut all_face = vec![0.0f32; n];
    let mut strict_prot = vec![0.0f32; n];
    let mut eyes_slit = vec![0.0f32; n];
    let mut hair = vec![0.0f32; n];
    let open_eye_px = std::sync::atomic::AtomicUsize::new(0);
    all_face
        .par_chunks_exact_mut(edge)
        .zip(strict_prot.par_chunks_exact_mut(edge))
        .zip(eyes_slit.par_chunks_exact_mut(edge))
        .zip(hair.par_chunks_exact_mut(edge))
        .enumerate()
        .try_for_each(|(y, (((af_r, sp_r), es_r), hr_r))| -> Result<()> {
            checkpoint()?;
            let py = grid.y(y);
            let mut row_open = 0usize;
            for x in 0..edge {
                let pt = context.semantic_point(grid.x(x), py);
                let ew = pt.mask(roi.slot, Sem::EyeWhite as usize);
                let ir = pt.mask(roi.slot, Sem::Iris as usize);
                if ew + ir >= 0.30 {
                    row_open += 1;
                }
                af_r[x] = pt.mask(roi.slot, Sem::AllFace as usize);
                sp_r[x] = ew
                    .max(ir)
                    .max(pt.mask(roi.slot, Sem::Teeth as usize))
                    .max(pt.mask(roi.slot, Sem::OralCavity as usize));
                es_r[x] = pt.mask(roi.slot, Sem::Eyes as usize);
                hr_r[x] = pt.mask(roi.slot, Sem::Hair as usize);
            }
            if row_open > 0 {
                open_eye_px.fetch_add(row_open, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        })?;
    Ok(MakeupRemovalChannels {
        all_face,
        strict_prot,
        eyes_slit,
        hair,
        open_eye_px: open_eye_px.into_inner(),
    })
}

impl Context {
    /// A body correction is sampled by four neighboring taps in the compositor.
    /// Do not let a tap contribute to a protected pixel just outside the skin.
    /// Keep the soft conditioning mask unchanged for the affine prediction.
    pub(in crate::retouch::features) fn protect_body_unify(
        &self, slot: usize, rect: [u32; 4], edge: usize, delta: &mut [f32], checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        let grid = RoiGrid::new(rect, self.origin, edge);
        // Another subject's garment can cover the target arm or leg. The
        // two owners have independent confidence planes at overlap pixels.
        let [l, t, r, b] = self.raw_bounds[slot][2];
        let others: Vec<_> = self.raw_bounds.iter().take(self.slot_count()).enumerate().filter_map(|(s, bounds)| {
            let overlaps = bounds.iter().any(|&[x0, y0, x1, y1]| {
                x0 < r && y0 < b && x1 > l && y1 > t
            });
            (s != slot && overlaps).then_some(s)
        }).collect();
        // Include the parser's bilinear support when two people's silhouettes
        // touch. A weak owner on the far side can still blend into the seam.
        let parser_cell = self.analysis.proxy_width.max(self.analysis.proxy_height).div_ceil(512) as f32;
        let bystander = |i| f32::from(others.iter().any(|&s| {
            self.slot_pixel(i, s)[Sem::WholePerson as usize] >= 21
        }));
        let protected = |i| {
            let px = self.slot_pixel(i, slot);
            // The dense bank stores the global background in slot zero.
            let background = self.background.get(i).copied()
                .unwrap_or_else(|| self.slot_pixel(i, 0)[Sem::Background as usize]);
            let outside = background.max(px[Sem::Clothes as usize])
                .max(px[Sem::Hair as usize]).max(px[Sem::AllFace as usize]);
            f32::from(outside >= 128)
        };
        // Fade the body field on the neck side of the jaw. Scale the
        // five-pixel overlap radius to the deployed model's input grid.
        let mut jaw = vec![0.0; edge * edge];
        jaw.par_chunks_exact_mut(edge).enumerate().try_for_each(|(y, row)| -> Result<()> {
            checkpoint()?;
            for (x, value) in row.iter_mut().enumerate() {
                *value = self.mask(grid.x(x), grid.y(y), slot, Sem::AllFace as usize);
            }
            Ok(())
        })?;
        let radius = (5 * edge + 384) / 768;
        let jaw = dilate_blur_2d(&jaw, edge, radius, radius);
        delta.par_chunks_exact_mut(edge * 3).enumerate().try_for_each(|(y, row)| {
            checkpoint()?;
            for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                if rgb.iter().all(|v| *v == 0.0) { continue; }
                let (px, py) = (grid.x(x), grid.y(y));
                // The bilinear kernel has a one-cell radius on either axis.
                let extent = grid.proxy_half_extent(self, px, py).map(|v| v * 2.0);
                let point = self.semantic_point(px, py);
                let mut veto = point.face_occlusion(&protected, extent);
                if point.mask(slot, Sem::NeckSkin as usize) > 0.0 {
                    veto = veto.max(smoothstep(0.0, 1.0, jaw[y * edge + x]));
                }
                if veto < 1.0 && !others.is_empty() {
                    veto = veto.max(point.face_occlusion(&bystander, extent.map(|v| v + parser_cell)));
                }
                if veto > 0.0 {
                    for channel in rgb { *channel *= 1.0 - veto; }
                }
            }
            Ok(())
        })
    }

    /// The hand veto is deliberately binary. Fade the tone field on its skin
    /// side before compositing so the margin cannot leave a hard colour step.
    pub(in crate::retouch::features) fn feather_unify_hands(
        &self, slot: usize, rect: [u32; 4], edge: usize, delta: &mut [f32], checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        let Some(hands) = hand_guard_with_margin(self, slot, checkpoint, 1)? else {
            return Ok(());
        };
        let grid = RoiGrid::new(rect, self.origin, edge);
        let mut hard = vec![0.; edge * edge];
        hard.par_chunks_exact_mut(edge).enumerate().try_for_each(|(y, row)| -> Result<()> {
            checkpoint()?;
            for (x, value) in row.iter_mut().enumerate() {
                let pt = self.semantic_point(grid.x(x), grid.y(y));
                if pt.face_occlusion(&hands, [0.; 2]) > f32::from(HAND_CUTOFF) / 255. {
                    *value = 1.;
                }
            }
            Ok(())
        })?;
        // Scale the 7-pixel radius of the 384² parsing field to the ROI.
        // Dilation offsets the blur inward so the veto core stays intact.
        let radius = (7 * edge).div_ceil(384);
        let fade = dilate_blur_2d(&hard, edge, radius, radius);
        for (rgb, amount) in delta.chunks_exact_mut(3).zip(fade) {
            if amount > 0. {
                let keep = 1. - smoothstep(0., 1., amount);
                for v in rgb { *v *= keep; }
            }
        }
        Ok(())
    }

    /// The model was trained with separate input support and target protection.
    /// Keep the original soft input: changing it can weaken adjacent lipstick.
    /// Apply the target veto only to the inferred delta, back in canvas order.
    pub(in crate::retouch::features) fn protect_makeup_removal(
        &self, slot: usize, rect: [u32; 4], edge: usize, delta: &mut [f32],
    ) {
        use pm_ai::body_parser::FineSemantic::{EyeGlasses, LeftHand, RightHand};
        let grid = RoiGrid::new(rect, self.origin, edge);
        let mut veto = vec![0.0; edge * edge];
        let mut glasses = vec![0.0; edge * edge];
        veto.par_chunks_exact_mut(edge)
            .zip(glasses.par_chunks_exact_mut(edge))
            .enumerate()
            .for_each(|(y, (guard, lens))| {
                let py = grid.y(y);
                for x in 0..edge {
                    let point = self.semantic_point(grid.x(x), py);
                    // AllFace includes glasses and can overlap any subject's hands.
                    let protected = [Sem::Eyes, Sem::EyeWhite, Sem::Iris, Sem::Teeth, Sem::OralCavity, Sem::Hair]
                        .into_iter().any(|s| point.mask(slot, s as usize) >= 0.25)
                        || (0..self.slot_count()).any(|owner| {
                            point.fine_mask(owner, LeftHand) >= 0.25
                                || point.fine_mask(owner, RightHand) >= 0.25
                        });
                    guard[x] = f32::from(protected);
                    lens[x] = f32::from((0..self.slot_count())
                        .any(|owner| point.fine_mask(owner, EyeGlasses) > 0.10));
                }
            });
        // Where a hand or hair crosses a wire frame the parser can lose the rim.
        // Match skin texture's 4% margin only on ambiguous skin. Keep the lip,
        // brow and confident cheek support outside the ordinary lens margin.
        if glasses.contains(&1.0) {
            let margin = dilate_blur_2d(&glasses, edge, (edge * 4).div_ceil(100), 0);
            veto.par_iter_mut().enumerate().for_each(|(i, blocked)| {
                if margin[i] == 0.0 || *blocked > 0.0 { return; }
                let point = self.semantic_point(grid.x(i % edge), grid.y(i / edge));
                if point.mask(slot, Sem::FaceSkin as usize) < 253.0 / 255.0
                    && point.mask(slot, Sem::Brows as usize) < 0.25
                    && point.mask(slot, Sem::Lips as usize) < 0.25
                {
                    *blocked = 1.0;
                }
            });
        }
        // Protect one bilinear tap on anatomy. The parser groups lens and frame;
        // extend that plane separately, following the eye-bag rim at 384 scale.
        let rim = (4 * edge + 192) / 384;
        let (guard, frame) = rayon::join(
            || dilate_blur_2d(&veto, edge, 1, 0),
            || dilate_blur_2d(&glasses, edge, rim, 1),
        );
        for (i, rgb) in delta.chunks_exact_mut(3).enumerate() {
            if guard[i] > 0.0 || frame[i] >= 1.0 {
                rgb.fill(0.0);
            } else if frame[i] > 0.0 {
                for c in rgb { *c *= 1.0 - frame[i]; }
            }
        }
    }
}

pub(super) fn build_makeup_removal_mask(ch: &MakeupRemovalChannels, edge: usize) -> Vec<f32> {
    let n = edge * edge;
    let open_thr = ((160.0 * (edge as f64 / 512.0).powi(2)).round() as usize).max(16);
    let closed_eyes = ch.open_eye_px < open_thr;
    let ((strict_dil, hair_prot), eyes_dil) = rayon::join(
        || {
            rayon::join(
                || dilate_blur_2d(&ch.strict_prot, edge, 2, 1),
                || dilate_blur_2d(&ch.hair, edge, 1, 1),
            )
        },
        || {
            if closed_eyes {
                Some(dilate_blur_2d(&ch.eyes_slit, edge, 4, 2))
            } else {
                None
            }
        },
    );
    (0..n)
        .map(|i| {
            let mut excl = (strict_dil[i] * 1.25).clamp(0.0, 1.0);
            let eye_excl = match &eyes_dil {
                Some(ed) => (ed[i] * 1.20).clamp(0.0, 1.0),
                None => (ch.eyes_slit[i] * 0.90).clamp(0.0, 1.0),
            };
            excl = excl.max(eye_excl);
            let v = (ch.all_face[i] * (1.0 - excl) * (1.0 - hair_prot[i].clamp(0.0, 1.0)))
                .clamp(0.0, 1.0);
            if v < (1.0 / 255.0) { 0.0 } else { v }
        })
        .collect()
}

pub(super) fn sample_prot_dilation(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let guard_accessories = matches!(roi.mode, MaskMode::FaceSkinNoMakeupProtect | MaskMode::StrictMole);
    let restore_moles = roi.mode == MaskMode::StrictMole
        && face_landmarks_in_roi(context, roi, rect, edge).is_some();
    let sample = |point: &SemanticPoint<'_>| {
        // The background plane is global (slot zero on a dense page). A
        // face-like pattern on a poster can have weak FaceSkin support too.
        if guard_accessories && point.mask(0, Sem::Background.as_usize()) >= 0.5 {
            return (0.0, 1.0);
        }
        let mut skin = point.mask(roi.slot, roi.semantic).clamp(0.0, 1.0);
        if restore_moles {
            // The auxiliary lash classifier also responds to dark spots below
            // the eye. The full face plane retains those holes. Restore the
            // parser contribution before excluding organs, lashes and occluders.
            let face = point.mask(roi.slot, Sem::AllFace.as_usize());
            skin = skin.max((3.0 * (face - 100.0 / 255.0)).min(face));
        }
        (skin, point.protection(roi.slot))
    };
    let standard = || -> Result<_> {
        let (skin, prot) = sample_pair_grid(context, rect, edge, checkpoint, sample)?;
        Ok((skin, prot, Vec::new()))
    };
    if !guard_accessories && roi.mode != MaskMode::BlemishVisibleEyeSafe { return standard(); }
    let [l, t, r, b] = context.raw_bounds[roi.slot][1];
    if r <= l || b <= t { return standard(); }
    let grid = RoiGrid::new(rect, context.origin, edge);
    // Reuse local scale along warped rows for both the proxy read bounds and each model cell.
    const STEP: usize = 16;
    let columns = edge.div_ceil(STEP);
    let mut extents = vec![[0.0; 2]; columns * edge];
    extents.par_chunks_exact_mut(columns).enumerate().try_for_each(|(y, row)| -> Result<()> {
        checkpoint()?;
        for (i, extent) in row.iter_mut().enumerate() {
            let x = (i * STEP + STEP / 2).min(edge - 1);
            *extent = grid.proxy_half_extent(context, grid.x(x), grid.y(y));
        }
        Ok(())
    })?;
    // Read one model and one standard-canvas interpolation footprint, plus the proxy neighbor.
    let support = 2.0 * (1.0 + edge as f32 / grid.rw.min(grid.rh) as f32);
    let pad = |axis: usize| {
        let half = extents.iter().map(|v| v[axis]).fold(0.0, f32::max);
        ((half * support).ceil() as usize).saturating_add(1)
    };
    let (dx, dy) = (pad(0), pad(1));
    let w = context.analysis.proxy_width as usize;
    let h = context.analysis.proxy_height as usize;
    let (l, t) = (l.saturating_sub(dx), t.saturating_sub(dy));
    let (r, b) = (r.saturating_add(dx).min(w), b.saturating_add(dy).min(h));
    let candidates = context.face_occluders([l, t, r, b]);
    if candidates.is_empty() { return standard(); }
    // Compensate for coarser fingertip contours on the body parser grid.
    // Keep thin spectacle frames at the same cutoff as the glasses stage.
    let (hands, glasses) = if guard_accessories {
        // Plumping and tone correction project skin onto the model grid and
        // then resample the delta. Reserve the adjacent hand-parser cell.
        let extra = usize::from(roi.mode == MaskMode::FaceSkinNoMakeupProtect);
        (hand_guard_with_margin(context, roi.slot, checkpoint, extra)?,
         glasses_guard(context, roi.slot, checkpoint)?)
    } else {
        (None, None)
    };
    let mut proxy = vec![0.0; (r - l) * (b - t)];
    proxy.par_chunks_exact_mut(r - l).enumerate().try_for_each(|(y, row)| -> Result<()> {
        checkpoint()?;
        for (x, value) in row.iter_mut().enumerate() {
            let p = (t + y) * w + l + x;
            *value = if hands.as_ref().is_some_and(|f| f(p) > f32::from(HAND_CUTOFF) / 255.)
                || glasses.as_ref().is_some_and(|f| f(p) > f32::from(GLASSES_CUTOFF) / 255.)
            {
                1.0
            } else {
                context.face_occlusion_pixel(roi.slot, &candidates, p)
            };
        }
        Ok(())
    })?;
    if !proxy.iter().any(|&v| v > 0.0) { return standard(); }
    let coverage = |p: usize| {
        let (x, y) = (p % w, p / w);
        if x < l || x >= r || y < t || y >= b { return 0.0; }
        proxy[(y - t) * (r - l) + x - l]
    };
    let mut skin = vec![0.0; edge * edge];
    let mut prot = vec![0.0; edge * edge];
    let mut occlusion = vec![0.0; edge * edge];
    skin.par_chunks_exact_mut(edge).zip(prot.par_chunks_exact_mut(edge))
        .zip(occlusion.par_chunks_exact_mut(edge)).enumerate()
        .try_for_each(|(y, ((s, p), o))| -> Result<()> {
            checkpoint()?;
            let py = grid.y(y);
            for x in 0..edge {
                let half_extent = extents[y * columns + x / STEP];
                let point = context.semantic_point(grid.x(x), py);
                (s[x], p[x]) = sample(&point);
                // Zero skin can still border an allowed sample during bilinear compositing.
                o[x] = point.face_occlusion(&coverage, half_extent);
            }
            Ok(())
        })?;
    Ok((skin, prot, occlusion))
}

fn protect_occlusion(occlusion: &[f32], rect: [u32; 4], edge: usize) -> Vec<f32> {
    if !occlusion.iter().any(|&p| p > 0.0) { return Vec::new(); }
    let mut protected = dilate_blur_2d(occlusion, edge, 1, 0);
    let [l, t, r, b] = rect;
    let (rw, rh) = ((r - l) as usize, (b - t) as usize);
    if edge > rw.max(rh) {
        // HD subtracts a second bilinear sample via the standard canvas. Protect just its taps.
        let canvas_taps = |i: usize, size: usize| {
            let start = i as f64 * size as f64 / edge as f64 - 0.5;
            let end = (i + 1) as f64 * size as f64 / edge as f64 - 0.5;
            start.floor() as usize..=(end.ceil() as usize).min(size - 1)
        };
        let model_taps = |i: usize, size: usize| {
            let p = (i as f64 + 0.5) * edge as f64 / size as f64 - 0.5;
            [p.floor() as usize, p.ceil() as usize]
        };
        for (i, &p) in occlusion.iter().enumerate() {
            if p < 1.0 { continue; }
            for cy in canvas_taps(i / edge, rh) {
                for cx in canvas_taps(i % edge, rw) {
                    for y in model_taps(cy, rh) {
                        for x in model_taps(cx, rw) { protected[y * edge + x] = 1.0; }
                    }
                }
            }
        }
    }
    protected
}

pub(super) fn apply_prot_dilation(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, raw_skin: &[f32], raw_prot: &[f32],
    occlusion: &[f32],
) -> Vec<f32> {
    let strict = roi.mode == MaskMode::StrictMole;
    let eye_safe = roi.mode == MaskMode::BlemishVisibleEyeSafe;
    let occlusion = protect_occlusion(occlusion, rect, edge);
    // Scale morphology radii proportionally with model edge so 1024px stages keep full physical protection width.
    let edge_scale = (edge as f32 / 512.0).max(1.0);
    let dil_r = (3.0 * edge_scale).round() as usize;
    let blur_r = (2.0 * edge_scale).round() as usize;
    let prot_dil = dilate_blur_2d(raw_prot, edge, dil_r, blur_r);
    let lm_prot = if strict || eye_safe {
        face_landmarks_in_roi(context, roi, rect, edge).map(|lm| {
            if strict {
                let mut organs = rasterize_strict_mole_landmark_protection(&lm, edge);
                let lashes = rasterize_eyelash_rim_protection(&lm, edge);
                // A small face also goes through the standard-canvas downsample
                // on its way to HD. Cover the extra interpolation footprint only
                // on that path, keeping full-size under-eye spots editable.
                let [l, t, r, b] = rect;
                let lashes = if edge > (r - l).max(b - t) as usize {
                    dilate_blur_2d(&lashes, edge, dil_r, blur_r)
                } else {
                    lashes
                };
                for (organ, lash) in organs.iter_mut().zip(lashes) {
                    *organ = organ.max(lash);
                }
                organs
            } else {
                rasterize_eyelash_rim_protection(&lm, edge)
            }
        })
    } else {
        None
    };
    let scale = if strict { 1.38 } else { 1.35 };
    (0..edge * edge).map(|i| {
        let lash_rim = lm_prot.as_ref().map_or(0.0, |v| v[i]);
        // Keep the central eye and lash exclusion exact. The mole endpoint
        // takes continuous organ confidence: near-lip spots can have weak lip
        // probability without belonging to the lip itself.
        if (eye_safe || strict) && lash_rim >= 0.35 {
            return 0.0;
        }
        if eye_safe && (prot_dil[i] >= 0.30 || raw_prot[i] >= 0.30) {
            return 0.0;
        }
        let p_seg = (prot_dil[i] * scale).clamp(0.0, 1.0);
        let p = p_seg.max(lash_rim);
        let p = if strict { p.max(2.0 * raw_prot[i]) } else { p };
        let p = p.max(occlusion.get(i).copied().unwrap_or(0.0));
        let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
        if v < (1.0 / 255.0) { 0.0 } else { v }
    }).collect()
}

pub(super) fn sample_standard_or_sclera(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let grid = RoiGrid::new(rect, context.origin, edge);
    let is_eye_sclera = roi.mode == MaskMode::EyeSclera;
    let mut mask = vec![0.0f32; edge * edge];
    let fill_row = |y: usize, row: &mut [f32], mut preserve: Option<&mut [f32]>| -> Result<()> {
        checkpoint()?;
        let py = grid.y(y);
        for (x, value) in row.iter_mut().enumerate() {
            let px = grid.x(x);
            if is_eye_sclera {
                let pt = context.semantic_point(px, py);
                let excl = pt.mask(roi.slot, Sem::FaceSkin as usize)
                    .max(pt.mask(roi.slot, Sem::Hair as usize))
                    .max(pt.mask(roi.slot, Sem::Brows as usize))
                    .max(pt.mask(roi.slot, Sem::Background as usize));
                let (gate, core) = eye_sclera_and_iris_core(
                    pt.mask(roi.slot, Sem::EyeWhite as usize), pt.mask(roi.slot, Sem::Iris as usize), excl,
                );
                *value = gate;
                if let Some(p) = preserve.as_deref_mut() { p[x] = core; }
            } else {
                *value = context.allowed(px, py, roi);
                if let Some(p) = preserve.as_deref_mut() {
                    p[x] = context.mask(px, py, roi.slot, Sem::Iris as usize);
                }
            }
        }
        Ok(())
    };
    let preserved = if roi.iris {
        let mut preserved = vec![0.0f32; edge * edge];
        mask.par_chunks_exact_mut(edge).zip(preserved.par_chunks_exact_mut(edge))
            .enumerate().try_for_each(|(y, (row, preserve))| fill_row(y, row, Some(preserve)))?;
        preserved
    } else {
        mask.par_chunks_exact_mut(edge).enumerate().try_for_each(|(y, row)| fill_row(y, row, None))?;
        Vec::new()
    };
    Ok((mask, preserved))
}
