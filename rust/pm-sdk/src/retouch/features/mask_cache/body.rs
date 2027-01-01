//! Body and garment boundaries. Conditioning and output protection are separate.
use super::{grid::RoiGrid, Checkpoint, MaskRequest};
use crate::retouch::dsp::{dilate_blur_2d, smoothstep};
use crate::retouch::features::{
    bounds::BoundsClass,
    occlusion::{hand_guard_with_margin, proxy_margin, HAND_CUTOFF},
    Context, Roi,
};
use crate::retouch::guards::face_landmarks_in_roi;
use anyhow::Result;
use pm_ai::body_parser::LocalToneSemantic as Sem;
use rayon::prelude::*;

/// Chest support and the separate black RGB cutout use the same crop.
pub(super) fn sample_clavicle(request: MaskRequest<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
    let MaskRequest {
        context,
        roi,
        rect,
        edge,
        checkpoint,
    } = request;
    use crate::masks::hlf::fill_polygon_u8;
    use pm_ai::anatomy::lm194;
    let (mut skin, mut cutout) = request.sample_pair(|point| {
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
    let taps: Vec<_> = (0..edge)
        .map(|i| {
            [-2, -1, 0, 1, 2].map(|d| {
                let j = (i as isize + d).unsigned_abs();
                if j > last {
                    (2 * last).saturating_sub(j)
                } else {
                    j
                }
            })
        })
        .collect();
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
pub(super) fn sample_armpit(request: MaskRequest<'_>) -> Result<Vec<f32>> {
    let MaskRequest {
        context,
        roi,
        edge,
        checkpoint,
        ..
    } = request;
    let grid = request.grid();
    let center = edge / 5..edge * 4 / 5;
    let mut mask = vec![0.0; edge * edge];
    let exposed = mask
        .par_chunks_exact_mut(edge)
        .enumerate()
        .map(|(y, skin)| -> Result<usize> {
            checkpoint()?;
            let mut count = 0;
            for (x, value) in skin.iter_mut().enumerate() {
                let point = context.semantic_point(grid.x(x), grid.y(y));
                let face = point.mask(roi.slot, Sem::AllFace as usize);
                *value =
                    point.mask(roi.slot, Sem::BodySkin as usize) * (1.0 - (1.25 * face).min(1.0));
                if center.contains(&y)
                    && center.contains(&x)
                    && *value > 50.0 / 255.0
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
        &self,
        slot: usize,
        rect: [u32; 4],
        edge: usize,
        delta: &mut [f32],
        checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        use pm_ai::body_parser::FineSemantic::{LeftHand, RightHand};
        if self.analysis.fine_masks[slot].is_none() {
            return Ok(());
        }
        let grid = RoiGrid::new(rect, self.origin, edge);
        grid.visit_delta(self, delta, checkpoint, |_, _, point, rgb| {
            let garment = point.mask(slot, Sem::Clothes as usize);
            // Fade only mixed hand/garment pixels, from the body support
            // floor to the garment veto used for covered extremities.
            if garment >= 0.05
                && [LeftHand, RightHand]
                    .into_iter()
                    .any(|side| point.fine_mask(slot, side) >= 0.5)
            {
                let keep = 1.0 - smoothstep(0.05, 0.10, garment);
                for v in rgb {
                    *v *= keep;
                }
            }
        })
    }

    pub(in crate::retouch::features) fn protect_armpit(
        &self,
        roi: Roi,
        rect: [u32; 4],
        edge: usize,
        delta: &mut [f32],
        checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        let grid = RoiGrid::new(rect, self.origin, edge);
        let mut veto = vec![0.0; edge * edge];
        veto.par_chunks_exact_mut(edge)
            .enumerate()
            .try_for_each(|(y, row)| -> Result<()> {
                checkpoint()?;
                for (x, v) in row.iter_mut().enumerate() {
                    let point = self.semantic_point(grid.x(x), grid.y(y));
                    if !point.armpit_allowed(roi.slot) {
                        *v = 1.0;
                    }
                }
                Ok(())
            })?;
        // The canonical correction passes through two interpolation steps
        // on large photos. Cover both taps at hair and sleeve boundaries.
        for (rgb, block) in delta
            .chunks_exact_mut(3)
            .zip(dilate_blur_2d(&veto, edge, 2, 0))
        {
            if block > 0.0 {
                rgb.fill(0.0);
            }
        }
        Ok(())
    }

    /// A body correction is sampled by four neighboring taps in the compositor.
    /// Do not let a tap contribute to a protected pixel just outside the skin.
    /// Keep the soft conditioning mask unchanged for the affine prediction.
    pub(in crate::retouch::features) fn protect_body_unify(
        &self,
        slot: usize,
        rect: [u32; 4],
        edge: usize,
        delta: &mut [f32],
        checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        let grid = RoiGrid::new(rect, self.origin, edge);
        // Another subject's garment can cover the target arm or leg. The
        // two owners have independent confidence planes at overlap pixels.
        let [l, t, r, b] = self.owner_bounds[slot].rect(BoundsClass::BodySkin).edges();
        let others: Vec<_> = self
            .owner_bounds
            .iter()
            .filter_map(|bounds| {
                let s = bounds.slot();
                let overlaps = bounds
                    .iter()
                    .any(|[x0, y0, x1, y1]| x0 < r && y0 < b && x1 > l && y1 > t);
                (s != slot && overlaps).then_some(s)
            })
            .collect();
        // Include the parser's bilinear support when two people's silhouettes
        // touch. A weak owner on the far side can still blend into the seam.
        let parser_cell = proxy_margin(self, 1) as f32;
        let bystander = |i| {
            f32::from(
                others
                    .iter()
                    .any(|&s| self.slot_pixel(i, s)[Sem::WholePerson as usize] >= 21),
            )
        };
        let protected = |i| {
            let px = self.slot_pixel(i, slot);
            // The dense bank stores the global background in slot zero.
            let background = self
                .background
                .get(i)
                .copied()
                .unwrap_or_else(|| self.slot_pixel(i, 0)[Sem::Background as usize]);
            let outside = background
                .max(px[Sem::Clothes as usize])
                .max(px[Sem::Hair as usize])
                .max(px[Sem::AllFace as usize]);
            f32::from(outside >= 128)
        };
        // Fade the body field on the neck side of the jaw. Scale the
        // five-pixel overlap radius to the deployed model's input grid.
        let mut jaw = vec![0.0; edge * edge];
        jaw.par_chunks_exact_mut(edge)
            .enumerate()
            .try_for_each(|(y, row)| -> Result<()> {
                checkpoint()?;
                for (x, value) in row.iter_mut().enumerate() {
                    *value = self.mask(grid.x(x), grid.y(y), slot, Sem::AllFace as usize);
                }
                Ok(())
            })?;
        let radius = (5 * edge + 384) / 768;
        let jaw = dilate_blur_2d(&jaw, edge, radius, radius);
        grid.visit_delta(self, delta, checkpoint, |index, [px, py], point, rgb| {
            // The bilinear kernel has a one-cell radius on either axis.
            let extent = grid.proxy_half_extent(self, px, py).map(|v| v * 2.0);
            let mut veto = point.face_occlusion(&protected, extent);
            if point.mask(slot, Sem::NeckSkin as usize) > 0.0 {
                veto = veto.max(smoothstep(0.0, 1.0, jaw[index]));
            }
            if veto < 1.0 && !others.is_empty() {
                veto = veto.max(point.face_occlusion(&bystander, extent.map(|v| v + parser_cell)));
            }
            if veto > 0.0 {
                for channel in rgb {
                    *channel *= 1.0 - veto;
                }
            }
        })
    }

    /// The hand veto is deliberately binary. Fade the tone field on its skin
    /// side before compositing so the margin cannot leave a hard colour step.
    pub(in crate::retouch::features) fn feather_unify_hands(
        &self,
        slot: usize,
        rect: [u32; 4],
        edge: usize,
        delta: &mut [f32],
        checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        let Some(hands) = hand_guard_with_margin(self, slot, checkpoint, 1)? else {
            return Ok(());
        };
        let grid = RoiGrid::new(rect, self.origin, edge);
        let mut hard = vec![0.; edge * edge];
        hard.par_chunks_exact_mut(edge)
            .enumerate()
            .try_for_each(|(y, row)| -> Result<()> {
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
                for v in rgb {
                    *v *= keep;
                }
            }
        }
        Ok(())
    }
}
