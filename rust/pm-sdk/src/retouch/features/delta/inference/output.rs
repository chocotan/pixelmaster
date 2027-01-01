//! Restore canvas-space support in two phases. Protect raw model output
//! before sharing the wrinkle result, then refine each consumer independently.
use super::*;
use crate::retouch::features::{hair_gloss, stretch_marks};
use crate::retouch::refiners::refine_stage_delta;

impl PreparedRoi {
    pub(super) fn protect_raw(
        &self,
        cache: &Cache,
        request: &RoiRequest<'_>,
        delta: &mut [f32],
    ) -> Result<()> {
        let edge = request.edge;
        let check = || request.cancel.check();
        let ctx = cache.features.as_ref();
        match request.stage {
            StageId::HandVeins => ctx.context("missing hand geometry")?.protect_hand_veins(
                self.roi.slot,
                self.rect,
                edge,
                delta,
                &check,
            )?,
            StageId::HandNeutral => ctx
                .context("missing hand neutral geometry")?
                .protect_hand_neutral(self.roi.slot, self.rect, edge, delta, &check)?,
            StageId::BodyNeutralGray => ctx
                .context("missing body neutral geometry")?
                .protect_body_neutral_cuffs(self.roi.slot, self.rect, edge, delta, &check)?,
            StageId::ArmpitFold => ctx
                .context("missing armpit geometry")?
                .protect_armpit(self.roi, self.rect, edge, delta, &check)?,
            StageId::FaceSkinUnify => ctx
                .context("missing face unification geometry")?
                .feather_unify_hands(self.roi.slot, self.rect, edge, delta, &check)?,
            _ => {}
        }
        Ok(())
    }

    fn refine(
        &self,
        cache: &Cache,
        request: &RoiRequest<'_>,
        delta: &mut [f32],
    ) -> Result<Option<Vec<f32>>> {
        let context = cache
            .features
            .as_ref()
            .context("missing feature mask context")?;
        let stage = request.stage;
        let edge = request.edge;
        let roi = self.roi;
        let rect = self.rect;
        let input = self.input.pixels();
        let mask = self.mask_ref.mask_512.pixels();
        let refined = refine_stage_delta(stage, context, roi, rect, edge, input, mask, delta);
        match stage {
            StageId::FaceMole => {
                use crate::retouch::guards::anatomy::{
                    face_landmarks_in_roi, preserve_mole_contours,
                };
                if let Some(lm) = face_landmarks_in_roi(context, roi, rect, edge) {
                    preserve_mole_contours(&lm, input, delta, edge, rect);
                }
                qyg_hd_glint::cap_quzhi_canonical_overshoot(input, delta, edge);
            }
            StageId::MakeupRemoval => context.protect_makeup_removal(roi.slot, rect, edge, delta),
            StageId::StretchMarks => stretch_marks::protect_cast_shadows(input, mask, delta, edge),
            StageId::TattooRemove => context.protect_tattoo(roi.slot, rect, mask, delta, edge),
            StageId::HairGloss => hair_gloss::restore_luma(delta),
            StageId::HairPart => context.protect_hair_part(roi, rect, edge, delta),
            StageId::HairColPos | StageId::HairColNeg => {
                context.protect_hair_color(roi, rect, edge, delta)
            }
            _ => {}
        }
        context
            .check_projection()
            .with_context(|| format!("局部特征 {} 不适用于当前几何", stage.component_id()))?;
        Ok(refined)
    }

    /// Publish only complete, protected material. Earlier entries survive a failed batch.
    pub(super) fn freeze(
        self,
        cache: &Cache,
        request: &RoiRequest<'_>,
        prediction: Prediction,
        completed: &mut Vec<CachedFeatureDelta512>,
    ) -> Result<ComputedRoi512> {
        let started = Instant::now();
        let (delta, wocan, multihead, high_freq) = match prediction {
            Prediction::Rgb(mut delta) => {
                let wocan = self.refine(cache, request, &mut delta)?;
                (delta, wocan, None, None)
            }
            Prediction::Blemish {
                delta,
                masks,
                high_freq,
            } => (delta, None, Some(masks), Some(high_freq)),
        };
        let entry_idx = completed.len();
        completed.push(CachedFeatureDelta512 {
            roi_idx: self.roi_idx,
            edge: request.edge,
            delta_512: delta.into(),
            mask_512: self.mask_ref.mask_512.pixels().into(),
            wocan_512: wocan.map(Into::into),
            multihead_masks_512: multihead.map(Into::into),
            high_freq_512: high_freq.map(Into::into),
        });
        trace_cpu_phase(request.stage, "delta_refine_freeze", started, 0.0);
        Ok(ComputedRoi512 {
            entry_idx,
            roi: self.roi,
            rect: self.rect,
            mask_ref: self.mask_ref,
        })
    }
}
