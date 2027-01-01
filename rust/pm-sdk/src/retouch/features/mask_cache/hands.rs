//! Wrist crops share the body-skin input. Only the decoded correction
//! is restricted, with distinct fallback rules for tone and vein removal.
use super::{grid::RoiGrid, Checkpoint};
use crate::retouch::features::Context;
use anyhow::Result;
use pm_ai::body_parser::LocalToneSemantic as Sem;

impl Context {
    /// The hand model was trained with the full body-skin plane. Preserve that
    /// input but reject corrections on other body parts inside a wrist crop.
    pub(in crate::retouch::features) fn protect_hand_neutral(
        &self,
        slot: usize,
        rect: [u32; 4],
        edge: usize,
        delta: &mut [f32],
        checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        use pm_ai::body_parser::FineSemantic::*;
        let grid = RoiGrid::new(rect, self.origin, edge);
        grid.visit_delta(self, delta, checkpoint, |_, _, pt, rgb| {
            // Missing or uncertain hand parsing can occur on small hands
            // and at the transition across the wrist.
            if pt.fine_mask(slot, LeftHand) + pt.fine_mask(slot, RightHand) >= 0.5 {
                return;
            }
            if [
                Sem::NeckSkin,
                Sem::AllFace,
                Sem::Hair,
                Sem::Clothes,
                Sem::Background,
            ]
            .into_iter()
            .any(|s| pt.mask(slot, s as usize) >= 0.5)
                || [
                    LeftUpArm,
                    RightUpArm,
                    Torso,
                    LeftUpLeg,
                    RightUpLeg,
                    LeftLowLeg,
                    RightLowLeg,
                ]
                .into_iter()
                .any(|part| pt.fine_mask(slot, part) >= 0.5)
            {
                rgb.fill(0.);
            }
        })
    }

    /// A wrist crop can include a bare thigh, neck or upper arm. Preserve
    /// BodySkin as the model input and restrict the decoded correction to
    /// the owner's hands and forearms before caching or upsampling it.
    pub(in crate::retouch::features) fn protect_hand_veins(
        &self,
        slot: usize,
        rect: [u32; 4],
        edge: usize,
        delta: &mut [f32],
        checkpoint: Checkpoint<'_>,
    ) -> Result<()> {
        use pm_ai::body_parser::FineSemantic::{LeftHand, LeftLowArm, RightHand, RightLowArm};
        let grid = RoiGrid::new(rect, self.origin, edge);
        let occluded = |i| {
            let px = self.slot_pixel(i, slot);
            f32::from(
                [Sem::Clothes, Sem::AllFace, Sem::Hair]
                    .into_iter()
                    .any(|part| px[part as usize] >= 128),
            )
        };
        grid.visit_delta(self, delta, checkpoint, |_, [px, py], p, rgb| {
            let limb = [LeftHand, LeftLowArm, RightHand, RightLowArm]
                .into_iter()
                .map(|part| p.fine_mask(slot, part))
                .sum::<f32>();
            if limb < 0.05 || p.mask(slot, Sem::WholePerson as usize) <= 128.0 / 255.0 {
                rgb.fill(0.0);
                return;
            }
            // A bilinear tap spans a full grid step on each side. Count
            // intersecting proxy cells, including the half-cell at cuffs.
            let extent = grid.proxy_half_extent(self, px, py).map(|r| 2.0 * r + 0.5);
            if p.face_occlusion(&occluded, extent) >= 1.0 {
                rgb.fill(0.0);
            }
        })
    }
}
