//! Body gates combine continuous coverage with categorical ownership checks.
use super::{Context, FineSemantic, MaskMode, Sem, SemanticPoint, HANDS_AND_FOREARMS};
use crate::retouch::features::FootSide;
use pm_render_contract::math::bilinear_mix_f32;

const FOOT_VETO: u8 = 26;
const FOOTWEAR: [FineSemantic; 4] = [
    FineSemantic::LeftShoe,
    FineSemantic::RightShoe,
    FineSemantic::LeftSock,
    FineSemantic::RightSock,
];

impl Context {
    /// Require a majority of the fine parser's probability on one anatomical side.
    pub(in crate::retouch::features::rois) fn foot_pixel(
        &self,
        slot: usize,
        i: usize,
    ) -> Option<(FootSide, u8)> {
        use FineSemantic::*;
        let px = self.slot_pixel(i, slot);
        let body = px[Sem::BodySkin as usize];
        if body <= 12 {
            return None;
        }
        let fine = self.fine_view(slot)?;
        let sample = |part| fine.sample(i, part);
        let left = sample(LeftFoot).saturating_add(sample(LeftLowLeg));
        let right = sample(RightFoot).saturating_add(sample(RightLowLeg));
        if left.max(right) < 128 || left == right {
            return None;
        }

        // Veto either side's footwear, including crossed legs, before interpolating coverage.
        if FOOTWEAR
            .into_iter()
            .chain([UpperCloth, LowerCloth])
            .any(|part| sample(part) >= FOOT_VETO)
            || [Sem::Clothes, Sem::Hair, Sem::AllFace]
                .into_iter()
                .any(|s| px[s as usize] >= FOOT_VETO)
            || (0..self.slot_count())
                .any(|s| s != slot && self.slot_pixel(i, s)[Sem::WholePerson as usize] >= FOOT_VETO)
        {
            return None;
        }
        let side = if left > right {
            FootSide::Left
        } else {
            FootSide::Right
        };
        Some((side, body.min(left.max(right))))
    }
}

impl SemanticPoint<'_> {
    pub(super) fn body_blemish(&self, slot: usize) -> f32 {
        // Subtract hair in the byte domain before resizing the mask.
        let skin = self.interpolate(|i| {
            let px = self.context.slot_pixel(i, slot);
            let body = f32::from(px[Sem::BodySkin as usize]);
            let hair = f32::from(px[Sem::Hair as usize]);
            (body - 1.2 * hair).max(0.0).round() / 255.0
        });
        let face = self.mask(slot, Sem::AllFace as usize);
        skin * (1.0 - (face * 1.25).clamp(0.0, 1.0))
    }

    pub(super) fn body_skin(&self, slot: usize, mode: MaskMode) -> f32 {
        let body = self.mask(slot, Sem::BodySkin as usize);
        if body <= 0.0 {
            return 0.0;
        }
        // Smoothing excludes the merged neck only when torso evidence is
        // available. Unification includes exposed neck even with a fine mask.
        let pure_body = if mode == MaskMode::BodySkinClean {
            self.fine_value(slot, FineSemantic::Torso)
                .map_or(body, |torso| {
                    let neck = self.mask(slot, Sem::NeckSkin as usize);
                    torso.max((body - neck).max(0.0)).min(body)
                })
        } else {
            body
        };
        if pure_body < 0.05 {
            return 0.0;
        }
        let face = self.mask(slot, Sem::AllFace as usize);
        let hair = self.mask(slot, Sem::Hair as usize);
        let clothes = self.mask(slot, Sem::Clothes as usize);
        let other = self.others(slot);
        let v = (pure_body
            * (1.0 - face).clamp(0.0, 1.0)
            * (1.0 - hair).clamp(0.0, 1.0)
            * (1.0 - clothes).clamp(0.0, 1.0)
            * (1.0 - other).clamp(0.0, 1.0))
        .clamp(0.0, 1.0);
        if v < 0.05 {
            0.0
        } else {
            v
        }
    }

    /// Use the same source-space veto for fresh and restored tattoo patches.
    pub(in crate::retouch::features) fn tattoo_allowed(&self, slot: usize) -> bool {
        let body = self.mask(slot, Sem::BodySkin as usize);
        if (body < 0.15 && self.mask(slot, Sem::WholePerson as usize) <= 0.50)
            || self.mask(slot, Sem::Clothes as usize) >= 0.25
            || self.others(slot) >= 0.5
        {
            return false;
        }
        let head = self
            .mask(slot, Sem::AllFace as usize)
            .max(self.mask(slot, Sem::Hair as usize));
        let hands = self.context.tattoo_hand_mask();
        (head * 255.).round() < 33.
            && (hands.is_empty() || self.interpolate(|i| f32::from(hands[i])).round() < 33.)
    }

    /// Chest edits use neck and torso. The RGB context also includes the
    /// owner's clothing, hair and limbs, but never a face or a bystander.
    pub(in crate::retouch::features) fn clavicle_parts(&self, slot: usize) -> (bool, bool) {
        use FineSemantic::*;
        let i = self.nearest_index();
        let px = self.context.slot_pixel(i, slot);
        if px[Sem::WholePerson as usize] < 115
            || px[Sem::AllFace as usize] >= 128
            || self.others(slot) >= 0.5
        {
            return (false, false);
        }
        // A fine strand crossing bare skin can have high torso confidence
        // and sub-majority hair. Match the chest teacher's nonzero hair veto.
        if px[Sem::BodySkin as usize] < 128
            || px[Sem::Clothes as usize] >= 128
            || px[Sem::Hair as usize] != 0
        {
            return (false, true);
        }
        let chest = self.context.fine_view(slot).is_some_and(|fine| {
            let at = |part| fine.sample(i, part);
            // The fine parser combines neck with face. Recover the separate
            // neck plane before thresholding, or the ridge is cut in half.
            let torso = at(Torso);
            torso.saturating_add(px[Sem::NeckSkin as usize]) > 50
                && (torso >= 128
                    || [
                        LeftHand,
                        RightHand,
                        LeftLowArm,
                        RightLowArm,
                        LeftUpArm,
                        RightUpArm,
                        LeftUpLeg,
                        RightUpLeg,
                        LeftLowLeg,
                        RightLowLeg,
                    ]
                    .into_iter()
                    .all(|part| at(part) < 128))
        });
        (chest, true)
    }

    /// The analysis bank holds soft coverages after upsampling and hair fusion.
    /// Require a skin majority in the proxy cell. Use a categorical garment
    /// map before the model-grid dilation, like the parser's discrete labels.
    pub(in crate::retouch::features) fn armpit_allowed(&self, slot: usize) -> bool {
        let i = self.nearest_index();
        let px = self.context.slot_pixel(i, slot);
        let garment = px[Sem::Clothes as usize] >= 128;
        if garment
            || px[Sem::BodySkin as usize] < 128
            || px[Sem::Hair as usize] >= 128
            || px[Sem::AllFace as usize] >= 128
        {
            return false;
        }
        let arm = self.context.fine_view(slot).is_some_and(|fine| {
            HANDS_AND_FOREARMS
                .into_iter()
                .any(|part| fine.sample(i, part) >= 128)
        });
        !arm && self.others(slot) < 0.5
    }

    /// Keep the model input unchanged. A skin pixel bordering a sock or strap
    /// can mix into footwear when the canonical correction is area-resampled.
    /// Apply the same footwear veto to the center and corners of its footprint.
    pub(in crate::retouch::features) fn foot_output_allowed(
        &self,
        slot: usize,
        side: FootSide,
        x: f64,
        y: f64,
    ) -> bool {
        if !matches!(self.context.foot_pixel(slot, self.nearest_index()), Some((s, _)) if s == side)
        {
            return false;
        }
        let Some(fine) = self.context.fine_view(slot) else {
            return false;
        };
        let clear = |pt: &SemanticPoint<'_>| {
            let shoe = pt.interpolate(|i| fine.max(i, &FOOTWEAR) as f32);
            shoe.round() < f32::from(FOOT_VETO)
        };
        clear(self)
            && [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)]
                .into_iter()
                .all(|(dx, dy)| clear(&self.context.semantic_point(x + dx, y + dy)))
    }

    pub(in crate::retouch::features) fn stretch_allowed(&self, slot: usize) -> bool {
        self.context
            .stretch_marks()
            .allows(slot, self.nearest_index())
    }

    pub(super) fn foot_lower_leg(&self, slot: usize, side: FootSide) -> f32 {
        let values = self
            .indices
            .map(|i| match self.context.foot_pixel(slot, i) {
                Some((owner_side, coverage)) if owner_side == side => coverage as f32 / 255.0,
                _ => 0.0,
            });
        // Bilinear filtering must not extend support over a protected proxy pixel.
        if values[self.nearest_corner()] == 0.0 {
            return 0.0;
        }
        let [a, b, c, d] = values;
        bilinear_mix_f32(a, b, c, d, self.tx, self.ty)
    }
}
