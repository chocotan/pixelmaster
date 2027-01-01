mod body_hair;
mod face_eye;
mod plump;
mod projection;
mod semantic_sample;
#[cfg(test)]
mod skin_masks;

use std::sync::OnceLock;

use pm_ai::body_parser::LocalToneSemantic;

use crate::retouch::features::{Context, MaskMode, Roi};
use crate::retouch::registry::StageId;

pub(super) use face_eye::{convex_hull_2d, eye_sclera_and_iris_core, point_in_convex_polygon};
pub(super) use semantic_sample::SemanticPoint;

impl Context {
    pub(in crate::retouch) fn rois(&self, stage: usize) -> &[Roi] {
        use LocalToneSemantic as Sem;
        use StageId as S;
        match StageId::from_index(stage) {
            Some(S::FaceBlemish) => Self::derive_from_slice(
                &self.blemish_visible_heads,
                &self.heads,
                Sem::FaceSkin,
                MaskMode::BlemishVisibleEyeSafe,
            ),
            Some(S::EyeDarkCircles | S::EyeBag) => self.undereye_rois(),
            Some(
                S::EyeAegyosalRemove
                | S::BeardShadow
                | S::BeardStubble
                | S::FaceFeatureLighting
                | S::FaceContourLighting
                | S::FaceDeoil,
            ) => &self.heads,
            Some(S::FaceSkinUnify) => self.protected_skin_rois(),
            Some(S::Plump) => self.plump_rois(),
            Some(S::MakeupRemoval) => Self::derive_from_slice(
                &self.makeup_removal_heads,
                &self.heads,
                Sem::AllFace,
                MaskMode::MakeupRemoval,
            ),
            Some(
                S::NasolabialFolds
                | S::ForeheadWrinkles
                | S::CrowFeet
                | S::MarionetteLines
                | S::FrownWrinkles
                | S::NasalWrinkles
                | S::CheekWrinkles
                | S::PerioralWrinkles,
            ) => self.wrinkle_head_rois(),
            Some(S::GlassesGlare) => Self::derive_from_slice(
                &self.eye_face_heads,
                &self.heads,
                Sem::AllFace,
                MaskMode::Standard,
            ),
            Some(S::EyelidTape) => Self::derive_from_slice(
                &self.sypt_heads,
                &self.heads,
                Sem::FaceSkin,
                MaskMode::UpperEyelidOnly,
            ),
            Some(S::FaceMole) => Self::derive_from_slice(
                &self.quzhi_heads,
                &self.heads,
                Sem::FaceSkin,
                MaskMode::StrictMole,
            ),
            Some(S::LipWrinkles) => self.mouth_rois(),
            Some(S::TeethRepair | S::TeethBlemish) => self.mouth_teeth_rois(),
            Some(S::TeethEdge) => Self::derive_from_slice(
                &self.teeth_heads,
                self.mouth_teeth_rois(),
                Sem::Teeth,
                MaskMode::TeethDilated(10),
            ),
            Some(S::NeckWrinkles) => self.neck_rois(),
            Some(S::ClavicleEnhance) => self.clavicle_rois_v2(),
            Some(S::DoubleChin | S::DoubleChinShadow | S::JawlineEnhance) => self.sxb_rois(),
            Some(S::FaceNeutralGrayFlat | S::FaceNeutralGrayStereo) => &self.heads,
            Some(S::BodyNeutralGray) => self.body_macro_rois(),
            Some(S::BodySkinUnify) => self.body_unify_rois(),
            Some(S::BodyBlemish) => Self::derive_from_slice(
                &self.body_blemish_skin,
                self.body_blemish_rois(),
                Sem::BodySkin,
                MaskMode::BodyBlemish,
            ),
            Some(S::BodyBlemishDeep) => self.body_blemish_rois(),
            Some(S::StretchMarks) => &self.stretch_marks().rois,
            Some(S::FootVeins) => self.foot_rois(),
            Some(S::TattooRemove) => Self::derive_from_slice(
                &self.tattoo_bodies,
                self.body_medium_tile_rois(),
                Sem::BodySkin,
                MaskMode::BodySkinFillInkHoles,
            ),
            Some(S::ArmpitFold) => self.upper_body_rois(),
            Some(S::HandVeins | S::HandNeutral) => self.hand_rois(),
            Some(S::EyeRedness | S::EyeWhiten) => self.eye_hxs_rois(),
            Some(S::EyelidEnhance) => self.eyelid_gen_rois(),
            Some(S::HairFlyaway) => &self.hair_halo_rois().1,
            Some(S::HairGloss) => self.hair_gloss_rois(),
            Some(S::HairGray) => self.hair_gray_rois(),
            Some(S::HairColPos | S::HairColNeg) => self.hair_color_rois(),
            Some(S::HairSmooth) => &self.hairs,
            Some(S::HairPart) => self.hair_part_rois(),
            Some(S::HairStrand) => &self.hair_halo_rois().0,
            Some(S::ClothesWrinkle) => self.clothes_rois(),
            _ => &[],
        }
    }

    fn protected_skin_rois(&self) -> &[Roi] {
        Self::derive_from_slice(
            &self.protected_skin_heads,
            &self.heads,
            LocalToneSemantic::FaceSkin,
            MaskMode::FaceSkinNoMakeupProtect,
        )
    }

    fn derive_from_slice<'a>(
        cell: &'a OnceLock<Vec<Roi>>,
        base: &[Roi],
        semantic: LocalToneSemantic,
        mode: MaskMode,
    ) -> &'a [Roi] {
        cell.get_or_init(|| {
            base.iter()
                .map(|r| Roi {
                    semantic: semantic.as_usize(),
                    mode,
                    ..*r
                })
                .collect()
        })
    }
}
