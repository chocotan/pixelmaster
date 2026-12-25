mod body_hair;
mod face_eye;
mod projection;
mod semantic_sample;
mod skin_masks;

use std::sync::OnceLock;

use pm_ai::body_parser::LocalToneSemantic;

use crate::retouch::features::{Context, MaskMode, Roi};
use crate::retouch::registry::{is_tiled_stage, StageId, COUNT};

pub(super) use face_eye::eye_sclera_and_iris_core;
pub(super) use semantic_sample::SemanticPoint;

impl Context {
    #[allow(dead_code)]
    pub(in crate::retouch) fn rects_for_strengths(&self, strengths: &[f32; COUNT]) -> Vec<[u32; 4]> {
        (0..COUNT)
            .filter(|&i| strengths[i] != 0.0 && !is_tiled_stage(i))
            .flat_map(|i| self.rois(i).iter().map(|roi| roi.rect))
            .collect()
    }

    pub(in crate::retouch) fn rois(&self, stage: usize) -> &[Roi] {
        use LocalToneSemantic as Sem;
        use StageId as S;
        match StageId::from_index(stage) {
            Some(S::FaceBlemish) => Self::derive_from_slice(
                &self.blemish_visible_heads,
                &self.heads,
                Sem::FaceSkin as usize,
                MaskMode::BlemishVisibleEyeSafe,
            ),
            Some(S::FaceBlemishLegacy) => Self::derive_from_slice(
                &self.blemish_heads,
                &self.heads,
                Sem::FaceSkin as usize,
                MaskMode::BlemishEyeSafe,
            ),
            Some(S::EyeDarkCircles | S::EyeBag) => self.undereye_rois(),
            Some(
                S::FaceSkinUnify
                | S::EyeAegyosalRemove
                | S::BeardShadow
                | S::BeardStubble
                | S::FaceFeatureLighting
                | S::FaceContourLighting
                | S::FaceDeoil,
            ) => &self.heads,
            Some(S::Plump) => Self::derive_from_slice(
                &self.plump_heads,
                &self.heads,
                Sem::FaceSkin as usize,
                MaskMode::FaceSkinNoMakeupProtect,
            ),
            Some(S::MakeupRemoval) => Self::derive_from_slice(
                &self.makeup_removal_heads,
                &self.heads,
                Sem::AllFace as usize,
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
                Sem::AllFace as usize,
                MaskMode::Standard,
            ),
            Some(S::EyelidTape) => Self::derive_from_slice(
                &self.sypt_heads,
                &self.heads,
                Sem::FaceSkin as usize,
                MaskMode::UpperEyelidOnly,
            ),
            Some(S::FaceMole) => Self::derive_from_slice(
                &self.quzhi_heads,
                &self.heads,
                Sem::FaceSkin as usize,
                MaskMode::StrictMole,
            ),
            Some(S::LipWrinkles) => self.mouth_rois(),
            Some(S::TeethRepair | S::TeethBlemish) => self.mouth_teeth_rois(),
            Some(S::TeethEdge) => Self::derive_from_slice(
                &self.teeth_heads,
                self.mouth_teeth_rois(),
                Sem::Teeth as usize,
                MaskMode::TeethDilated(10),
            ),
            Some(S::NeckWrinkles) => self.neck_rois(),
            Some(S::ClavicleEnhance) => self.clavicle_rois_v2(),
            Some(S::DoubleChin | S::DoubleChinShadow | S::JawlineEnhance) => self.sxb_rois(),
            Some(S::FaceNeutralGrayFlat | S::FaceNeutralGrayStereo) => &self.heads,
            Some(S::BodyNeutralGray) => self.body_medium_tile_rois(),
            Some(S::BodySkinUnify) => &self.bodies,
            Some(S::BodyBlemish | S::BodyBlemishDeep | S::StretchMarks) => self.body_blemish_rois(),
            // Pending dedicated foot, leg and segmentation models: body tiles can affect arms and chest.
            Some(S::FootVeins) => &[],
            Some(S::TattooRemove) => Self::derive_from_slice(
                &self.tattoo_bodies,
                self.body_medium_tile_rois(),
                Sem::BodySkin as usize,
                MaskMode::BodySkinFillInkHoles,
            ),
            Some(S::ArmpitFold) => self.upper_body_rois(),
            Some(S::HandVeins | S::HandNeutral) => self.hand_rois(),
            Some(S::EyeRedness | S::EyeWhiten) => self.eye_hxs_rois(),
            Some(S::EyelidEnhance) => self.eyelid_gen_rois(),
            Some(S::HairFlyaway) => &self.hair_halo_rois().1,
            Some(S::HairGloss) => self.hair_gloss_rois(),
            Some(
                S::HairSmooth
                | S::HairGray
                | S::HairColPos
                | S::HairColNeg,
            ) => &self.hairs,
            Some(S::HairPart) => self.hair_part_rois(),
            Some(S::HairStrand) => &self.hair_halo_rois().0,
            Some(S::ClothesWrinkleDetail | S::ClothesWrinkleCoarse) => self.clothes_rois(),
            _ => &[],
        }
    }

    fn derive_from_slice<'a>(
        cell: &'a OnceLock<Vec<Roi>>,
        base: &[Roi],
        semantic: usize,
        mode: MaskMode,
    ) -> &'a [Roi] {
        cell.get_or_init(|| {
            base.iter()
                .map(|r| Roi {
                    semantic,
                    mode,
                    ..*r
                })
                .collect()
        })
    }
}
