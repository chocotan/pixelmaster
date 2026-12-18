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
            Some(S::Blemish | S::BlemishMultiHead) => Self::derive_from_slice(
                &self.blemish_heads,
                &self.heads,
                Sem::FaceSkin as usize,
                MaskMode::BlemishEyeSafe,
            ),
            Some(S::Hyq) => self.undereye_rois(),
            Some(
                S::FaceSkinUnify
                | S::Qyd
                | S::Qwc
                | S::Qhq
                | S::Qhz
                | S::Wg
                | S::Lk
                | S::Qyg,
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
                S::Flw
                | S::Ttw
                | S::Yzw
                | S::Mow
                | S::Czw
                | S::Bbw
                | S::Ljw
                | S::Zzw,
            ) => self.wrinkle_head_rois(),
            Some(S::Yjfg) => Self::derive_from_slice(
                &self.eye_face_heads,
                &self.heads,
                Sem::AllFace as usize,
                MaskMode::Standard,
            ),
            Some(S::Sypt) => Self::derive_from_slice(
                &self.sypt_heads,
                &self.heads,
                Sem::FaceSkin as usize,
                MaskMode::UpperEyelidOnly,
            ),
            Some(S::Quzhi) => Self::derive_from_slice(
                &self.quzhi_heads,
                &self.heads,
                Sem::FaceSkin as usize,
                MaskMode::StrictMole,
            ),
            Some(S::Cw) => Self::derive_from_slice(
                &self.lip_heads,
                &self.heads,
                Sem::FaceSkin as usize,
                MaskMode::IncludeLips,
            ),
            Some(S::ToothRepair) => self.mouth_teeth_rois(),
            Some(S::Ycxc | S::Ycby) => Self::derive_from_slice(
                &self.teeth_heads,
                &self.heads,
                Sem::Teeth as usize,
                MaskMode::TeethDilated,
            ),
            Some(S::Jw) => Self::derive_from_slice(
                &self.neck_heads,
                &self.full_heads,
                Sem::NeckSkin as usize,
                MaskMode::Standard,
            ),
            Some(S::ClavicleEnhance) => self.clavicle_rois(),
            Some(S::Sxb | S::JawlineEnhance) => self.sxb_rois(),
            Some(S::BodyNeutralGray) => self.body_medium_tile_rois(),
            Some(
                S::BodySkinUnify
                | S::BodyBlemish
                | S::BodyBlemishDeep
                | S::FootVeins
                | S::StretchMarks,
            ) => self.body_blemish_rois(),
            Some(S::TattooRemove) => Self::derive_from_slice(
                &self.tattoo_bodies,
                self.body_medium_tile_rois(),
                Sem::BodySkin as usize,
                MaskMode::BodySkinFillInkHoles,
            ),
            Some(S::Furu) => self.upper_body_rois(),
            Some(S::HandVeins | S::HandNeutral) => self.hand_rois(),
            Some(S::EyeHxs) => self.eye_hxs_rois(),
            Some(S::EyeWhiten) => &self.eyes,
            Some(S::EyelidGen) => self.eyelid_gen_rois(),
            Some(S::Qsf) => &self.hair_halo_rois().1,
            Some(S::HairGloss) => self.hair_gloss_rois(),
            Some(
                S::HairSmooth
                | S::HairGray
                | S::HairColPos
                | S::HairColNeg,
            ) => &self.hairs,
            Some(S::HairPart) => Self::derive_from_slice(
                &self.hair_parts,
                &self.hairs,
                Sem::Hair as usize,
                MaskMode::HairDilated(4),
            ),
            Some(S::HairStrand) => &self.hair_halo_rois().0,
            Some(S::ClothesDetail | S::ClothesCoarse) => self.clothes_rois(),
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
