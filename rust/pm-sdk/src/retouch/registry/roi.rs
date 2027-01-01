//! Per-stage input and projection policies. Resolve these outside the pixel loops.
//! A model's crop, display-detail pass and overlap normalization have distinct contracts.
use super::{StageId, StageSpec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retouch) enum LeftRightChannel {
    Flw,
    Sypt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retouch) enum RoiBlendStrategy {
    StandardLinear,
    BlemishMultiHead,
    DoubleChin,
    LeftRightSplit(LeftRightChannel),
    EyebagWocan,
    MaskSupportOnly,
    BodyNeutralGraySat,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retouch) enum DetailCorrection {
    Glint,
    DarkCore,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retouch) enum SparseAlpha {
    Normalize,
    SupportOnly,
    Strand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retouch) enum DetailMask {
    Normalize,
    Raw,
    Blemish,
    UnderEye,
    Support,
    OverlapSupport,
}

/// Display residuals are accumulated in this order, independently of the
/// inference order. HairFlyaway uses its separate coverage guide.
pub(in crate::retouch) const HD_DETAIL_ORDER: [StageId; 17] = [
    StageId::FaceBlemish,
    StageId::FaceMole,
    StageId::EyeDarkCircles,
    StageId::EyeBag,
    StageId::FaceDeoil,
    StageId::LipWrinkles,
    StageId::BodyBlemish,
    StageId::HandVeins,
    StageId::HandNeutral,
    StageId::FootVeins,
    StageId::EyeRedness,
    StageId::EyeWhiten,
    StageId::EyelidEnhance,
    StageId::TeethRepair,
    StageId::TeethBlemish,
    StageId::TeethEdge,
    StageId::HairStrand,
];

impl StageSpec {
    pub(in crate::retouch) const fn roi_blend(&self) -> RoiBlendStrategy {
        match self.id {
            StageId::FaceBlemish => RoiBlendStrategy::BlemishMultiHead,
            StageId::DoubleChin => RoiBlendStrategy::DoubleChin,
            StageId::NasolabialFolds => RoiBlendStrategy::LeftRightSplit(LeftRightChannel::Flw),
            StageId::EyelidTape => RoiBlendStrategy::LeftRightSplit(LeftRightChannel::Sypt),
            StageId::EyeDarkCircles | StageId::EyeBag => RoiBlendStrategy::EyebagWocan,
            StageId::BeardShadow
            | StageId::BeardStubble
            | StageId::TattooRemove
            | StageId::EyelidEnhance
            | StageId::HairFlyaway
            | StageId::HairStrand
            | StageId::HairGloss
            | StageId::HairGray
            | StageId::HairColPos
            | StageId::HairColNeg
            | StageId::TeethRepair
            | StageId::JawlineEnhance
            | StageId::FaceDeoil
            | StageId::FaceMole
            | StageId::LipWrinkles
            | StageId::NeckWrinkles
            | StageId::ArmpitFold
            | StageId::ClavicleEnhance
            | StageId::BodyBlemish => RoiBlendStrategy::MaskSupportOnly,
            StageId::BodyNeutralGray => RoiBlendStrategy::BodyNeutralGraySat,
            _ => RoiBlendStrategy::StandardLinear,
        }
    }

    /// Hair crops share raw model output, then divide by the accumulated
    /// feather weights. The other overlapping patches normalize by coverage.
    pub(in crate::retouch) const fn is_strand_repair(&self) -> bool {
        matches!(self.id, StageId::HairFlyaway | StageId::HairStrand)
    }

    pub(in crate::retouch) const fn feather_overlap(&self, count: usize) -> bool {
        count > 1 && self.roi.normalize_multi_roi
    }

    pub(in crate::retouch) const fn feather_patch(&self, count: usize) -> bool {
        matches!(self.id, StageId::ArmpitFold) || self.feather_overlap(count)
    }

    /// These endpoints already incorporate the mask. Hair uses its own
    /// partition weights after the ordinary alpha threshold check.
    pub(in crate::retouch) const fn sparse_alpha(&self) -> SparseAlpha {
        match self.roi_blend() {
            _ if self.is_strand_repair() => SparseAlpha::Strand,
            RoiBlendStrategy::LeftRightSplit(_)
            | RoiBlendStrategy::EyebagWocan
            | RoiBlendStrategy::MaskSupportOnly => SparseAlpha::SupportOnly,
            _ => SparseAlpha::Normalize,
        }
    }

    pub(in crate::retouch) const fn detail_correction(&self) -> Option<DetailCorrection> {
        match self.id {
            StageId::FaceDeoil => Some(DetailCorrection::Glint),
            StageId::FaceMole => Some(DetailCorrection::DarkCore),
            _ => None,
        }
    }

    /// The HD detail baker operates on the original model mask, not the
    /// already projected RGB patch used in the standard compositor.
    pub(in crate::retouch) const fn detail_mask(&self) -> DetailMask {
        match self.roi_blend() {
            RoiBlendStrategy::BlemishMultiHead => DetailMask::Blemish,
            RoiBlendStrategy::EyebagWocan => DetailMask::UnderEye,
            RoiBlendStrategy::LeftRightSplit(LeftRightChannel::Flw) => DetailMask::Raw,
            _ if self.detail_correction().is_some() => DetailMask::Support,
            _ if self.is_strand_repair() => DetailMask::OverlapSupport,
            _ => match self.id {
                StageId::EyelidEnhance | StageId::TeethRepair | StageId::LipWrinkles => {
                    DetailMask::Support
                }
                StageId::BodyBlemish => DetailMask::OverlapSupport,
                _ => DetailMask::Normalize,
            },
        }
    }

    /// The preserved plane is consumed by the RGB cutout instead of being
    /// forwarded as a second exclusion mask.
    pub(in crate::retouch) const fn uses_rgb_cutout(&self) -> bool {
        matches!(self.id, StageId::ClavicleEnhance)
    }

    pub(in crate::retouch) const fn prefetches_next_roi_masks(&self) -> bool {
        matches!(self.id, StageId::HairStrand)
    }
}
