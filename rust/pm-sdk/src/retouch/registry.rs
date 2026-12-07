use pm_ai::retouch_endpoint::RetouchPreset;

pub(crate) const COUNT: usize = 58;

/// Semantic pixel-domain bitmask. Stages sharing any domain bit can touch the same pixels
/// and MUST execute sequentially in `EXEC_ORDER` (cascading live output pixels).
/// Disjoint domains stay isolated for caching and invalidation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DomainMask(pub u8);

impl DomainMask {
    pub const NONE: Self = Self(0);
    pub const FACE_SKIN: Self = Self(1 << 0);
    pub const BODY_SKIN: Self = Self(1 << 1);
    pub const EYE: Self = Self(1 << 2);
    pub const TEETH: Self = Self(1 << 3);
    pub const HAIR: Self = Self(1 << 4);
    pub const CLOTHES: Self = Self(1 << 5);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

/// Which skin mask buffer a full-frame tiled stage gates its output with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SkinMaskSlot {
    AllSkin = 0,
    FaceSkin = 1,
}

impl SkinMaskSlot {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Execution strategy of a retouch stage: either full-frame tiled U-Net or local ROI patch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExecKind {
    TiledFullFrame { mask_slot: SkinMaskSlot },
    RoiPatch { edge: usize, normalize_multi_roi: bool },
}

/// Strongly typed identifier for all 41 retouch stages (eliminates raw magic integers).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StageId {
    Blemish = 0,
    Textured = 1,
    NeutralGray = 2,
    Flw = 3,
    FaceSkinUnify = 4,
    BodyHlSmooth = 5,
    BodyNeutralGray = 6,
    EyeHxs = 7,
    BodyBlemish = 8,
    BodyBlemishDeep = 9,
    Quzhi = 10,
    Ttw = 11,
    Yzw = 12,
    Hyq = 13,
    Qyd = 14,
    Qwc = 15,
    Cw = 16,
    Mow = 17,
    Czw = 18,
    Qhq = 19,
    Qhz = 20,
    Jw = 21,
    Sxb = 22,
    Furu = 23,
    Wg = 24,
    Lk = 25,
    Ycxc = 26,
    Ycby = 27,
    Qsf = 28,
    HairSmooth = 29,
    HairGloss = 30,
    HairGray = 31,
    HairPart = 32,
    HairStrand = 33,
    HairColPos = 34,
    HairColNeg = 35,
    ClothesDetail = 36,
    ClothesCoarse = 37,
    Qyg = 38,
    HandVeins = 39,
    HandNeutral = 40,
    Bbw = 41,
    Ljw = 42,
    Zzw = 43,
    Yjfg = 44,
    Sypt = 45,
    BlemishMultiHead = 46,
    EyeWhiten = 47,
    BodySkinUnify = 48,
    FootVeins = 49,
    StretchMarks = 50,
    ToothRepair = 51,
    EyelidGen = 52,
    MakeupRemoval = 53,
    ClavicleEnhance = 54,
    Plump = 55,
    JawlineEnhance = 56,
    TattooRemove = 57,
}

impl StageId {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        if idx < COUNT {
            Some(STAGE_SPECS[idx].id)
        } else {
            None
        }
    }

    #[inline]
    pub const fn spec(self) -> &'static StageSpec {
        &STAGE_SPECS[self.index()]
    }

    #[inline]
    pub const fn is_tiled(self) -> bool {
        matches!(self.spec().exec, ExecKind::TiledFullFrame { .. })
    }

    #[inline]
    pub const fn domains(self) -> DomainMask {
        self.spec().domains
    }

    #[inline]
    pub const fn gain(self) -> f32 {
        self.spec().gain
    }
}

/// Declarative specification for a single retouch stage (Single Source of Truth).
#[derive(Clone, Copy, Debug)]
pub(crate) struct StageSpec {
    pub id: StageId,
    pub preset: RetouchPreset,
    pub domains: DomainMask,
    pub exec: ExecKind,
    pub gain: f32,
    /// True if stage output does NOT depend on face-local sculpting warps (faceSlim, eyeSize, etc.).
    pub non_face_geom: bool,
}

const fn tiled(
    id: StageId,
    preset: RetouchPreset,
    domains: DomainMask,
    mask_slot: SkinMaskSlot,
) -> StageSpec {
    StageSpec {
        id,
        preset,
        domains,
        exec: ExecKind::TiledFullFrame { mask_slot },
        gain: 1.0,
        non_face_geom: false,
    }
}

const fn roi_stage(
    id: StageId,
    preset: RetouchPreset,
    domains: DomainMask,
    edge: usize,
    gain: f32,
    normalize_multi_roi: bool,
    non_face_geom: bool,
) -> StageSpec {
    StageSpec {
        id,
        preset,
        domains,
        exec: ExecKind::RoiPatch {
            edge,
            normalize_multi_roi,
        },
        gain,
        non_face_geom,
    }
}

use DomainMask as D;
use RetouchPreset as P;
use SkinMaskSlot as M;
use StageId as S;

/// Authoritative specification table indexed by `StageId as usize`.
pub(crate) const STAGE_SPECS: [StageSpec; COUNT] = [
    tiled(S::Blemish, P::Blemish, D::FACE_SKIN.union(D::BODY_SKIN), M::AllSkin),
    tiled(S::Textured, P::Textured, D::FACE_SKIN, M::FaceSkin),
    tiled(S::NeutralGray, P::NeutralGray, D::FACE_SKIN, M::FaceSkin),
    roi_stage(S::Flw, P::Flw, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::FaceSkinUnify, P::FaceSkinUnify, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::BodyHlSmooth, P::BodyHLSmooth, D::BODY_SKIN, 512, 0.85, true, true),
    roi_stage(S::BodyNeutralGray, P::BodyNeutralGray, D::BODY_SKIN, 512, 1.20, true, true),
    roi_stage(S::EyeHxs, P::EyeHxs, D::EYE, 256, 1.00, false, false),
    roi_stage(S::BodyBlemish, P::BodyBlemish, D::BODY_SKIN, 512, 1.45, true, true),
    roi_stage(S::BodyBlemishDeep, P::BodyBlemishDeep, D::BODY_SKIN, 512, 1.55, true, true),
    roi_stage(S::Quzhi, P::Quzhi, D::FACE_SKIN, 512, 1.15, false, false),
    roi_stage(S::Ttw, P::Ttw, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Yzw, P::Yzw, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Hyq, P::Hyq, D::FACE_SKIN, 512, 0.85, false, false),
    roi_stage(S::Qyd, P::Qyd, D::FACE_SKIN, 512, 1.15, false, false),
    roi_stage(S::Qwc, P::Qwc, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Cw, P::Cw, D::FACE_SKIN, 512, 1.30, false, false),
    roi_stage(S::Mow, P::Mow, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Czw, P::Czw, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Qhq, P::Qhq, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Qhz, P::Qhz, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Jw, P::Jw, D::BODY_SKIN, 512, 1.00, false, false),
    roi_stage(S::Sxb, P::Sxb, D::FACE_SKIN.union(D::BODY_SKIN), 512, 1.20, false, false),
    roi_stage(S::Furu, P::Furu, D::BODY_SKIN, 256, 1.00, true, true),
    roi_stage(S::Wg, P::Wg, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Lk, P::Lk, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Ycxc, P::Ycxc, D::TEETH, 512, 1.00, false, false),
    roi_stage(S::Ycby, P::Ycby, D::TEETH, 512, 1.00, false, false),
    roi_stage(S::Qsf, P::Qsf, D::HAIR, 512, 1.00, false, true),
    roi_stage(S::HairSmooth, P::HairSmooth, D::HAIR, 512, 1.00, false, true),
    roi_stage(S::HairGloss, P::HairGloss, D::HAIR, 512, 1.00, false, true),
    roi_stage(S::HairGray, P::HairGray, D::HAIR, 512, 1.00, false, true),
    roi_stage(S::HairPart, P::HairPart, D::HAIR, 512, 1.00, false, true),
    roi_stage(S::HairStrand, P::HairStrand, D::HAIR, 512, 1.00, false, true),
    roi_stage(S::HairColPos, P::HairColPos, D::HAIR, 512, 1.00, false, true),
    roi_stage(S::HairColNeg, P::HairColNeg, D::HAIR, 512, 1.00, false, true),
    roi_stage(S::ClothesDetail, P::ClothesDetail, D::CLOTHES, 512, 1.00, false, true),
    roi_stage(S::ClothesCoarse, P::ClothesCoarse, D::CLOTHES, 512, 1.00, false, true),
    roi_stage(S::Qyg, P::Qyg, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::HandVeins, P::HandVeins, D::BODY_SKIN, 512, 1.00, true, true),
    roi_stage(S::HandNeutral, P::HandNeutral, D::BODY_SKIN, 512, 1.00, true, true),
    roi_stage(S::Bbw, P::Bbw, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Ljw, P::Ljw, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Zzw, P::Zzw, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::Yjfg, P::Yjfg, D::FACE_SKIN.union(D::EYE), 512, 1.00, false, false),
    roi_stage(S::Sypt, P::Sypt, D::FACE_SKIN.union(D::EYE), 512, 1.00, false, false),
    roi_stage(S::BlemishMultiHead, P::BlemishMultiHead, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::EyeWhiten, P::EyeWhiten, D::EYE, 256, 1.00, false, false),
    roi_stage(S::BodySkinUnify, P::BodySkinUnify, D::BODY_SKIN, 512, 1.00, true, true),
    roi_stage(S::FootVeins, P::FootVeins, D::BODY_SKIN, 512, 1.00, true, true),
    roi_stage(S::StretchMarks, P::StretchMarks, D::BODY_SKIN, 512, 1.00, true, true),
    roi_stage(S::ToothRepair, P::ToothRepair, D::TEETH, 512, 1.00, false, false),
    roi_stage(S::EyelidGen, P::EyelidGen, D::EYE, 256, 1.00, false, false),
    roi_stage(S::MakeupRemoval, P::MakeupRemoval, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::ClavicleEnhance, P::ClavicleEnhance, D::BODY_SKIN, 512, 1.00, false, false),
    roi_stage(S::Plump, P::Plump, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::JawlineEnhance, P::JawlineEnhance, D::FACE_SKIN.union(D::BODY_SKIN), 512, 1.00, false, false),
    roi_stage(S::TattooRemove, P::TattooRemove, D::BODY_SKIN, 512, 1.00, true, true),
];

/// Canonical anatomical execution order across all 41 stages:
///   1. Facial blemishes/spots -> beard -> under-eye -> wrinkles -> deoil (BEFORE smoothing!)
///   2. Facial skin smoothing (Textured -> NeutralGray) on clean, spot/crease/oil-free skin
///   3. Facial tone unification & 3D contour (FaceSkinUnify -> Wg -> Lk)
///      (followed by Global Facial MakeupProtect restore pass when enabled)
///   4. Body, hands, neck & double chin
///   5. Eyes
///   6. Teeth
///   7. Hair
///   8. Clothes
/// Both ONNX inference and L2 composition follow this exact order.
pub(crate) const EXEC_ORDER_IDS: [StageId; COUNT] = [
    // 1. Facial blemishes, spots, beard, under-eye, wrinkles & deoil
    S::Blemish,
    S::BlemishMultiHead,
    S::Quzhi,
    S::Qhz,
    S::Qhq,
    S::Hyq,
    S::Qyd,
    S::Qwc,
    S::Yzw,
    S::Ttw,
    S::Czw,
    S::Bbw,
    S::Ljw,
    S::Zzw,
    S::Flw,
    S::Mow,
    S::Cw,
    S::Qyg,
    S::Yjfg,
    S::Sypt,
    S::MakeupRemoval,
    // 2. Facial skin smoothing (runs after spots, wrinkles, deoil & makeup attenuation)
    S::Textured,
    S::NeutralGray,
    // 3. Facial tone unification, 3D contour & facial volumizing
    S::FaceSkinUnify,
    S::Wg,
    S::Lk,
    S::Plump,
    // 4. Body, hands, feet, neck, clavicle & double chin
    S::BodyBlemish,
    S::BodyBlemishDeep,
    S::StretchMarks,
    S::TattooRemove,
    S::Furu,
    S::HandVeins,
    S::FootVeins,
    S::BodyHlSmooth,
    S::BodyNeutralGray,
    S::BodySkinUnify,
    S::HandNeutral,
    S::Jw,
    S::ClavicleEnhance,
    S::Sxb,
    S::JawlineEnhance,
    // 5. Eyes
    S::EyeHxs,
    S::EyeWhiten,
    S::EyelidGen,
    // 6. Teeth
    S::ToothRepair,
    S::Ycxc,
    S::Ycby,
    // 7. Hair
    S::Qsf,
    S::HairPart,
    S::HairStrand,
    S::HairGray,
    S::HairSmooth,
    S::HairGloss,
    S::HairColPos,
    S::HairColNeg,
    // 8. Clothes
    S::ClothesCoarse,
    S::ClothesDetail,
];

/// Convenience index view of `EXEC_ORDER_IDS`.
pub(crate) const EXEC_ORDER: [usize; COUNT] = {
    let mut out = [0usize; COUNT];
    let mut i = 0;
    while i < COUNT {
        out[i] = EXEC_ORDER_IDS[i].index();
        i += 1;
    }
    out
};

/// Return the 0-based execution rank of `id` in `EXEC_ORDER_IDS`.
#[inline]
#[cfg(test)]
pub(crate) fn stage_exec_pos(stage: usize) -> usize {
    EXEC_ORDER.iter().position(|&s| s == stage).unwrap_or(COUNT)
}

#[inline]
pub(crate) fn stage_domains(stage: usize) -> DomainMask {
    StageId::from_index(stage)
        .map(StageId::domains)
        .unwrap_or(DomainMask::NONE)
}

#[inline]
pub(crate) fn is_tiled_stage(stage: usize) -> bool {
    StageId::from_index(stage).is_some_and(StageId::is_tiled)
}

#[inline]
pub(crate) fn is_non_face_feature_stage(stage: usize) -> bool {
    StageId::from_index(stage).is_some_and(|id| id.spec().non_face_geom)
}

/// True when any earlier stage in `EXEC_ORDER` shares a semantic domain with `stage` and is active.
pub(crate) fn has_active_earlier_dep(stage: usize, strengths: &[f32; COUNT]) -> bool {
    let dom = stage_domains(stage);
    for &earlier in &EXEC_ORDER {
        if earlier == stage {
            break;
        }
        if strengths[earlier] != 0.0 && stage_domains(earlier).intersects(dom) {
            return true;
        }
    }
    false
}
