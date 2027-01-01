//! Static model, geometry, protection and cache contracts, in stable StageId order.
use super::{
    DomainMask, ExecKind, RetouchPreset, StageId, StageSpec, WarmupPolicy, WarpZoneMask, COUNT,
};

impl StageSpec {
    const fn upright_batch_input(mut self) -> Self {
        self.upright_batch_input = true;
        self
    }

    const fn native_hd_roi(mut self) -> Self {
        self.supports_native_hd_roi = true;
        self
    }

    const fn with_requires_face(mut self, requires_face: bool) -> Self {
        self.requires_face = requires_face;
        self
    }

    const fn with_gpu_fallback(mut self) -> Self {
        self.allow_gpu_fallback = true;
        self
    }

    const fn disable_gpu512(mut self) -> Self {
        self.gpu512_eligible = false;
        self
    }

    const fn with_prepare_priority(mut self, priority: u8) -> Self {
        self.warmup.prepare_priority = Some(priority);
        self
    }

    const fn with_model_priority(mut self, priority: u8) -> Self {
        self.warmup.model_priority = Some(priority);
        self
    }

    const fn with_warp_footprint(mut self, footprint: WarpZoneMask) -> Self {
        self.warp_footprint = footprint;
        self
    }

    const fn body_geometry(mut self) -> Self {
        self.non_face_geom = true;
        self.requires_face = false;
        self.warp_footprint = FOOTPRINT_BODY;
        self
    }

    const fn normalize_overlaps(mut self) -> Self {
        let ExecKind::RoiPatch { edge, .. } = self.exec else {
            panic!("only ROI patches can normalize overlaps")
        };
        self.exec = ExecKind::RoiPatch {
            edge,
            normalize_multi_roi: true,
        };
        self
    }

    const fn full_protection(mut self) -> Self {
        self.protection_footprint = WarpZoneMask::ALL;
        self
    }
}

// Canonical anatomical warp footprints referenced declaratively in `STAGE_SPECS`.
// Hair tiles include the cheek silhouette and neckline; downstream hair stages depend on Qsf.
const FOOTPRINT_HAIR: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME
    .union(WarpZoneMask::HAIR)
    .union(WarpZoneMask::LOWER_JAW_CHEEK)
    .union(WarpZoneMask::BODY);
const FOOTPRINT_BODY: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME.union(WarpZoneMask::BODY);
const FOOTPRINT_EYE: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME.union(WarpZoneMask::EYE);
const FOOTPRINT_EYE_CHEEK: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME
    .union(WarpZoneMask::EYE)
    .union(WarpZoneMask::LOWER_JAW_CHEEK);
const FOOTPRINT_MOUTH: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME.union(WarpZoneMask::MOUTH);
const FOOTPRINT_MOUTH_CHEEK: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME
    .union(WarpZoneMask::MOUTH)
    .union(WarpZoneMask::LOWER_JAW_CHEEK);
const FOOTPRINT_FACE_SKIN: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME
    .union(WarpZoneMask::NOSE)
    .union(WarpZoneMask::MOUTH)
    .union(WarpZoneMask::LOWER_JAW_CHEEK);
const FOOTPRINT_JAW_BODY: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME
    .union(WarpZoneMask::LOWER_JAW_CHEEK)
    .union(WarpZoneMask::BODY);

const fn roi_stage(
    id: StageId,
    preset: RetouchPreset,
    domains: DomainMask,
    edge: usize,
) -> StageSpec {
    let is_hair = domains.intersects(DomainMask::HAIR);
    StageSpec {
        id,
        preset,
        domains,
        exec: ExecKind::RoiPatch {
            edge,
            normalize_multi_roi: false,
        },
        gain: 1.0,
        non_face_geom: false,
        supports_native_hd_roi: false,
        upright_batch_input: false,
        requires_face: !is_hair,
        allow_gpu_fallback: false,
        gpu512_eligible: true,
        warmup: WarmupPolicy::NONE,
        warp_footprint: if is_hair {
            FOOTPRINT_HAIR
        } else {
            FOOTPRINT_FACE_SKIN
        },
        protection_footprint: WarpZoneMask::NONE,
    }
}

use DomainMask as D;
use RetouchPreset as P;
use StageId as S;

/// The compiler checks table size and ID order against StageId::ALL.
pub(crate) const STAGE_SPECS: [StageSpec; COUNT] = [
    roi_stage(
        S::FaceTexturedSmooth,
        P::FaceTexturedSmooth,
        D::FACE_SKIN,
        P::FaceTexturedSmooth.canonical_shape().1,
    )
    .full_protection()
    .disable_gpu512()
    .with_model_priority(3),
    roi_stage(S::NasolabialFolds, P::FaceWrinkles, D::FACE_SKIN, 512).with_model_priority(5),
    roi_stage(
        S::FaceSkinUnify,
        P::FaceSkinUnify,
        D::FACE_SKIN.union(D::FACE_TONE_REFERENCE),
        512,
    )
    .upright_batch_input()
    .full_protection(),
    roi_stage(S::BodyNeutralGray, P::BodyNeutralGray, D::BODY_SKIN, 768)
        .upright_batch_input()
        .body_geometry()
        .normalize_overlaps(),
    roi_stage(S::EyeRedness, P::EyeRedness, D::EYE, 256)
        .upright_batch_input()
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_EYE),
    roi_stage(S::BodyBlemish, P::BodyBlemish, D::BODY_SKIN, 512)
        .upright_batch_input()
        .body_geometry()
        .normalize_overlaps()
        .native_hd_roi(),
    roi_stage(S::BodyBlemishDeep, P::BodyBlemishDeep, D::BODY_SKIN, 512)
        .body_geometry()
        .normalize_overlaps(),
    roi_stage(S::FaceMole, P::FaceMole, D::FACE_SKIN, 768)
        .upright_batch_input()
        .full_protection()
        .native_hd_roi(),
    roi_stage(S::ForeheadWrinkles, P::FaceWrinkles, D::FACE_SKIN, 512),
    roi_stage(S::CrowFeet, P::FaceWrinkles, D::FACE_SKIN, 512)
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::EyeDarkCircles, P::EyeDarkCircles, D::FACE_SKIN, 384)
        .native_hd_roi()
        .with_gpu_fallback()
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::EyeBag, P::EyeBag, D::FACE_SKIN, 384)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(
        S::EyeAegyosalRemove,
        P::EyeAegyosalRemove,
        D::FACE_SKIN,
        512,
    )
    .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::LipWrinkles, P::LipWrinkles, D::FACE_SKIN, 512)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_MOUTH_CHEEK),
    roi_stage(S::MarionetteLines, P::FaceWrinkles, D::FACE_SKIN, 512)
        .with_warp_footprint(FOOTPRINT_MOUTH_CHEEK),
    roi_stage(S::FrownWrinkles, P::FaceWrinkles, D::FACE_SKIN, 512)
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK.union(WarpZoneMask::NOSE)),
    roi_stage(S::BeardShadow, P::BeardShadow, D::FACE_SKIN, 512)
        .upright_batch_input()
        .with_warp_footprint(FOOTPRINT_MOUTH_CHEEK),
    roi_stage(S::BeardStubble, P::BeardStubble, D::FACE_SKIN, 512)
        .upright_batch_input()
        .with_warp_footprint(FOOTPRINT_MOUTH_CHEEK),
    roi_stage(S::NeckWrinkles, P::NeckWrinkles, D::BODY_SKIN, 512)
        .with_warp_footprint(FOOTPRINT_JAW_BODY),
    roi_stage(
        S::DoubleChin,
        P::DoubleChin,
        D::FACE_SKIN.union(D::BODY_SKIN),
        512,
    )
    .disable_gpu512(),
    roi_stage(S::ArmpitFold, P::ArmpitFold, D::BODY_SKIN, 512)
        .upright_batch_input()
        .body_geometry()
        .normalize_overlaps(),
    roi_stage(
        S::FaceFeatureLighting,
        P::FaceFeatureLighting,
        D::FACE_SKIN,
        512,
    ),
    roi_stage(
        S::FaceContourLighting,
        P::FaceContourLighting,
        D::FACE_SKIN,
        512,
    ),
    roi_stage(S::TeethBlemish, P::TeethBlemish, D::TEETH, 512)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_MOUTH),
    roi_stage(S::TeethEdge, P::TeethEdge, D::TEETH, 512)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_MOUTH),
    roi_stage(S::HairFlyaway, P::HairFlyaway, D::HAIR, 512)
        .upright_batch_input()
        .normalize_overlaps()
        .native_hd_roi()
        .with_prepare_priority(0),
    roi_stage(S::HairSmooth, P::HairSmooth, D::HAIR, 448).disable_gpu512(),
    roi_stage(S::HairGloss, P::HairGloss, D::HAIR, 512).upright_batch_input(),
    roi_stage(S::HairGray, P::HairGray, D::HAIR, 512).upright_batch_input(),
    roi_stage(S::HairPart, P::HairPart, D::HAIR, 512).upright_batch_input(),
    roi_stage(S::HairStrand, P::HairStrand, D::HAIR, 512)
        .upright_batch_input()
        .normalize_overlaps()
        .native_hd_roi()
        .with_prepare_priority(1),
    roi_stage(S::HairColPos, P::HairColPos, D::HAIR, 512).upright_batch_input(),
    roi_stage(S::HairColNeg, P::HairColNeg, D::HAIR, 512).upright_batch_input(),
    roi_stage(S::ClothesWrinkle, P::ClothesWrinkleGuide, D::CLOTHES, 512)
        .body_geometry()
        .disable_gpu512(),
    roi_stage(S::FaceDeoil, P::FaceDeoil, D::FACE_SKIN, 512)
        .native_hd_roi()
        .with_gpu_fallback()
        .with_model_priority(4),
    roi_stage(S::HandVeins, P::HandVeins, D::BODY_SKIN, 512)
        .upright_batch_input()
        .body_geometry()
        .normalize_overlaps()
        .native_hd_roi(),
    roi_stage(S::HandNeutral, P::HandNeutral, D::BODY_SKIN, 512)
        .upright_batch_input()
        .body_geometry()
        .normalize_overlaps()
        .native_hd_roi(),
    roi_stage(S::NasalWrinkles, P::FaceWrinkles, D::FACE_SKIN, 512)
        .with_warp_footprint(FOOTPRINT_FACE_SKIN.union(WarpZoneMask::EYE)),
    roi_stage(S::CheekWrinkles, P::FaceWrinkles, D::FACE_SKIN, 512)
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::PerioralWrinkles, P::FaceWrinkles, D::FACE_SKIN, 512)
        .with_warp_footprint(FOOTPRINT_MOUTH_CHEEK),
    roi_stage(
        S::GlassesGlare,
        P::GlassesGlare,
        D::FACE_SKIN.union(D::EYE),
        512,
    )
    .disable_gpu512()
    .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(
        S::EyelidTape,
        P::EyelidTape,
        D::FACE_SKIN.union(D::EYE),
        512,
    )
    .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::FaceBlemish, P::FaceBlemish, D::FACE_SKIN, 512)
        .full_protection()
        .native_hd_roi()
        .with_model_priority(1),
    roi_stage(S::EyeWhiten, P::EyeWhiten, D::EYE, 256)
        .upright_batch_input()
        .native_hd_roi()
        .with_gpu_fallback()
        .with_warp_footprint(FOOTPRINT_EYE),
    // The reference crop follows facial warps, including in the persistent
    // result cache. Faceless photos still have the native fallback.
    roi_stage(
        S::BodySkinUnify,
        P::BodySkinUnify,
        D::BODY_SKIN.union(D::FACE_TONE_REFERENCE),
        512,
    )
    .with_requires_face(false)
    .with_warp_footprint(WarpZoneMask::ALL)
    .with_gpu_fallback(),
    // The 512-only compositor bypasses the native footwear and ownership gate.
    roi_stage(S::FootVeins, P::FootVeins, D::BODY_SKIN, 512)
        .upright_batch_input()
        .body_geometry()
        .normalize_overlaps()
        .native_hd_roi()
        .disable_gpu512(),
    // A 512-only composite cannot enforce the source-resolution ownership mask.
    roi_stage(S::StretchMarks, P::StretchMarks, D::BODY_SKIN, 512)
        .upright_batch_input()
        .body_geometry()
        .normalize_overlaps()
        .disable_gpu512(),
    roi_stage(S::TeethRepair, P::TeethRepair, D::TEETH, 512)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_MOUTH),
    roi_stage(S::EyelidEnhance, P::EyelidEnhance, D::EYE, 256)
        .native_hd_roi()
        .disable_gpu512()
        .with_warp_footprint(FOOTPRINT_EYE),
    roi_stage(
        S::MakeupRemoval,
        P::MakeupRemoval,
        D::FACE_SKIN.union(D::EYE),
        512,
    )
    .upright_batch_input()
    .full_protection()
    .with_warp_footprint(FOOTPRINT_FACE_SKIN.union(WarpZoneMask::EYE)),
    // Enforce ownership at the target pixel too. Resampling the model crop
    // alone can cross hand, hair and collar edges.
    roi_stage(S::ClavicleEnhance, P::ClavicleEnhance, D::BODY_SKIN, 768)
        .upright_batch_input()
        .disable_gpu512()
        .with_warp_footprint(FOOTPRINT_JAW_BODY),
    roi_stage(S::Plump, P::Plump, D::FACE_SKIN, 512)
        .upright_batch_input()
        .full_protection(),
    roi_stage(
        S::JawlineEnhance,
        P::JawlineEnhance,
        D::FACE_SKIN.union(D::BODY_SKIN),
        512,
    )
    .disable_gpu512()
    .with_warp_footprint(FOOTPRINT_JAW_BODY),
    roi_stage(S::TattooRemove, P::TattooRemove, D::BODY_SKIN, 512)
        .upright_batch_input()
        .body_geometry()
        .normalize_overlaps()
        .disable_gpu512(),
    roi_stage(
        S::FaceNeutralGrayFlat,
        P::FaceNeutralGrayFlat,
        D::FACE_SKIN,
        768,
    )
    .disable_gpu512()
    .with_gpu_fallback(),
    roi_stage(
        S::FaceNeutralGrayStereo,
        P::FaceNeutralGrayStereo,
        D::FACE_SKIN,
        768,
    )
    .disable_gpu512()
    .with_gpu_fallback(),
    roi_stage(
        S::DoubleChinShadow,
        P::DoubleChin,
        D::FACE_SKIN.union(D::BODY_SKIN),
        512,
    )
    .disable_gpu512()
    .with_warp_footprint(FOOTPRINT_JAW_BODY),
];
