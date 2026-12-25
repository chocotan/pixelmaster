use pm_ai::retouch_endpoint::RetouchPreset;

pub(crate) const COUNT: usize = STAGE_SPEC_LIST.len();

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

/// Canonical anatomical warp-support zone bitmask used to decouple pre-warp AI stages across
/// L1 shape-sculpting edits (`eyeSize`, `faceSlim`, `faceFluency`, body, hair, crop/frame).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct WarpZoneMask(pub u8);

impl WarpZoneMask {
    pub const NONE: Self = Self(0);
    pub const GLOBAL_FRAME: Self = Self(1 << 0);
    pub const EYE: Self = Self(1 << 1);
    pub const NOSE: Self = Self(1 << 2);
    pub const MOUTH: Self = Self(1 << 3);
    pub const LOWER_JAW_CHEEK: Self = Self(1 << 4);
    pub const BODY: Self = Self(1 << 5);
    pub const HAIR: Self = Self(1 << 6);
    pub const ALL: Self = Self(0x7f);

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
    /// Model row width. Only Square geometry has an equal height.
    RoiPatch { edge: usize, normalize_multi_roi: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoiGeometry {
    Square(usize),
    Aligned142 { width: usize, height: usize, valid_width: usize },
}

/// Component identity is distinct from the reusable model preset/producer identity.
macro_rules! define_stage_ids {
    ($($name:ident = $index:literal),* $(,)?) => {
        #[repr(u8)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub(crate) enum StageId { $($name = $index),* }
        impl StageId {
            pub(crate) const ALL: &'static [Self] = &[$(Self::$name),*];

            pub(crate) const fn component_id(self) -> &'static str {
                match self { $(Self::$name => concat!("Retouch/", stringify!($name))),* }
            }
        }
    };
}
define_stage_ids! {
    FaceBlemishLegacy = 0,
    FaceTexturedSmooth = 1,
    FaceNeutralGray = 2,
    NasolabialFolds = 3,
    FaceSkinUnify = 4,
    BodyNeutralGray = 5,
    EyeRedness = 6,
    BodyBlemish = 7,
    BodyBlemishDeep = 8,
    FaceMole = 9,
    ForeheadWrinkles = 10,
    CrowFeet = 11,
    EyeDarkCircles = 12,
    EyeBag = 13,
    EyeAegyosalRemove = 14,
    LipWrinkles = 15,
    MarionetteLines = 16,
    FrownWrinkles = 17,
    BeardShadow = 18,
    BeardStubble = 19,
    NeckWrinkles = 20,
    DoubleChin = 21,
    ArmpitFold = 22,
    FaceFeatureLighting = 23,
    FaceContourLighting = 24,
    TeethBlemish = 25,
    TeethEdge = 26,
    HairFlyaway = 27,
    HairSmooth = 28,
    HairGloss = 29,
    HairGray = 30,
    HairPart = 31,
    HairStrand = 32,
    HairColPos = 33,
    HairColNeg = 34,
    ClothesWrinkleDetail = 35,
    ClothesWrinkleCoarse = 36,
    FaceDeoil = 37,
    HandVeins = 38,
    HandNeutral = 39,
    NasalWrinkles = 40,
    CheekWrinkles = 41,
    PerioralWrinkles = 42,
    GlassesGlare = 43,
    EyelidTape = 44,
    FaceBlemish = 45,
    EyeWhiten = 46,
    BodySkinUnify = 47,
    FootVeins = 48,
    StretchMarks = 49,
    TeethRepair = 50,
    EyelidEnhance = 51,
    MakeupRemoval = 52,
    ClavicleEnhance = 53,
    Plump = 54,
    JawlineEnhance = 55,
    TattooRemove = 56,
    FaceNeutralGrayFlat = 57,
    FaceNeutralGrayStereo = 58,
    DoubleChinShadow = 59,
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

    /// Only these models consume native L1 crops on a downscaled preview.
    #[inline]
    pub const fn supports_native_hd_roi(self) -> bool {
        self.spec().supports_native_hd_roi
    }

    #[inline]
    pub const fn gpu512_eligible(self) -> bool {
        self.spec().gpu512_eligible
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

/// Algorithm phases run forwards in `EXEC_ORDER`; middleware unwind order is independent.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PreparePolicy {
    SkinMask(SkinMaskSlot),
    RoiMask { edge: usize },
    Aligned142,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PostPolicy {
    TiledDelta,
    RoiDelta { normalize_multi_roi: bool },
    TexturedApply127,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StageCacheBoundary {
    GeometryAndSemantics,
    OrderedUpstreamPixels,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WarmupPolicy {
    pub prepare_priority: Option<u8>,
    pub model_priority: Option<u8>,
}

impl WarmupPolicy {
    pub const NONE: Self = Self {
        prepare_priority: None,
        model_priority: None,
    };
}

/// Read-only capability descriptor for a registered retouch stage, suitable for
/// downstream frontends without duplicating stage metadata tables.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetouchStageCapability {
    pub id: &'static str,
    pub preset_key: &'static str,
    pub requires_face: bool,
    pub allow_gpu_fallback: bool,
}

/// Enumerate read-only capability descriptors for every registered retouch stage.
pub fn all_stage_capabilities() -> impl Iterator<Item = RetouchStageCapability> {
    STAGE_SPECS.iter().map(|spec| RetouchStageCapability {
        id: spec.id.component_id(),
        preset_key: spec.preset.key(),
        requires_face: spec.requires_face,
        allow_gpu_fallback: spec.allow_gpu_fallback,
    })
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
    /// True if stage consumes native L1 HD crops on a downscaled preview.
    pub supports_native_hd_roi: bool,
    /// True if stage requires a detected face to produce meaningful ROIs/output.
    pub requires_face: bool,
    /// True if a native GPU shader path handles the control when the ONNX release is absent.
    pub allow_gpu_fallback: bool,
    /// True if stage can composite directly from 512x512 (or 256x256) `CachedFeatureDelta512` on GPU.
    pub gpu512_eligible: bool,
    /// Declarative preparation and model warmup priority.
    pub warmup: WarmupPolicy,
    /// Anatomical warp-zone footprint whose L1 pixels feed this stage.
    pub warp_footprint: WarpZoneMask,
}

impl StageSpec {
    pub const fn roi_geometry(self) -> Option<RoiGeometry> {
        let ExecKind::RoiPatch { edge, .. } = self.exec else { return None };
        Some(match self.id {
            StageId::FaceTexturedSmooth => RoiGeometry::Aligned142 {
                width: edge, height: self.preset.canonical_shape().0, valid_width: 288,
            },
            _ => RoiGeometry::Square(edge),
        })
    }

    pub const fn square_edge(self) -> Option<usize> {
        match self.roi_geometry() {
            Some(RoiGeometry::Square(edge)) => Some(edge),
            _ => None,
        }
    }

    pub const fn materials(self) -> crate::execution::StageMaterialContract {
        crate::execution::StageMaterialContract {
            dependencies: &["source", "parameters", "geometry", "analysis", "mask", "model", "upstream", "quality"],
            consumes: match self.exec {
                ExecKind::TiledFullFrame { .. } => &["orderedRgb", "skinMask", "model"],
                ExecKind::RoiPatch { .. } if self.square_edge().is_none() =>
                    &["orderedRgb", "faceLandmarks142", "parserMask", "model"],
                ExecKind::RoiPatch { .. } => &["orderedRgb", "roiMask", "model"],
            },
            // Own strength is consumed by downstream composition, not this endpoint cache.
            produces: &["protectedRetouchDelta"],
        }
    }

    pub const fn prepare(self) -> PreparePolicy {
        match self.exec {
            ExecKind::TiledFullFrame { mask_slot } => PreparePolicy::SkinMask(mask_slot),
            ExecKind::RoiPatch { .. } => match self.square_edge() {
                Some(edge) => PreparePolicy::RoiMask { edge },
                None => PreparePolicy::Aligned142,
            },
        }
    }

    pub const fn post(self) -> PostPolicy {
        match self.exec {
            ExecKind::TiledFullFrame { .. } => PostPolicy::TiledDelta,
            ExecKind::RoiPatch { .. } if self.square_edge().is_none() => PostPolicy::TexturedApply127,
            ExecKind::RoiPatch { normalize_multi_roi, .. } => PostPolicy::RoiDelta { normalize_multi_roi },
        }
    }

    pub const fn prepare_cache_boundary(self) -> StageCacheBoundary {
        StageCacheBoundary::GeometryAndSemantics
    }

    /// Inference/post/compose share the live upstream pixel dependency, never a reverse unwind.
    pub const fn process_cache_boundary(self) -> StageCacheBoundary {
        StageCacheBoundary::OrderedUpstreamPixels
    }

    #[inline]
    pub const fn warmup(self) -> WarmupPolicy {
        self.warmup
    }

    const fn native_hd_roi(mut self) -> Self {
        self.supports_native_hd_roi = true;
        self
    }

    #[allow(dead_code)]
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

    pub fn earlier_dependencies(self) -> impl Iterator<Item = StageId> {
        EXEC_ORDER_IDS
            .into_iter()
            .take(stage_exec_pos(self.id.index()))
            .filter(move |id| {
                id.domains().intersects(self.domains)
                    && !(is_wrinkle_v2_stage(self.id.index()) && is_wrinkle_v2_stage(id.index()))
            })
    }
}

/// Warm preparation is pixel-independent, so it can prioritize hair without reordering effects.
pub(crate) fn registered_prepare_stages() -> Vec<&'static StageSpec> {
    let mut stages: Vec<_> = STAGE_SPECS.iter()
        .filter(|s| s.warmup().prepare_priority.is_some()).collect();
    stages.sort_by_key(|s| (s.warmup().prepare_priority, stage_exec_pos(s.id.index())));
    stages
}

pub(crate) fn registered_model_warmup_stages() -> Vec<&'static StageSpec> {
    let mut stages: Vec<_> = STAGE_SPECS.iter()
        .filter(|s| s.warmup().model_priority.is_some()).collect();
    stages.sort_by_key(|s| (s.warmup().model_priority, stage_exec_pos(s.id.index())));
    stages
}

// Canonical anatomical warp footprints referenced declaratively in `STAGE_SPECS`.
// Skin, blemish, deoil, makeup, plump, and contour stages keep eye/mouth inner cores protected;
// eye-only edits (`eyeSize`, `eyeWidth`, `eyeHeight`, `eyeTilt`, etc.) never perturb them.
const FOOTPRINT_FACE_SKIN: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME
    .union(WarpZoneMask::LOWER_JAW_CHEEK)
    .union(WarpZoneMask::NOSE)
    .union(WarpZoneMask::MOUTH);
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
const FOOTPRINT_NOSE_MOUTH_CHEEK: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME
    .union(WarpZoneMask::NOSE)
    .union(WarpZoneMask::MOUTH)
    .union(WarpZoneMask::LOWER_JAW_CHEEK);
const FOOTPRINT_JAW_BODY: WarpZoneMask = WarpZoneMask::GLOBAL_FRAME
    .union(WarpZoneMask::LOWER_JAW_CHEEK)
    .union(WarpZoneMask::BODY);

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
        supports_native_hd_roi: false,
        requires_face: true,
        allow_gpu_fallback: false,
        gpu512_eligible: false,
        warmup: WarmupPolicy::NONE,
        warp_footprint: FOOTPRINT_FACE_SKIN,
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
    let is_hair = domains.intersects(DomainMask::HAIR);
    let warp_footprint = if is_hair {
        FOOTPRINT_HAIR
    } else if non_face_geom {
        FOOTPRINT_BODY
    } else {
        FOOTPRINT_FACE_SKIN
    };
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
        supports_native_hd_roi: false,
        requires_face: !non_face_geom && !is_hair,
        allow_gpu_fallback: false,
        gpu512_eligible: true,
        warmup: WarmupPolicy::NONE,
        warp_footprint,
    }
}

use DomainMask as D;
use RetouchPreset as P;
use SkinMaskSlot as M;
use StageId as S;

/// Authoritative single-source specification list (derives `COUNT` and `STAGE_SPECS`).
const STAGE_SPEC_LIST: &[StageSpec] = &[
    roi_stage(S::FaceBlemishLegacy, P::FaceBlemishLegacy, D::FACE_SKIN, 1024, 1.00, false, false)
        .native_hd_roi()
        .with_model_priority(2),
    roi_stage(S::FaceTexturedSmooth, P::FaceTexturedSmooth, D::FACE_SKIN, P::FaceTexturedSmooth.canonical_shape().1, 1.0, false, false)
        .disable_gpu512().with_model_priority(3),
    tiled(S::FaceNeutralGray, P::FaceNeutralGray, D::FACE_SKIN, M::FaceSkin).with_model_priority(0),
    roi_stage(S::NasolabialFolds, P::FaceWrinkles, D::FACE_SKIN, 512, 1.00, false, false)
        .with_model_priority(5)
        .with_warp_footprint(FOOTPRINT_NOSE_MOUTH_CHEEK),
    roi_stage(S::FaceSkinUnify, P::FaceSkinUnify, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::BodyNeutralGray, P::BodyNeutralGray, D::BODY_SKIN, 512, 1.00, true, true),
    roi_stage(S::EyeRedness, P::EyeRedness, D::EYE, 256, 1.00, false, false)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_EYE),
    roi_stage(S::BodyBlemish, P::BodyBlemish, D::BODY_SKIN, 512, 1.00, true, true)
        .native_hd_roi(),
    roi_stage(S::BodyBlemishDeep, P::BodyBlemishDeep, D::BODY_SKIN, 512, 1.00, true, true),
    roi_stage(S::FaceMole, P::FaceMole, D::FACE_SKIN, 768, 1.00, false, false)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_NOSE_MOUTH_CHEEK),
    roi_stage(S::ForeheadWrinkles, P::FaceWrinkles, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::CrowFeet, P::FaceWrinkles, D::FACE_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::EyeDarkCircles, P::EyeDarkCircles, D::FACE_SKIN, 384, 1.00, false, false)
        .native_hd_roi()
        .with_gpu_fallback()
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::EyeBag, P::EyeBag, D::FACE_SKIN, 384, 1.00, false, false)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::EyeAegyosalRemove, P::EyeAegyosalRemove, D::FACE_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::LipWrinkles, P::LipWrinkles, D::FACE_SKIN, 512, 1.00, false, false)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_MOUTH_CHEEK),
    roi_stage(S::MarionetteLines, P::FaceWrinkles, D::FACE_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_MOUTH_CHEEK),
    roi_stage(S::FrownWrinkles, P::FaceWrinkles, D::FACE_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK.union(WarpZoneMask::NOSE)),
    roi_stage(S::BeardShadow, P::BeardShadow, D::FACE_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_MOUTH_CHEEK),
    roi_stage(S::BeardStubble, P::BeardStubble, D::FACE_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_MOUTH_CHEEK),
    roi_stage(S::NeckWrinkles, P::NeckWrinkles, D::BODY_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_JAW_BODY),
    roi_stage(S::DoubleChin, P::DoubleChin, D::FACE_SKIN.union(D::BODY_SKIN), 512, 1.00, false, false)
        .disable_gpu512(),
    roi_stage(S::ArmpitFold, P::ArmpitFold, D::BODY_SKIN, 512, 1.00, true, true),
    roi_stage(S::FaceFeatureLighting, P::FaceFeatureLighting, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::FaceContourLighting, P::FaceContourLighting, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::TeethBlemish, P::TeethBlemish, D::TEETH, 512, 1.00, false, false)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_MOUTH),
    roi_stage(S::TeethEdge, P::TeethEdge, D::TEETH, 512, 1.00, false, false)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_MOUTH),
    roi_stage(S::HairFlyaway, P::HairFlyaway, D::HAIR, 512, 1.00, false, false)
        .native_hd_roi()
        .with_prepare_priority(0),
    roi_stage(S::HairSmooth, P::HairSmooth, D::HAIR, 448, 1.00, false, false).disable_gpu512(),
    roi_stage(S::HairGloss, P::HairGloss, D::HAIR, 512, 1.00, false, false),
    roi_stage(S::HairGray, P::HairGray, D::HAIR, 512, 1.00, false, false),
    roi_stage(S::HairPart, P::HairPart, D::HAIR, 512, 1.00, false, false),
    roi_stage(S::HairStrand, P::HairStrand, D::HAIR, 512, 1.00, false, false)
        .native_hd_roi()
        .with_prepare_priority(1),
    roi_stage(S::HairColPos, P::HairColPos, D::HAIR, 512, 1.00, false, false),
    roi_stage(S::HairColNeg, P::HairColNeg, D::HAIR, 512, 1.00, false, false),
    roi_stage(S::ClothesWrinkleDetail, P::ClothesWrinkleDetail, D::CLOTHES, 512, 1.00, false, true),
    roi_stage(S::ClothesWrinkleCoarse, P::ClothesWrinkleCoarse, D::CLOTHES, 512, 1.00, false, true),
    roi_stage(S::FaceDeoil, P::FaceDeoil, D::FACE_SKIN, 512, 1.00, false, false)
        .native_hd_roi()
        .with_gpu_fallback()
        .with_model_priority(4),
    roi_stage(S::HandVeins, P::HandVeins, D::BODY_SKIN, 512, 1.00, true, true).native_hd_roi(),
    roi_stage(S::HandNeutral, P::HandNeutral, D::BODY_SKIN, 512, 1.00, true, true).native_hd_roi(),
    roi_stage(S::NasalWrinkles, P::FaceWrinkles, D::FACE_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_FACE_SKIN.union(WarpZoneMask::EYE)),
    roi_stage(S::CheekWrinkles, P::FaceWrinkles, D::FACE_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::PerioralWrinkles, P::FaceWrinkles, D::FACE_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_MOUTH_CHEEK),
    roi_stage(S::GlassesGlare, P::GlassesGlare, D::FACE_SKIN.union(D::EYE), 512, 1.00, false, false)
        .disable_gpu512()
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::EyelidTape, P::EyelidTape, D::FACE_SKIN.union(D::EYE), 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_EYE_CHEEK),
    roi_stage(S::FaceBlemish, P::FaceBlemish, D::FACE_SKIN, 512, 1.00, false, false)
        .native_hd_roi()
        .with_model_priority(1),
    roi_stage(S::EyeWhiten, P::EyeWhiten, D::EYE, 256, 1.00, false, false)
        .native_hd_roi()
        .with_gpu_fallback()
        .with_warp_footprint(FOOTPRINT_EYE),
    roi_stage(S::BodySkinUnify, P::BodySkinUnify, D::BODY_SKIN, 512, 1.00, false, true)
        .with_gpu_fallback(),
    roi_stage(S::FootVeins, P::FootVeins, D::BODY_SKIN, 512, 1.00, true, true),
    roi_stage(S::StretchMarks, P::StretchMarks, D::BODY_SKIN, 512, 1.00, true, true),
    roi_stage(S::TeethRepair, P::TeethRepair, D::TEETH, 512, 1.00, false, false)
        .native_hd_roi()
        .with_warp_footprint(FOOTPRINT_MOUTH),
    roi_stage(S::EyelidEnhance, P::EyelidEnhance, D::EYE, 256, 1.00, false, false)
        .native_hd_roi()
        .disable_gpu512()
        .with_warp_footprint(FOOTPRINT_EYE),
    roi_stage(S::MakeupRemoval, P::MakeupRemoval, D::FACE_SKIN.union(D::EYE), 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_FACE_SKIN.union(WarpZoneMask::EYE)),
    roi_stage(S::ClavicleEnhance, P::ClavicleEnhance, D::BODY_SKIN, 512, 1.00, false, false)
        .with_warp_footprint(FOOTPRINT_BODY),
    roi_stage(S::Plump, P::Plump, D::FACE_SKIN, 512, 1.00, false, false),
    roi_stage(S::JawlineEnhance, P::JawlineEnhance, D::FACE_SKIN.union(D::BODY_SKIN), 512, 1.00, false, false)
        .disable_gpu512()
        .with_warp_footprint(FOOTPRINT_JAW_BODY),
    roi_stage(S::TattooRemove, P::TattooRemove, D::BODY_SKIN, 512, 1.00, true, true)
        .disable_gpu512(),
    roi_stage(S::FaceNeutralGrayFlat, P::FaceNeutralGray, D::FACE_SKIN, 768, 1.00, false, false)
        .disable_gpu512()
        .with_gpu_fallback(),
    roi_stage(S::FaceNeutralGrayStereo, P::FaceNeutralGray, D::FACE_SKIN, 768, 1.00, false, false)
        .disable_gpu512()
        .with_gpu_fallback(),
    roi_stage(S::DoubleChinShadow, P::DoubleChin, D::FACE_SKIN.union(D::BODY_SKIN), 512, 1.00, false, false)
        .disable_gpu512()
        .with_warp_footprint(FOOTPRINT_JAW_BODY),
];

/// Authoritative fixed-size specification table indexed by `StageId as usize`.
pub(crate) const STAGE_SPECS: [StageSpec; COUNT] = {
    let mut out = [STAGE_SPEC_LIST[0]; COUNT];
    let mut i = 0;
    while i < COUNT {
        out[i] = STAGE_SPEC_LIST[i];
        i += 1;
    }
    out
};

/// Ascending reference order keys for registered stages only. Shared keys retain SDK
/// tie-breaks; execution rank is independent of the persisted StageId discriminants.
pub(crate) const EXEC_ORDER_IDS: [StageId; COUNT] = [
    // Full picture: clothes 20001100, RepairBreast 20002000, double chin 20003000
    // with jaw child, then hair 20003500..20005100.
    S::ClothesWrinkleCoarse,
    S::ClothesWrinkleDetail,
    S::ArmpitFold,
    S::DoubleChin,
    S::JawlineEnhance,
    S::DoubleChinShadow,
    S::HairColPos,
    S::HairColNeg,
    S::HairGray,
    S::HairFlyaway,
    S::HairStrand,
    S::HairSmooth,
    S::HairGloss,
    // BodyFace: unify once, seam, neck, stretch, acne direct, tattoo (32104300).
    S::FaceSkinUnify,
    S::BodySkinUnify,
    S::HairPart,
    S::NeckWrinkles,
    S::StretchMarks,
    S::FaceBlemishLegacy,
    S::FaceBlemish,
    S::FaceMole,
    S::TattooRemove,
    // Body: hand 32110900/32111000 precedes body blemish 32112000,
    // then body gray 32113200 and foot 32113300.
    S::HandVeins,
    S::HandNeutral,
    S::BodyBlemish,
    S::BodyBlemishDeep,
    S::BodyNeutralGray,
    S::FootVeins,
    // FaceGroup (32120000..32129000): wrinkles, under-eye, tape, lips, beard, lids.
    S::CrowFeet,
    S::ForeheadWrinkles,
    S::FrownWrinkles,
    S::NasalWrinkles,
    S::CheekWrinkles,
    S::PerioralWrinkles,
    S::NasolabialFolds,
    S::MarionetteLines,
    S::EyeDarkCircles,
    S::EyeBag,
    S::EyeAegyosalRemove,
    S::EyelidTape,
    S::BeardStubble,
    S::BeardShadow,
    // Texture 32124100, DB 32124200, plump 32124400, deoil 32125000.
    // Global makeup_protect restore runs after `Qyg`, BEFORE eye/lip/makeup-removal stages below.
    S::FaceTexturedSmooth,
    S::FaceNeutralGrayFlat,
    S::FaceNeutralGrayStereo,
    S::FaceNeutralGray,
    S::FaceFeatureLighting,
    S::FaceContourLighting,
    S::Plump,
    S::FaceDeoil,
    // Eye & lip targeted stages + MakeupRemoval run after makeup_protect restore so they are never wiped out.
    S::EyelidEnhance,
    S::EyeRedness,
    S::EyeWhiten,
    S::LipWrinkles,
    S::MakeupRemoval,
    // Teeth 33001100..33001210, glasses glare 60000400, clavicle 60003000.
    S::TeethRepair,
    S::TeethBlemish,
    S::TeethEdge,
    S::GlassesGlare,
    S::ClavicleEnhance,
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

/// Compile-time O(1) inverse of `EXEC_ORDER`: maps `stage_idx` -> 0-based execution rank.
pub(crate) const EXEC_ORDER_RANK: [usize; COUNT] = {
    let mut rank = [COUNT; COUNT];
    let mut pos = 0;
    while pos < COUNT {
        let stage = EXEC_ORDER[pos];
        assert!(stage < COUNT, "EXEC_ORDER contains out-of-range stage index");
        assert!(rank[stage] == COUNT, "EXEC_ORDER contains duplicate stage index");
        rank[stage] = pos;
        pos += 1;
    }
    rank
};

const _: () = {
    assert!(STAGE_SPECS.len() == COUNT, "STAGE_SPECS length must match COUNT");
    assert!(StageId::ALL.len() == COUNT, "StageId::ALL length must match COUNT");
    assert!(EXEC_ORDER_IDS.len() == COUNT, "EXEC_ORDER_IDS length must match COUNT");
    let mut i = 0;
    while i < COUNT {
        assert!(
            StageId::ALL[i].index() == i,
            "StageId discriminants must be densely numbered 0..COUNT"
        );
        assert!(
            STAGE_SPECS[i].id.index() == i,
            "STAGE_SPECS must be densely ordered by StageId discriminant"
        );
        let rank = EXEC_ORDER_RANK[i];
        assert!(rank < COUNT, "every registered stage must appear in EXEC_ORDER_IDS");
        assert!(
            EXEC_ORDER[rank] == i,
            "EXEC_ORDER_RANK must be the exact inverse of EXEC_ORDER"
        );
        i += 1;
    }
};

/// Return the 0-based execution rank of `stage` in `EXEC_ORDER_IDS` in O(1) time.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
pub(crate) const fn stage_exec_pos(stage: usize) -> usize {
    if stage < COUNT {
        EXEC_ORDER_RANK[stage]
    } else {
        COUNT
    }
}

/// Last FaceGroup skin-smoothing/deoil member before eye, lip, and makeup-removal stages.
pub(crate) const MAKEUP_PROTECT_ANCHOR: StageId = StageId::FaceDeoil;

/// Only acne and FaceGroup skin edits trigger the legacy single restore. Eye-only
/// edits must not activate the synthetic eyelid proxy before real makeup segmentation.
#[inline]
pub(crate) fn is_makeup_protected_stage(stage: usize) -> bool {
    let rank = stage_exec_pos(stage);
    (stage_exec_pos(S::FaceBlemishLegacy.index())..=stage_exec_pos(S::FaceMole.index())).contains(&rank)
        || ((stage_exec_pos(S::CrowFeet.index())..=stage_exec_pos(MAKEUP_PROTECT_ANCHOR.index())).contains(&rank)
            && stage_domains(stage).intersects(DomainMask::FACE_SKIN))
}

#[inline]
pub(crate) fn stage_domains(stage: usize) -> DomainMask {
    StageId::from_index(stage)
        .map(StageId::domains)
        .unwrap_or(DomainMask::NONE)
}

#[inline]
pub(crate) const fn is_wrinkle_v2_stage(stage: usize) -> bool {
    stage < COUNT && matches!(STAGE_SPECS[stage].preset, RetouchPreset::FaceWrinkles)
}

#[inline]
pub(crate) fn is_tiled_stage(stage: usize) -> bool {
    StageId::from_index(stage).is_some_and(StageId::is_tiled)
}

#[inline]
pub(crate) fn is_non_face_feature_stage(stage: usize) -> bool {
    StageId::from_index(stage).is_some_and(|id| id.spec().non_face_geom)
}

/// Anatomical warp-zone footprint whose L1 pixels feed `stage`. Any L1 edit outside this mask
/// keeps the stage's canonical input/ROI/mask pixels invariant so ORT does not need to re-run.
#[inline]
pub(crate) fn stage_warp_footprint(stage: usize) -> WarpZoneMask {
    StageId::from_index(stage)
        .map(|id| id.spec().warp_footprint)
        .unwrap_or(WarpZoneMask::ALL)
}

/// Consolidate active `EXEC_ORDER` stages into sequential waves whose members are mutually
/// `DomainMask`-disjoint and have no unresolved earlier dependency in `EXEC_ORDER`.
/// Disjoint stages within each wave touch disjoint pixel domains and are safe for parallel or
/// batched dispatch while preserving exact anatomical order on every shared domain.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn consolidate_disjoint_domain_batches(active: &[bool; COUNT]) -> Vec<Vec<usize>> {
    let mut batches: Vec<Vec<usize>> = Vec::new();
    let mut remaining: Vec<usize> = EXEC_ORDER
        .iter()
        .copied()
        .filter(|&s| active[s])
        .collect();

    while !remaining.is_empty() {
        let mut blocked_domains = DomainMask::NONE;
        let mut wave = Vec::new();
        let mut next_remaining = Vec::new();

        for &stage in &remaining {
            let dom = stage_domains(stage);
            if dom != DomainMask::NONE && !dom.intersects(blocked_domains) {
                wave.push(stage);
            } else {
                next_remaining.push(stage);
            }
            blocked_domains = blocked_domains.union(dom);
        }

        if wave.is_empty() {
            // Fallback single-step safety for DomainMask::NONE stages.
            wave.push(next_remaining.remove(0));
        }
        batches.push(wave);
        remaining = next_remaining;
    }

    batches
}

/// True when any earlier stage in `EXEC_ORDER` shares a semantic domain with `stage` and is active.
pub(crate) fn has_active_earlier_dep(stage: usize, strengths: &[f32; COUNT]) -> bool {
    StageId::from_index(stage).is_some_and(|id| {
        id.spec().earlier_dependencies().any(|earlier| strengths[earlier.index()] != 0.0)
    })
}

#[cfg(test)]
mod registration_tests {
    use super::*;

    #[test]
    fn registered_stages_are_dense_and_exclude_the_retired_body_hlf_model() {
        assert!(!STAGE_SPECS.iter().any(|spec| spec.preset == P::BodyHLSmooth));
        for (index, spec) in STAGE_SPECS.iter().enumerate() {
            assert_eq!(spec.id.index(), index);
            assert_eq!(StageId::from_index(index), Some(spec.id));
        }
        assert_eq!(StageId::from_index(COUNT), None);
    }

    #[test]
    fn phases_and_dependencies_follow_the_existing_execution_contract() {
        for spec in STAGE_SPECS {
            assert_eq!(spec.prepare_cache_boundary(), StageCacheBoundary::GeometryAndSemantics);
            assert_eq!(spec.process_cache_boundary(), StageCacheBoundary::OrderedUpstreamPixels);
            match spec.exec {
                ExecKind::TiledFullFrame { mask_slot } => {
                    assert_eq!(spec.prepare(), PreparePolicy::SkinMask(mask_slot));
                    assert_eq!(spec.post(), PostPolicy::TiledDelta);
                }
                ExecKind::RoiPatch { edge, normalize_multi_roi } => {
                    assert_eq!(spec.prepare(), PreparePolicy::RoiMask { edge });
                    assert_eq!(spec.post(), PostPolicy::RoiDelta { normalize_multi_roi });
                }
            }
            for earlier in spec.earlier_dependencies() {
                assert!(stage_exec_pos(earlier.index()) < stage_exec_pos(spec.id.index()));
                assert!(earlier.domains().intersects(spec.domains));
            }
        }
        assert_eq!(registered_prepare_stages().iter().map(|s| s.id).collect::<Vec<_>>(),
            [StageId::HairFlyaway, StageId::HairStrand]);
        let hair = StageId::HairStrand.spec();
        assert!(hair.earlier_dependencies().any(|s| s == StageId::HairFlyaway));
        assert!(!hair.earlier_dependencies().any(|s| s == StageId::FaceBlemishLegacy));
    }
}
