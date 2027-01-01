//! Stable stage identifiers and contracts shared by execution, preparation and caching.
mod catalog;
mod dependencies;

pub(crate) use catalog::STAGE_SPECS;
#[cfg(test)]
pub(crate) use dependencies::consolidate_disjoint_domain_batches;
pub(super) use dependencies::{
    affected_stages, input_anchor, model_consumers, model_producers, needs_ordered_input,
    uses_blemish_input, uses_body_unify_input,
};
pub(crate) use dependencies::{
    has_active_earlier_dep, is_makeup_protected_stage, is_wrinkle_v2_stage, stage_domains,
    stage_exec_pos, EXEC_ORDER, EXEC_ORDER_IDS, MAKEUP_PROTECT_ANCHOR,
};
use pm_ai::retouch_endpoint::RetouchPreset;

pub(crate) const COUNT: usize = StageId::ALL.len();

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
    // Body unification samples the result of face unification but leaves
    // face pixels unchanged. Keep unrelated face passes independent.
    const FACE_TONE_REFERENCE: Self = Self(1 << 6);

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
    #[allow(dead_code)]
    TiledFullFrame { mask_slot: SkinMaskSlot },
    /// Model row width. Only Square geometry has an equal height.
    RoiPatch {
        edge: usize,
        normalize_multi_roi: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoiGeometry {
    Square(usize),
    Aligned142 {
        width: usize,
        height: usize,
        valid_width: usize,
    },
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
    FaceTexturedSmooth = 0,
    NasolabialFolds = 1,
    FaceSkinUnify = 2,
    BodyNeutralGray = 3,
    EyeRedness = 4,
    BodyBlemish = 5,
    BodyBlemishDeep = 6,
    FaceMole = 7,
    ForeheadWrinkles = 8,
    CrowFeet = 9,
    EyeDarkCircles = 10,
    EyeBag = 11,
    EyeAegyosalRemove = 12,
    LipWrinkles = 13,
    MarionetteLines = 14,
    FrownWrinkles = 15,
    BeardShadow = 16,
    BeardStubble = 17,
    NeckWrinkles = 18,
    DoubleChin = 19,
    ArmpitFold = 20,
    FaceFeatureLighting = 21,
    FaceContourLighting = 22,
    TeethBlemish = 23,
    TeethEdge = 24,
    HairFlyaway = 25,
    HairSmooth = 26,
    HairGloss = 27,
    HairGray = 28,
    HairPart = 29,
    HairStrand = 30,
    HairColPos = 31,
    HairColNeg = 32,
    ClothesWrinkle = 33,
    FaceDeoil = 34,
    HandVeins = 35,
    HandNeutral = 36,
    NasalWrinkles = 37,
    CheekWrinkles = 38,
    PerioralWrinkles = 39,
    GlassesGlare = 40,
    EyelidTape = 41,
    FaceBlemish = 42,
    EyeWhiten = 43,
    BodySkinUnify = 44,
    FootVeins = 45,
    StretchMarks = 46,
    TeethRepair = 47,
    EyelidEnhance = 48,
    MakeupRemoval = 49,
    ClavicleEnhance = 50,
    Plump = 51,
    JawlineEnhance = 52,
    TattooRemove = 53,
    FaceNeutralGrayFlat = 54,
    FaceNeutralGrayStereo = 55,
    DoubleChinShadow = 56,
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
    /// Run ordinary masked batches in source orientation, then restore canvas
    /// coordinates before protection. Specialized adapters handle their own axes.
    pub upright_batch_input: bool,
    /// True if stage requires a detected face to produce meaningful ROIs/output.
    pub requires_face: bool,
    /// True if a native GPU shader path handles the control when the ONNX release is absent.
    pub allow_gpu_fallback: bool,
    /// True if stage can composite directly from 512x512 (or 256x256) `CachedFeatureDelta512` on GPU.
    pub gpu512_eligible: bool,
    /// Declarative preparation and model warmup priority.
    pub warmup: WarmupPolicy,
    /// Anatomical warp-zone footprint whose L1 pixels feed this stage.
    warp_footprint: WarpZoneMask,
    /// Warps affecting protection masks, even when the target ROI stays fixed.
    protection_footprint: WarpZoneMask,
}

impl StageSpec {
    pub const fn roi_geometry(self) -> Option<RoiGeometry> {
        let ExecKind::RoiPatch { edge, .. } = self.exec else {
            return None;
        };
        Some(match self.id {
            StageId::FaceTexturedSmooth => RoiGeometry::Aligned142 {
                width: edge,
                height: self.preset.canonical_shape().0,
                valid_width: 288,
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
            dependencies: &[
                "source",
                "parameters",
                "geometry",
                "analysis",
                "mask",
                "model",
                "upstream",
                "quality",
            ],
            consumes: match self.exec {
                ExecKind::TiledFullFrame { .. } => &["orderedRgb", "skinMask", "model"],
                ExecKind::RoiPatch { .. } if self.square_edge().is_none() => {
                    &["orderedRgb", "faceLandmarks142", "parserMask", "model"]
                }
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
            ExecKind::RoiPatch { .. } if self.square_edge().is_none() => {
                PostPolicy::TexturedApply127
            }
            ExecKind::RoiPatch {
                normalize_multi_roi,
                ..
            } => PostPolicy::RoiDelta {
                normalize_multi_roi,
            },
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

    pub const fn material_warp_footprint(&self) -> WarpZoneMask {
        self.warp_footprint.union(self.protection_footprint)
    }
}

/// Warm preparation is pixel-independent, so it can prioritize hair without reordering effects.
pub(crate) fn registered_prepare_stages() -> Vec<&'static StageSpec> {
    let mut stages: Vec<_> = STAGE_SPECS
        .iter()
        .filter(|s| s.warmup().prepare_priority.is_some())
        .collect();
    stages.sort_by_key(|s| (s.warmup().prepare_priority, stage_exec_pos(s.id.index())));
    stages
}

/// The legacy edge endpoint ignores the first half point; native strips use every positive degree.
#[inline]
pub(super) fn square_roi_degree(stage: usize, degree: f32) -> f32 {
    if stage == StageId::TeethEdge.index() && degree <= 0.5 {
        0.0
    } else {
        degree
    }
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
#[cfg(test)]
pub(crate) fn stage_warp_footprint(stage: usize) -> WarpZoneMask {
    StageId::from_index(stage)
        .map(|id| id.spec().warp_footprint)
        .unwrap_or(WarpZoneMask::ALL)
}

pub(crate) fn material_warp_footprint(stage: usize) -> WarpZoneMask {
    StageId::from_index(stage)
        .map(|id| id.spec().material_warp_footprint())
        .unwrap_or(WarpZoneMask::ALL)
}

#[cfg(test)]
mod registration_tests {
    use super::*;

    #[test]
    fn registered_stages_are_dense_and_exclude_the_retired_body_hlf_model() {
        assert!(!STAGE_SPECS
            .iter()
            .any(|spec| spec.preset == RetouchPreset::BodyHLSmooth));
        for (index, spec) in STAGE_SPECS.iter().enumerate() {
            assert_eq!(spec.id.index(), index);
            assert_eq!(StageId::from_index(index), Some(spec.id));
        }
        assert_eq!(StageId::from_index(COUNT), None);
    }

    #[test]
    fn phases_and_dependencies_follow_the_existing_execution_contract() {
        for spec in STAGE_SPECS {
            assert_eq!(
                spec.prepare_cache_boundary(),
                StageCacheBoundary::GeometryAndSemantics
            );
            assert_eq!(
                spec.process_cache_boundary(),
                StageCacheBoundary::OrderedUpstreamPixels
            );
            match spec.exec {
                ExecKind::TiledFullFrame { mask_slot } => {
                    assert_eq!(spec.prepare(), PreparePolicy::SkinMask(mask_slot));
                    assert_eq!(spec.post(), PostPolicy::TiledDelta);
                }
                ExecKind::RoiPatch { .. } if spec.id == StageId::FaceTexturedSmooth => {
                    assert_eq!(spec.prepare(), PreparePolicy::Aligned142);
                    assert_eq!(spec.post(), PostPolicy::TexturedApply127);
                }
                ExecKind::RoiPatch {
                    edge,
                    normalize_multi_roi,
                } => {
                    assert_eq!(spec.prepare(), PreparePolicy::RoiMask { edge });
                    assert_eq!(
                        spec.post(),
                        PostPolicy::RoiDelta {
                            normalize_multi_roi
                        }
                    );
                }
            }
            for earlier in spec.earlier_dependencies() {
                assert!(stage_exec_pos(earlier.index()) < stage_exec_pos(spec.id.index()));
                assert!(earlier.domains().intersects(spec.domains));
            }
        }
        assert_eq!(
            registered_prepare_stages()
                .iter()
                .map(|s| s.id)
                .collect::<Vec<_>>(),
            [StageId::HairFlyaway, StageId::HairStrand]
        );
        let hair = StageId::HairStrand.spec();
        // Flyaway and strand predict independent corrections. Smoothing
        // consumes both and must be invalidated when either one changes.
        assert!(!hair
            .earlier_dependencies()
            .any(|s| s == StageId::HairFlyaway));
        assert!(!hair
            .earlier_dependencies()
            .any(|s| s == StageId::FaceBlemish));
        let smooth = StageId::HairSmooth.spec();
        for upstream in [StageId::HairFlyaway, StageId::HairStrand] {
            assert!(smooth.earlier_dependencies().any(|s| s == upstream));
        }
    }
}
