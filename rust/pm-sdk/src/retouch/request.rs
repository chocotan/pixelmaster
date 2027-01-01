//! One snapshot of model availability per request. All later choices, including
//! cache lookup and direct projection, must use the same producer.
use super::features::{self, Wrinkle323Zone};
use super::registry::{StageId, COUNT};
use super::View;
use crate::AdjustParams;
use std::path::Path;

#[derive(Clone, Copy)]
pub(super) struct StageRequest<'a> {
    pub params: &'a AdjustParams,
    pub strengths: &'a [f32; COUNT],
    pub canvas: (u32, u32),
    pub full: (u32, u32),
    pub view: View,
    pub interactive: bool,
    pub caller_interactive: bool,
    pub any_features: bool,
    pub dir: Option<&'a Path>,
    pub routes: StageRoutes,
}

#[derive(Clone, Copy)]
pub(super) struct StageRoutes([StageRoute; COUNT]);

impl StageRoutes {
    pub fn resolve(strengths: &[f32; COUNT], dir: Option<&Path>) -> Self {
        Self::resolve_selected(dir, |i| strengths[i] > 0.0)
    }

    /// The background worker only considers stages previously requested by
    /// this session. Resolve optional native producers under the same rules.
    pub fn for_prewarm(recent: &[usize], dir: &Path) -> Self {
        Self::resolve_selected(Some(dir), |i| recent.contains(&i))
    }

    fn resolve_selected(dir: Option<&Path>, selected: impl Fn(usize) -> bool) -> Self {
        let mut wrinkles = None;
        Self(std::array::from_fn(|i| {
            let id = StageId::ALL[i];
            use StageRoute as R;
            let base = R::base(id);
            if base != R::Standard || !selected(i) {
                return base;
            }
            match id {
                StageId::EyeDarkCircles if features::Hyq::enabled(dir) => R::DarkCircles,
                StageId::FaceDeoil if features::QygV21::enabled(dir) => R::Deoil,
                StageId::EyelidEnhance if features::EyelidV2::enabled(dir) => R::Eyelid,
                StageId::DoubleChin if features::SxbV2::enabled(dir) => R::ChinFold,
                StageId::NeckWrinkles if features::JwV6::enabled(dir) => R::Neck,
                StageId::LipWrinkles if features::CwV6::enabled(dir) => R::Lip,
                _ => match Wrinkle323Zone::from_stage_id(id) {
                    Some(zone)
                        if *wrinkles
                            .get_or_insert_with(|| features::Wrinkles323Stage::enabled(dir)) =>
                    {
                        R::Wrinkles(zone)
                    }
                    _ => R::Standard,
                },
            }
        }))
    }

    pub fn get(&self, id: StageId) -> StageRoute {
        self.0[id.index()]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum StageRoute {
    Standard,
    /// Resolve legacy square vs native strip from the acquired model, not its file name.
    StripCandidate,
    Texture,
    EyeBag,
    DarkCircles,
    Hair,
    Jawline,
    SkinFlat,
    SkinStereo,
    ChinFold,
    ChinShadow,
    Neck,
    Wrinkles(Wrinkle323Zone),
    Lip,
    Clothes,
    Deoil,
    Eyelid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ModelSource {
    /// Managed endpoint slot, including models which need a second slot.
    Pool,
    /// Feature owns its own session and device selection.
    Dedicated,
    /// Feature owns a session on the execution target selected by the SDK.
    Standalone,
}

impl StageRoute {
    /// The base route is known before inspecting optional model assets. It
    /// also tells the GPU compositor which stages always need byte projection.
    pub fn base(id: StageId) -> Self {
        match id {
            StageId::FaceTexturedSmooth => Self::Texture,
            StageId::EyeBag => Self::EyeBag,
            StageId::HairSmooth => Self::Hair,
            StageId::JawlineEnhance => Self::Jawline,
            StageId::FaceNeutralGrayFlat => Self::SkinFlat,
            StageId::FaceNeutralGrayStereo => Self::SkinStereo,
            StageId::DoubleChinShadow => Self::ChinShadow,
            StageId::ClothesWrinkle => Self::Clothes,
            StageId::GlassesGlare => Self::StripCandidate,
            _ if id.spec().preset.supports_teeth_strip() => Self::StripCandidate,
            _ => Self::Standard,
        }
    }

    pub fn model_source(self) -> ModelSource {
        match self {
            Self::Standard
            | Self::StripCandidate
            | Self::Texture
            | Self::EyeBag
            | Self::DarkCircles => ModelSource::Pool,
            Self::Clothes | Self::Deoil | Self::Eyelid => ModelSource::Standalone,
            Self::Hair
            | Self::Jawline
            | Self::SkinFlat
            | Self::SkinStereo
            | Self::ChinFold
            | Self::ChinShadow
            | Self::Neck
            | Self::Wrinkles(_)
            | Self::Lip => ModelSource::Dedicated,
        }
    }

    pub const DARK_CIRCLES_CONTRACT: &'static str = "hyq_eye_194";

    /// The session key is shared by foreground acquisition and background warmup.
    pub fn pool_contract(self, id: StageId) -> Option<&'static str> {
        if self.model_source() != ModelSource::Pool {
            return None;
        }
        Some(match self {
            Self::EyeBag => "qyd_1024_dual_head_wocan_v1",
            Self::DarkCircles => Self::DARK_CIRCLES_CONTRACT,
            _ if id.is_tiled() => "tiled",
            _ => "single_pass",
        })
    }

    pub fn prewarm_contract(self, id: StageId) -> Option<&'static str> {
        // The generic warmup uses a masked 4-channel tensor. Only the native
        // eye adapter can bind the dual-head RGB graph's t57 input.
        if self == Self::DarkCircles {
            return None;
        }
        self.pool_contract(id)
    }

    pub fn verify_pool_inputs(self, dir: &Path) -> anyhow::Result<()> {
        if self == Self::EyeBag {
            pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?.verify_qyd_pair(dir)?;
        }
        Ok(())
    }

    /// A native material can be reused exactly, but cannot be reconstructed
    /// from an approximate sparse endpoint. Strips check the stored data too.
    pub fn exact_material_only(self) -> bool {
        !matches!(self, Self::Standard | Self::StripCandidate)
    }

    pub fn allows_sparse_key(self) -> bool {
        matches!(
            self,
            Self::Standard | Self::StripCandidate | Self::DarkCircles | Self::Hair | Self::Jawline
        )
    }

    pub fn needs_blemish_key(self) -> bool {
        // The dark-circle template is part of its own native model identity.
        self.allows_sparse_key() && self != Self::DarkCircles
    }

    pub fn needs_native_pixels(self) -> bool {
        matches!(self, Self::StripCandidate | Self::Hair | Self::Lip)
    }
}
