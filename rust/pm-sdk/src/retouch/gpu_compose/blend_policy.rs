//! Declarative ROI GPU blend policy, atlas cache key mixing, and backend eligibility checks.

#[cfg(feature = "wgpu-backend")]
use pm_engine::backend::{RetouchAtlasHostSlices, RetouchBlendMode, RetouchPatchDesc};

#[cfg(feature = "wgpu-backend")]
use crate::retouch::params::SparseSubParams;
#[cfg(feature = "wgpu-backend")]
use crate::retouch::registry::{ExecKind, StageId};
use crate::retouch::registry::COUNT;
use crate::retouch::Cache;
#[cfg(feature = "wgpu-backend")]
use crate::retouch::{Pixels, StageData};

#[cfg(feature = "wgpu-backend")]
#[derive(Clone, Copy, Debug)]
pub(super) struct ResolvedRoiBlend {
    pub mode: RetouchBlendMode,
    pub degree: f32,
    pub wocan_keep: f32,
    pub sub_params: [f32; 4],
    pub do_feather: bool,
    pub mask_div_080: bool,
}

#[cfg(feature = "wgpu-backend")]
impl ResolvedRoiBlend {
    pub(super) fn into_patch_desc(
        self,
        roi_rect: [i32; 4],
        patch_extent: [u32; 2],
    ) -> RetouchPatchDesc {
        RetouchPatchDesc {
            roi_rect,
            patch_extent,
            mode: self.mode,
            degree: self.degree,
            wocan_keep: self.wocan_keep,
            sub_params: self.sub_params,
            do_feather: self.do_feather,
            mask_alpha_div_080: self.mask_div_080,
        }
    }
}

#[cfg(feature = "wgpu-backend")]
pub(super) type PlannedGpuOp<'a> = (u64, RetouchPatchDesc, RetouchAtlasHostSlices<'a>);

#[cfg(feature = "wgpu-backend")]
pub(super) fn base_host_slices<'a>(
    extent: [u32; 2],
    delta_f32: &'a [f32],
) -> RetouchAtlasHostSlices<'a> {
    RetouchAtlasHostSlices {
        extent,
        delta_f32,
        mask_f32: None,
        mask_u8: None,
        body_mask_f32: None,
        wocan_mask_f32: None,
        multihead_f32: None,
        high_freq_f32: None,
        use_f32_delta: false,
    }
}

#[cfg(feature = "wgpu-backend")]
pub(super) fn lerp_endpoint_op<'a>(
    atlas_key: u64,
    extent: [u32; 2],
    degree: f32,
    delta_f32: &'a [f32],
    mask_f32: Option<&'a [f32]>,
) -> PlannedGpuOp<'a> {
    let desc = RetouchPatchDesc {
        roi_rect: [0, 0, extent[0] as i32, extent[1] as i32],
        patch_extent: extent,
        mode: RetouchBlendMode::LerpEndpoint,
        degree,
        wocan_keep: 0.0,
        sub_params: [0.0; 4],
        do_feather: false,
        mask_alpha_div_080: false,
    };
    (atlas_key, desc, RetouchAtlasHostSlices { mask_f32, ..base_host_slices(extent, delta_f32) })
}

#[cfg(feature = "wgpu-backend")]
#[inline]
pub(super) fn splitmix_atlas_key(
    tag: u64,
    kind: u64,
    width: u32,
    height: u32,
    sub_idx: u64,
) -> u64 {
    let extent = (u64::from(width) << 32) | u64::from(height);
    let mixed = tag
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(kind.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(extent.wrapping_mul(0xD6E8_FEB8_6659_FD93))
        .wrapping_add(sub_idx.wrapping_mul(0x94D0_49BB_1331_11EB));
    pm_render_contract::math::splitmix64(mixed).max(1)
}

#[cfg(feature = "wgpu-backend")]
#[derive(Clone, Copy, Debug)]
struct RoiBlendContext {
    wocan_keep: f32,
    sub: SparseSubParams,
    has_body_mask: bool,
    has_wocan: bool,
    has_multihead: bool,
}

#[cfg(feature = "wgpu-backend")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LeftRightChannel {
    Flw,
    Sypt,
}

#[cfg(feature = "wgpu-backend")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ClothesLayer {
    Coarse,
    Detail,
}

/// Declarative ROI GPU blend strategy dispatched purely by `StageId`.
#[cfg(feature = "wgpu-backend")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RoiBlendStrategy {
    StandardLinear,
    BlemishMultiHead,
    DoubleChin,
    LeftRightSplit(LeftRightChannel),
    BeardProtect,
    EyebagWocan,
    MaskSupportOnly,
    ClothesTopBottom(ClothesLayer),
    BodyNeutralGraySat,
}

/// Pure declarative mapping from a registered retouch stage to its GPU ROI blend strategy.
#[cfg(feature = "wgpu-backend")]
#[inline]
pub(super) const fn strategy_for(stage_id: StageId) -> RoiBlendStrategy {
    match stage_id {
        StageId::FaceBlemish => RoiBlendStrategy::BlemishMultiHead,
        StageId::DoubleChin => RoiBlendStrategy::DoubleChin,
        StageId::NasolabialFolds => RoiBlendStrategy::LeftRightSplit(LeftRightChannel::Flw),
        StageId::EyelidTape => RoiBlendStrategy::LeftRightSplit(LeftRightChannel::Sypt),
        StageId::BeardShadow | StageId::BeardStubble => RoiBlendStrategy::BeardProtect,
        StageId::EyeDarkCircles | StageId::EyeBag => RoiBlendStrategy::EyebagWocan,
        StageId::TattooRemove
        | StageId::EyelidEnhance
        | StageId::HairGloss
        | StageId::TeethRepair
        | StageId::JawlineEnhance
        | StageId::FaceDeoil
        | StageId::FaceMole
        | StageId::LipWrinkles
        | StageId::NeckWrinkles
        | StageId::BodyBlemish => RoiBlendStrategy::MaskSupportOnly,
        StageId::ClothesWrinkleCoarse => RoiBlendStrategy::ClothesTopBottom(ClothesLayer::Coarse),
        StageId::ClothesWrinkleDetail => RoiBlendStrategy::ClothesTopBottom(ClothesLayer::Detail),
        StageId::BodyNeutralGray => RoiBlendStrategy::BodyNeutralGraySat,
        _ => RoiBlendStrategy::StandardLinear,
    }
}

#[cfg(feature = "wgpu-backend")]
impl RoiBlendStrategy {
    #[inline]
    fn resolve(self, ctx: RoiBlendContext, base: ResolvedRoiBlend) -> ResolvedRoiBlend {
        match self {
            Self::StandardLinear => resolve_standard_linear(ctx, base),
            Self::BlemishMultiHead => resolve_blemish_multihead(ctx, base),
            Self::DoubleChin => resolve_double_chin(ctx, base),
            Self::LeftRightSplit(channel) => resolve_left_right_split(channel, ctx, base),
            Self::BeardProtect => resolve_beard_protect(ctx, base),
            Self::EyebagWocan => resolve_eyebag_wocan(ctx, base),
            Self::MaskSupportOnly => resolve_mask_support_only(base),
            Self::ClothesTopBottom(layer) => resolve_clothes_top_bottom(layer, ctx, base),
            Self::BodyNeutralGraySat => resolve_body_neutral_gray_sat(base),
        }
    }
}

#[cfg(feature = "wgpu-backend")]
#[inline]
fn base_roi_blend(
    stage_id: StageId,
    degree: f32,
    rois_len: usize,
    pre_upsampled_sparse: bool,
) -> ResolvedRoiBlend {
    let deg = (degree / 100.0).clamp(0.0, 1.0);
    let normalize_multi_roi = matches!(
        stage_id.spec().exec,
        ExecKind::RoiPatch {
            normalize_multi_roi: true,
            ..
        }
    );
    let do_feather = if pre_upsampled_sparse {
        false
    } else {
        stage_id == StageId::ArmpitFold || (normalize_multi_roi && rois_len > 1)
    };
    let mask_div_080 = if pre_upsampled_sparse {
        false
    } else {
        stage_id != StageId::FaceBlemish
            && stage_id != StageId::BodyNeutralGray
            && !matches!(stage_id, StageId::HairFlyaway | StageId::HairStrand)
    };
    ResolvedRoiBlend {
        mode: RetouchBlendMode::Standard,
        degree: deg,
        wocan_keep: 0.0,
        sub_params: [0.0; 4],
        do_feather,
        mask_div_080,
    }
}

#[cfg(feature = "wgpu-backend")]
#[inline]
fn resolve_standard_linear(ctx: RoiBlendContext, base: ResolvedRoiBlend) -> ResolvedRoiBlend {
    if ctx.has_body_mask {
        ResolvedRoiBlend {
            mode: RetouchBlendMode::BodyMask080,
            mask_div_080: false,
            ..base
        }
    } else if ctx.has_wocan && ctx.wocan_keep > 0.0 {
        ResolvedRoiBlend {
            mode: RetouchBlendMode::WocanKeep,
            wocan_keep: ctx.wocan_keep.clamp(0.0, 1.0),
            ..base
        }
    } else {
        base
    }
}

#[cfg(feature = "wgpu-backend")]
#[inline]
fn resolve_blemish_multihead(ctx: RoiBlendContext, base: ResolvedRoiBlend) -> ResolvedRoiBlend {
    if !ctx.has_multihead {
        return resolve_standard_linear(ctx, base);
    }
    ResolvedRoiBlend {
        mode: RetouchBlendMode::BlemishMultiHead,
        sub_params: [
            ctx.sub.blemish_acne,
            ctx.sub.blemish_spot,
            ctx.sub.blemish_texture,
            0.0,
        ],
        mask_div_080: false,
        ..base
    }
}

#[cfg(feature = "wgpu-backend")]
#[inline]
fn resolve_double_chin(ctx: RoiBlendContext, base: ResolvedRoiBlend) -> ResolvedRoiBlend {
    ResolvedRoiBlend {
        mode: RetouchBlendMode::Sxb,
        sub_params: [ctx.sub.sxb_master, ctx.sub.sxb_cd, ctx.sub.sxb_yy, 0.0],
        do_feather: false,
        mask_div_080: false,
        ..base
    }
}

#[cfg(feature = "wgpu-backend")]
#[inline]
fn resolve_left_right_split(
    channel: LeftRightChannel,
    ctx: RoiBlendContext,
    base: ResolvedRoiBlend,
) -> ResolvedRoiBlend {
    let (left, right) = match channel {
        LeftRightChannel::Flw => (ctx.sub.flw_left, ctx.sub.flw_right),
        LeftRightChannel::Sypt => (ctx.sub.sypt_left, ctx.sub.sypt_right),
    };
    if !ctx.has_body_mask && (left > 0.0 || right > 0.0) {
        ResolvedRoiBlend {
            mode: RetouchBlendMode::FlwLeftRight,
            wocan_keep: right,
            sub_params: [left, 0.0, 0.0, 0.0],
            mask_div_080: false,
            ..base
        }
    } else {
        resolve_mask_support_only(base)
    }
}

#[cfg(feature = "wgpu-backend")]
#[inline]
fn resolve_beard_protect(ctx: RoiBlendContext, base: ResolvedRoiBlend) -> ResolvedRoiBlend {
    ResolvedRoiBlend {
        mode: RetouchBlendMode::QhqProtect,
        sub_params: [0.0, ctx.sub.huxu_protect, 0.0, 0.0],
        mask_div_080: false,
        ..base
    }
}

#[cfg(feature = "wgpu-backend")]
#[inline]
fn resolve_eyebag_wocan(ctx: RoiBlendContext, base: ResolvedRoiBlend) -> ResolvedRoiBlend {
    ResolvedRoiBlend {
        mode: RetouchBlendMode::MaskSupportOnly,
        wocan_keep: if ctx.has_wocan {
            ctx.wocan_keep.clamp(0.0, 1.0)
        } else {
            0.0
        },
        mask_div_080: false,
        ..base
    }
}

#[cfg(feature = "wgpu-backend")]
#[inline]
fn resolve_mask_support_only(base: ResolvedRoiBlend) -> ResolvedRoiBlend {
    ResolvedRoiBlend {
        mode: RetouchBlendMode::MaskSupportOnly,
        mask_div_080: false,
        ..base
    }
}

#[cfg(feature = "wgpu-backend")]
#[inline]
fn resolve_clothes_top_bottom(
    layer: ClothesLayer,
    ctx: RoiBlendContext,
    base: ResolvedRoiBlend,
) -> ResolvedRoiBlend {
    let (top, bottom) = match layer {
        ClothesLayer::Coarse => (ctx.sub.clothes_coarse_top, ctx.sub.clothes_coarse_bottom),
        ClothesLayer::Detail => (ctx.sub.clothes_detail_top, ctx.sub.clothes_detail_bottom),
    };
    if top > 0.0 || bottom > 0.0 {
        ResolvedRoiBlend {
            mode: RetouchBlendMode::ClothesTopBottom,
            wocan_keep: bottom,
            sub_params: [top, 0.0, 0.0, 0.0],
            mask_div_080: false,
            ..base
        }
    } else {
        resolve_standard_linear(ctx, base)
    }
}

#[cfg(feature = "wgpu-backend")]
#[inline]
fn resolve_body_neutral_gray_sat(base: ResolvedRoiBlend) -> ResolvedRoiBlend {
    ResolvedRoiBlend {
        mode: RetouchBlendMode::BodyNeutralGraySat,
        mask_div_080: false,
        ..base
    }
}

#[cfg(feature = "wgpu-backend")]
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_roi_blend(
    stage_id: StageId,
    degree: f32,
    wocan_keep: f32,
    sub: SparseSubParams,
    rois_len: usize,
    has_body_mask: bool,
    has_wocan: bool,
    has_multihead: bool,
    pre_upsampled_sparse: bool,
) -> ResolvedRoiBlend {
    let base = base_roi_blend(stage_id, degree, rois_len, pre_upsampled_sparse);
    let ctx = RoiBlendContext {
        wocan_keep,
        sub,
        has_body_mask,
        has_wocan,
        has_multihead,
    };
    strategy_for(stage_id).resolve(ctx, base)
}

/// True when GPU delta sequence compositing supports all active stages in `cache` natively.
#[cfg(feature = "wgpu-backend")]
pub(in crate::retouch) fn can_use_gpu_composite(
    engine: Option<&dyn pm_engine::RenderBackend>,
    cache: &Cache,
    strengths: &[f32; COUNT],
    _keep_texture: f32,
) -> bool {
    let Some(engine) = engine else {
        return false;
    };
    if !engine.supports_gpu_retouch_composite() {
        return false;
    }
    if strengths[StageId::FaceTexturedSmooth.index()] > 1.0
        || strengths[StageId::EyeBag.index()] > 0.0
        || strengths[StageId::HairSmooth.index()] > 0.0
        || strengths[StageId::JawlineEnhance.index()] > 0.0
        || strengths[StageId::FaceNeutralGrayFlat.index()] > 0.0
        || strengths[StageId::FaceNeutralGrayStereo.index()] > 0.0
        || strengths[StageId::DoubleChinShadow.index()] > 0.0
    {
        return false;
    }
    let n_rgba = cache
        .base
        .width
        .checked_mul(cache.base.height)
        .and_then(|px| px.checked_mul(4))
        .map(|n| n as usize);
    if n_rgba != Some(cache.base.rgba.len()) || cache.base.width == 0 || cache.base.height == 0 {
        return false;
    }
    for (i, &deg) in strengths.iter().enumerate() {
        if deg == 0.0 {
            continue;
        }
        if matches!(
            cache.stages[i].as_ref().map(|s| &s.data),
            Some(
                StageData::Full(Pixels::Disk { .. })
                    | StageData::Textured(_)
                    | StageData::Hyq(_)
                    | StageData::Qyd(_)
                    | StageData::QygV21(_)
                    | StageData::SkinDbFlat(_)
                    | StageData::SkinDbStereo(_)
                    | StageData::SxbV2Fold(_)
                    | StageData::SxbV2Shadow(_)
                    | StageData::JwV6(_)
                    | StageData::Wrinkles323(_)
                    | StageData::CwV6(_)
                    | StageData::HairSmooth(_)
                    | StageData::Jawline(_)
            )
        ) {
            return false;
        }
        if let Some(id) = StageId::from_index(i) {
            if let ExecKind::TiledFullFrame { mask_slot } = id.spec().exec {
                if matches!(cache.skin_masks[mask_slot.index()], Some(Pixels::Disk { .. })) {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(not(feature = "wgpu-backend"))]
pub(in crate::retouch) fn can_use_gpu_composite(
    _engine: Option<&dyn pm_engine::RenderBackend>,
    _cache: &Cache,
    _strengths: &[f32; COUNT],
    _keep_texture: f32,
) -> bool {
    false
}
