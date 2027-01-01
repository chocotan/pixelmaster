//! Declarative ROI GPU blend policy, atlas cache key mixing, and backend eligibility checks.

#[cfg(feature = "wgpu-backend")]
use pm_engine::backend::{RetouchAtlasHostSlices, RetouchBlendMode, RetouchPatchDesc};

#[cfg(feature = "wgpu-backend")]
use crate::retouch::params::SparseSubParams;
#[cfg(feature = "wgpu-backend")]
use crate::retouch::registry::{LeftRightChannel, RoiBlendStrategy, StageId};
use crate::retouch::registry::COUNT;
use crate::retouch::Cache;
#[cfg(feature = "wgpu-backend")]
use crate::retouch::StageData;
#[cfg(all(test, feature = "wgpu-backend"))]
use crate::retouch::Pixels;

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
    /// Old blemish caches may still contain a pore-detail image. With zero
    /// texture weight the shader never samples it, so omit its atlas upload.
    pub(super) fn detail_for_upload(self, plane: Option<&[f32]>) -> Option<&[f32]> {
        plane.filter(|_| {
            !matches!(self.mode, RetouchBlendMode::BlemishMultiHead) || self.sub_params[2] > 0.0
        })
    }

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
impl RoiBlendStrategy {
    #[inline]
    fn resolve(self, ctx: RoiBlendContext, base: ResolvedRoiBlend) -> ResolvedRoiBlend {
        match self {
            Self::StandardLinear => resolve_standard_linear(ctx, base),
            Self::BlemishMultiHead => resolve_blemish_multihead(ctx, base),
            Self::DoubleChin => resolve_double_chin(ctx, base),
            Self::LeftRightSplit(channel) => resolve_left_right_split(channel, ctx, base),
            Self::EyebagWocan => resolve_eyebag_wocan(ctx, base),
            Self::MaskSupportOnly => resolve_mask_support_only(base),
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
    let spec = stage_id.spec();
    let do_feather = !pre_upsampled_sparse && spec.feather_patch(rois_len);
    let mask_div_080 = !pre_upsampled_sparse
        && !spec.is_strand_repair()
        && !matches!(spec.roi_blend(), RoiBlendStrategy::BlemishMultiHead | RoiBlendStrategy::BodyNeutralGraySat);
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
            0.0,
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
    if let Some(weight) = sub.qhq_weight(stage_id).filter(|_| has_wocan) {
        return ResolvedRoiBlend {
            mode: RetouchBlendMode::QhqProtect,
            sub_params: [0.0, weight, 0.0, 0.0],
            mask_div_080: false,
            ..base
        };
    }
    let ctx = RoiBlendContext {
        wocan_keep,
        sub,
        has_body_mask,
        has_wocan,
        has_multihead,
    };
    stage_id.spec().roi_blend().resolve(ctx, base)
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
    if cache.base_rgb_f32_len().is_none()
        && crate::retouch::makeup_protect::Layer::active(cache.features.as_ref(), strengths).next().is_some()
    {
        return false;
    }
    use crate::retouch::request::StageRoute;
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
        let id = StageId::ALL[i];
        let route = StageRoute::base(id);
        // Preserve the legacy texture threshold before materialization. Once
        // an endpoint exists, its actual format decides whether it can upload.
        let cutoff = if route == StageRoute::Texture { 1.0 } else { 0.0 };
        if route.exact_material_only() && deg > cutoff {
            return false;
        }
        match cache.stages[i].as_ref().map(|stage| &stage.data) {
            None | Some(StageData::Sparse(_) | StageData::Gpu512(_)) => {}
            #[cfg(test)]
            Some(StageData::Full(Pixels::Memory(_))) => {}
            _ => return false,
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
