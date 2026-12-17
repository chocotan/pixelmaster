//! Additive WgpuRenderEngine helpers for GPU retouch delta compositing & L3 color transfer.

mod atlas_cache;
mod f32_paths;
mod pixel_trace;
mod sequence;
mod upload;

pub(crate) use atlas_cache::RetouchAtlasCache;
pub(crate) use upload::RetouchSequenceRuntime;

use crate::passes::retouch_composite::{
    GpuRetouchKeepTexture, GpuRetouchOp, RetouchColorSpace,
};
use crate::WgpuRenderEngine;
use anyhow::Result;

#[cfg(test)]
use crate::passes::retouch_composite::{RetouchAtlasHostSlices, RetouchPatchDesc};
#[cfg(test)]
use atlas_cache::Rgba8InputTransfers;

impl WgpuRenderEngine {
    /// Execute an ordered sequence of retouch patches (`LerpEndpoint` + sparse stages) and optional
    /// linear-light `TransferL3Pass` in one GPU command submission with `Rgba8Unorm` host I/O.
    pub fn composite_retouch_sequence_rgba8(
        &self,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        ops: &[GpuRetouchOp<'_>],
        color_space: RetouchColorSpace,
        l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        crop_rect_when_no_l3: [u32; 4],
    ) -> Result<Vec<u8>> {
        self.composite_retouch_sequence_rgba8_with_keep_texture(
            base_extent, base_rgba8, ops, color_space, l3_live, crop_rect_when_no_l3, None,
        )
    }

    /// Execute an ordered sequence of retouch patches, optional `NeutralGray` `keep_texture`
    /// GPU compute pass (`RetouchKeepTexturePass`), and optional linear-light `TransferL3Pass`
    /// in a single GPU command submission with `Rgba8Unorm` host I/O.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_retouch_sequence_rgba8_with_keep_texture(
        &self,
        base_extent: [u32; 2],
        base_rgba8: &[u8],
        ops: &[GpuRetouchOp<'_>],
        color_space: RetouchColorSpace,
        l3_live: Option<(&[u8], [u32; 2], [u32; 2], bool)>,
        crop_rect_when_no_l3: [u32; 4],
        keep_texture: Option<&GpuRetouchKeepTexture<'_>>,
    ) -> Result<Vec<u8>> {
        self.composite_retouch_sequence_rgba8_for_display(
            base_extent, base_rgba8, ops, color_space, l3_live, crop_rect_when_no_l3,
            keep_texture, None,
        )
    }
}

#[cfg(test)]
mod output_resize_tests;
#[cfg(test)]
mod residency_tests;
