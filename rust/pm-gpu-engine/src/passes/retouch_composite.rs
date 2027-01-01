//! GPU ROI patch bilinear compositor (`RetouchCompositePass`) and linear-light L3 color transfer (`TransferL3Pass`).

mod atlas;
mod composite;
mod keep_texture;
pub(crate) mod resize;
mod rgba8;
mod transfer_l3;

#[cfg(test)]
mod tests;

use anyhow::Result;

pub use atlas::{RetouchAtlasCacheMissError, RetouchAtlasHostSlices, RetouchDeltaAtlas};
pub use composite::{
    GpuRetouchOp, RetouchBlendMode, RetouchCompositeOp, RetouchCompositePass, RetouchPatchDesc,
};
pub use keep_texture::{
    keep_texture_gain_and_soften, GpuRetouchKeepTexture, RetouchKeepTextureInputs,
    RetouchKeepTexturePass, RetouchKeepTextureStage,
};
pub use rgba8::RetouchRgba8Pass;
pub use transfer_l3::{RetouchL3TransferStage, TransferL3Inputs, TransferL3Pass};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RetouchColorSpace {
    /// Working buffer is scene-linear RGB; shader converts linear<->sRGB around canonical [0,1] blends.
    LinearSrgb,
    /// Working buffer is already canonical [0,1] sRGB float (matches CPU `stages.rs` directly).
    CanonicalSrgb,
}

#[derive(Clone, Copy)]
pub struct RetouchPipelineStage<'a> {
    pub ops: &'a [RetouchCompositeOp<'a>],
    pub color_space: RetouchColorSpace,
    pub l3_transfer: Option<RetouchL3TransferStage<'a>>,
    pub revision_fingerprint: u64,
}

const SHADER_SOURCE: &str = include_str!(concat!(env!("OUT_DIR"), "/retouch_composite.wgsl"));

fn format_shader(output_format: wgpu::TextureFormat) -> Result<String> {
    match output_format {
        wgpu::TextureFormat::Rgba16Float => Ok(SHADER_SOURCE.to_owned()),
        wgpu::TextureFormat::Rgba32Float => Ok(super::precision::storage_format(
            SHADER_SOURCE,
            &["dst_tex", "l3_out", "conv_work_out", "kt_dst_tex"],
            output_format,
        )),
        _ => anyhow::bail!(
            "RetouchComposite/TransferL3 output format must be Rgba16Float or Rgba32Float"
        ),
    }
}
