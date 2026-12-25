//! S4 factory/node facade. Resource preparation and pixel math are separate layers.
mod bindings;
mod curve_asset;
mod curves;
mod gpu;
mod pipeline;
mod statistics;
mod validation;

pub use crate::uniforms::skin::{ActiveFace, SkinPreset, SkinToneParams, SkinToneStats};
pub use bindings::SkinLutBindings;
pub use curve_asset::CURVE_ASSET_BYTES;
pub use gpu::SkinTonePass;
pub(crate) use statistics::is_grey_source_mip;
pub use statistics::{
    measure_skin_mean, SkinMeanMask, SkinMeanMeasurement, SkinMeanPixels, SkinMeanSource,
};

use crate::aux::local_controls::PackedMask;
use crate::graph::node::{NodeId, RenderPassNode};
use crate::uniforms::skin::SkinToneUniform;

#[derive(Clone, Copy)]
pub struct SkinMasks<'a> {
    /// Original-source RGBA U8 = skin, feature protection, body, under-eye.
    /// This must already reflect the SDK's requested active-face selection.
    pub face: PackedMask<'a>,
    /// Original-source 4-person x17 semantic U8 bank. None explicitly means no
    /// semantic bank, matching the legacy zero fallback (including teeth exclusion).
    pub semantics: Option<PackedMask<'a>>,
    pub active_face: ActiveFace,
    /// A producer-verified all-zero face/body bank is a zero-dispatch identity.
    pub has_skin: bool,
}

#[derive(Clone, Copy, Default)]
pub struct SkinToneInputs<'a> {
    pub masks: Option<SkinMasks<'a>>,
    /// Core-sized RGBA32Float from S1: RG=(frame_warp.full_xy+.5)/full_source_size.
    /// This is the source position AFTER crop/lens/long-legs/flow geometry, not
    /// output UV. Native sampled_warp is an IR-split copy of that same warp.
    /// Masks use these normalized full-source centers with repeat-edge filtering.
    pub geometry: Option<&'a wgpu::Texture>,
    pub statistics: Option<SkinToneStats>,
    /// Must cover source/mask generations, active-face selection, geometry and stats.
    pub revision_hash: u64,
}

/// Borrows the complete prepared LUT set through queue submission. Registry mutation
/// (and therefore eviction) is impossible while this node remains borrowed.
pub struct SkinToneNode<'a> {
    pub(super) pass: &'a SkinTonePass,
    pub(super) packed: SkinToneUniform,
    pub(super) inputs: SkinToneInputs<'a>,
    pub(super) luts: Option<SkinLutBindings<'a>>,
    pub(super) curves: Option<&'a wgpu::Buffer>,
    pub(super) identity: bool,
    pub(super) output_format: wgpu::TextureFormat,
}
impl RenderPassNode for SkinToneNode<'_> {
    fn id(&self) -> NodeId {
        NodeId::SkinToneLut
    }
    fn output_format(&self) -> wgpu::TextureFormat {
        self.output_format
    }
    fn parameters(&self) -> &[u8] {
        bytemuck::bytes_of(&self.packed)
    }
    fn sidecar_hash(&self) -> u64 {
        self.inputs.revision_hash
    }
    fn is_identity(&self) -> bool {
        self.identity
    }
    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
    ) -> anyhow::Result<()> {
        if self.identity {
            return Ok(());
        }
        self.pass.encode(device, encoder, input, output, self)
    }
}
