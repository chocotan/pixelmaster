use crate::uniforms::tone::ToneParams;
use anyhow::{bail, Result};
use wgpu::util::DeviceExt;
#[path = "s5_tone_local/luts.rs"]
mod luts;
pub use luts::white_balance_matrix_input;
mod pipeline;
mod encode;
pub mod hdr;

/// Auxiliary fields must already use the S1-warped output pixel coordinates.
/// Their producers must use pre-S2 sampled luma and source-space guide sampling,
/// not a blur of S4's beauty output (Halide tone_color.cpp, lines 394..498).
/// Sampled luma = Rec.709 linear-sRGB luma after S1 lens effects/inpaint. Halo
/// pixels reevaluate S1 at x/y +/-1; clamping the rendered output is not equivalent.
/// The source guide uses source_cache.cpp's first mip with both extents <=512;
/// channel 1 is nonnegative, unbounded linear luma, before WB/exposure/beauty.
/// Sample it bilinearly with repeat-edge at (full_xy+.5)*guide_size/source_size-.5.
#[derive(Default)]
pub struct ToneAux<'a> {
    /// RGBA32/16Float = sampled luma, radius-1 cross-blur (4*L+cardinals)/8,
    /// guide channel-1 luma, source-guide base (center*4 + +/-3,+/-6 cardinals)/12.
    /// The +/-3 and +/-6 offsets are guide pixels, applied BEFORE bilinear sampling.
    pub detail: Option<&'a wgpu::Texture>,
    /// RGBA32/16Float = abs(L(x+1)-L(x-1))+abs(L(y+1)-L(y-1)),
    /// full-coordinate inpaint alpha * repair_strength, unused, unused.
    pub support: Option<&'a wgpu::Texture>,
    /// Three RGBA32/16Float array layers, in Halide's 12-control order:
    /// exposure/contrast/brightness/highlights, shadows/whites/blacks/texture,
    /// clarity/dehaze/vibrance/saturation. Dehaze belongs to S2, already consumed there.
    pub local_controls: Option<&'a wgpu::Texture>,
    /// When present, local_controls is a <=512 source grid; RG are S1 normalized
    /// source centers, core-sized RGBA32Float. All 12 channels are sampled nearest
    /// using floor(control_xy+.5), as in tone_color.cpp; None retains core-sized controls.
    pub local_coordinates: Option<&'a wgpu::Texture>,
}

pub struct TonePass {
    native_hdr: bool,
    pipelines: [wgpu::ComputePipeline; 2],
    layout: wgpu::BindGroupLayout,
    output_format: wgpu::TextureFormat,
    zero: wgpu::Texture,
    zero_local: wgpu::Texture,
    luts: wgpu::Buffer,
}

impl TonePass {
    /// Immutable LUT bytes only; fallback textures are separate existing pass resources.
    /// The asset owner reserves IMMUTABLE_ASSET_BYTES before creating this pass.
    pub fn resident_gpu_bytes(&self) -> u64 {
        self.luts.size()
    }

}
