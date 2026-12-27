//! Fixed-point production Portraiture [0,0,0,20,3], packed integer buffers.
mod byte;
mod lut;
pub use byte::{byte_shader_sources, byte_shader_sources_from_components};
pub use lut::{table_bytes, MOISTURE_TABLE_BYTES};
mod node;
mod pass;
mod plan;
use super::BeautyInputs;
use anyhow::{ensure, Result};
pub use node::MoistureNode;
pub use pass::MoisturePass;
pub use plan::{BufferImage, BufferSlot, MoistureDependency, MoisturePlan, MoistureResources};
/// Spatial filter stride matching 2048px preview physical reach on 4K/45MP exports (`1` for <=2560px).
pub fn scale_step(width: u32, height: u32) -> u32 {
    let long = width.max(height);
    if long <= 2560 {
        1
    } else {
        ((long as f32 / 2048.0).round() as u32).clamp(2, 4)
    }
}
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct MoistureParams {
    pub face_amount: f32,
    pub body_amount: f32,
    pub reserved: [f32; 2],
}
unsafe impl bytemuck::Zeroable for MoistureParams {}
unsafe impl bytemuck::Pod for MoistureParams {}
impl MoistureParams {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            [self.face_amount, self.body_amount]
                .iter()
                .all(|v| v.is_finite() && (0. ..=100.).contains(v))
                && self.reserved == [0.; 2],
            "S3 moisture invalid controls"
        );
        Ok(())
    }
    pub fn is_identity(&self) -> bool {
        self.face_amount <= 0.01 && self.body_amount <= 0.01
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum SourcePrecision {
    LinearRgba16,
    LinearRgba32,
}
impl SourcePrecision {
    pub fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::LinearRgba16 => wgpu::TextureFormat::Rgba16Float,
            Self::LinearRgba32 => wgpu::TextureFormat::Rgba32Float,
        }
    }
}
#[derive(Clone, Copy)]
pub struct MoistureInputs<'a> {
    pub beauty: BeautyInputs<'a>,
    pub source_precision: SourcePrecision,
}
