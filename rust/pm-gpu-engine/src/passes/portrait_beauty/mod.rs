//! S3 operator plugins with byte-exact attachment boundaries around linear sRGB.
//! Early surface, signed texture, post-texture HLFreq and late clarity are separate
//! strategies. Their ordered graph composition and remaining beauty controls are
//! not silently replaced by a generic smoothing filter. See README.md.
pub mod arithmetic;
pub use arithmetic::NativeArithmetic;
pub mod composition;
pub mod correction;
pub mod unification;
pub mod clarity;
mod clarity_node;
pub mod resource_plan;
pub mod surface_lut;
pub mod surface_plan;
pub mod texture;
pub mod statistics;
pub mod moisture;
pub mod glow;
pub use clarity_node::ClarityNode;
mod surface;
mod surface_dispatch;
pub use surface::SurfacePass;
mod surface_node;
pub use surface_node::SurfaceNode;
pub mod blur;
pub mod hlf_math;
mod frequency;
mod node;
use anyhow::{ensure, Result};
pub use frequency::FrequencyPass;
pub use node::BeautyNode;
use resource_plan::MaskCoverage;
#[derive(Clone, Copy)]
pub struct BeautyInputs<'a> {
    /// Full-source RGBA8Unorm: face, feature protection, body, pouch.
    pub face_mask: Option<&'a wgpu::Texture>,
    /// Full-canvas RGBA32Float; RG = S1 normalized full-source centers.
    pub source_fields: Option<&'a wgpu::Texture>,
    /// Trusted CPU/AI producer summary; Empty aliases input with no allocation.
    pub coverage: MaskCoverage,
    pub mask_revision: u64,
    pub geometry_revision: u64,
    pub canvas: [u32; 2],
    pub tile_origin: [u32; 2],
}
impl BeautyInputs<'_> {
    /// Keep the original field order and coverage encoding. Nodes with extra
    /// inputs can append their revisions before computing the fingerprint.
    fn mask_geometry_key(&self) -> impl std::hash::Hash {
        (
            self.mask_revision,
            self.geometry_revision,
            self.canvas,
            self.tile_origin,
            self.coverage as u8,
        )
    }

    fn validate(&self, width: u32, height: u32) -> Result<()> {
        ensure!(self.canvas==[width,height]&&self.tile_origin==[0,0],"S3 portrait passes require a full canvas; explicit tile ROI/halo scheduling is not yet integrated");
        ensure!(
            self.mask_revision > 0,
            "S3 requires a revisioned face/body mask"
        );
        let mask = self
            .face_mask
            .ok_or_else(|| anyhow::anyhow!("S3 missing face/body mask"))?;
        let fields = self
            .source_fields
            .ok_or_else(|| anyhow::anyhow!("S3 missing normalized source fields"))?;
        ensure!(
            mask.format() == wgpu::TextureFormat::Rgba8Unorm,
            "S3 mask must be RGBA8Unorm face/protection/body/pouch"
        );
        ensure!(
            (fields.width(), fields.height(), fields.format())
                == (width, height, wgpu::TextureFormat::Rgba32Float),
            "S3 source-fields extent or format mismatch"
        );
        ensure!(
            mask.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && fields
                    .usage()
                    .contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "S3 masks/fields must be sampleable"
        );
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
/// Compositions can encode more than 255 dispatches across the face and body ROIs.
pub enum BeautyDispatch<Count = u8> {
    Bypassed,
    Encoded { dispatches: Count },
}
