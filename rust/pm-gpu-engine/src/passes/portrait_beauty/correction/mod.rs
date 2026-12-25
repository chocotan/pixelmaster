//! Production blemish Hessian → Spotless → pouch, before the other S3 operators.
//!
//! `encode_byte` consumes original sRGB byte RGB + original fine/coarse lowpasses
//! and native masks [protected face, protected body, face*pouch, unpatched face].
//! It returns the post-pouch byte attachment, without a linear/HDR roundtrip.
//! The diagnostic linear wrapper prepares those references and restores the
//! original positive HDR residual exactly once. A full S3 factory should use
//! the byte entry and perform its one final restore after all S3 operators.
mod pass;
mod plan;
mod validate;
use super::{moisture::SourcePrecision, BeautyInputs};
use crate::uniforms::beauty::BeautyParams;
use anyhow::{ensure, Result};
pub use pass::CorrectionPass;
pub use plan::{CorrectionImage, CorrectionPlan, CorrectionResources};

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct CorrectionParams {
    /// UI slider units: blemish, dark_circle; last two lanes reserved zero.
    pub degrees: [f32; 4],
}
unsafe impl bytemuck::Zeroable for CorrectionParams {}
unsafe impl bytemuck::Pod for CorrectionParams {}
impl CorrectionParams {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.degrees[..2]
                .iter()
                .all(|v| v.is_finite() && (-100. ..=100.).contains(v))
                && self.degrees[2..] == [0., 0.],
            "S3 correction invalid degree/reserved lanes"
        );
        Ok(())
    }
    /// Native byte graph clamps negative degrees to zero.
    pub fn is_identity(&self) -> bool {
        self.degrees[..2].iter().all(|v| *v <= 0.)
    }
    pub(crate) fn blemish(&self) -> bool {
        self.degrees[0] > 0.
    }
    pub(crate) fn pouch(&self) -> bool {
        self.degrees[1] > 0.
    }
    pub(crate) fn enabled(&self) -> bool {
        // tone_color.cpp's production outer gate, unlike the inner byte graph.
        self.degrees[..2].iter().any(|v| v.abs() > 0.00001)
    }
}
impl TryFrom<&BeautyParams> for CorrectionParams {
    type Error = anyhow::Error;
    fn try_from(p: &BeautyParams) -> Result<Self> {
        p.validate()?;
        ensure!([p.face_hl[0],p.body_hl[0],p.smooth[0],p.smooth[2],p.smooth[3],p.repair[2],p.repair[3],p.unify[0],p.unify[1],p.unify[2],p.moisturize[0],p.moisturize[1]].iter().all(|v| *v == 0.), "S3 correction leaf accepts only blemish/dark_circle; composition requires the ordered factory");
        let out = Self {
            degrees: [p.repair[0], p.repair[1], 0., 0.],
        };
        out.validate()?;
        Ok(out)
    }
}

/// Provenance for source-domain references, geometry, masks and repair occupancy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CorrectionKey {
    pub source_id: u64,
    pub source_revision: u64,
    pub mask_revision: u64,
    pub geometry_revision: u64,
    pub repair_revision: u64,
    pub canvas: [u32; 2],
}
impl CorrectionKey {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.source_id > 0
                && self.source_revision > 0
                && self.mask_revision > 0
                && self.canvas.iter().all(|v| *v > 0),
            "S3 correction missing source/mask provenance"
        );
        Ok(())
    }
    pub fn require_key(&self, current: Self) -> Result<()> {
        self.validate()?;
        current.validate()?;
        ensure!(
            *self == current,
            "S3 correction stale source/mask/geometry/repair epoch"
        );
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub struct InpaintProtection<'a> {
    /// Original-source occupancy: R=0 unpatched, R>0 covered by inpaint.
    /// A source-owned 1x1 zero lookup is the repeat-edge empty state at epoch 0.
    /// Nonempty lookups retain their actual source extent, never proxy/canvas size.
    pub occupancy: &'a wgpu::Texture,
    pub key: CorrectionKey,
}
#[derive(Clone, Copy)]
pub struct CorrectionInputs<'a> {
    pub beauty: BeautyInputs<'a>,
    pub source_precision: SourcePrecision,
    pub key: CorrectionKey,
    pub inpaint: Option<InpaintProtection<'a>>,
}
#[derive(Clone, Copy)]
pub struct CorrectionByteState<'a> {
    /// All four textures are full-canvas RGBA8Uint. RGB lanes are integer bytes.
    pub source: &'a wgpu::Texture,
    pub fine: &'a wgpu::Texture,
    pub coarse: &'a wgpu::Texture,
    /// Native channel order, including actual unpatched-mask protection.
    pub masks: &'a wgpu::Texture,
    pub key: CorrectionKey,
}
