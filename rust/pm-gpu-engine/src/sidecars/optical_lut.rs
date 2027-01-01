//! Source-owned S1 optical correction LUT host material, GPU residency, and revisions.
use super::{
    buffers,
    publisher::{SidecarMaterial, VersionedPublisher},
    SidecarStore,
};
use crate::{passes::s1_geometry::OpticalLutBinding, texture_pool::TexturePool, GpuContext};
use anyhow::{anyhow, ensure, Result};
use pm_render_contract::OpticalCorrectionLut;

#[derive(Clone)]
pub(crate) struct ActiveOpticalLut {
    pub buffer: wgpu::Buffer,
    pub revision: u64,
    pub content_hash: u64,
}

impl ActiveOpticalLut {
    pub(crate) fn binding<'a>(&'a self, device: &'a wgpu::Device) -> OpticalLutBinding<'a> {
        OpticalLutBinding {
            owner: device,
            buffer: &self.buffer,
            revision: self.revision,
            content_hash: self.content_hash,
        }
    }
}

pub(super) type OpticalLutSlot = VersionedPublisher<Box<OpticalCorrectionLut>>;

impl SidecarMaterial for Box<OpticalCorrectionLut> {
    type Resident = ActiveOpticalLut;
    const NAME: &'static str = "optical LUT";

    fn bytes(&self) -> u64 {
        OpticalCorrectionLut::BYTE_SIZE as u64
    }

    fn upload(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        old_bytes: u64,
        revision: u64,
    ) -> Result<Self::Resident> {
        let buffer = buffers::upload(
            ctx,
            pool,
            old_bytes,
            &self.to_le_bytes(),
            "S1 optical correction LUT",
        )?;
        Ok(ActiveOpticalLut {
            buffer,
            revision,
            content_hash: self.content_hash(),
        })
    }
}

impl SidecarStore {
    pub fn optical_lut_revision(&self) -> u64 {
        self.optical.revision()
    }

    pub(crate) fn optical_lut_snapshot(&self) -> Option<ActiveOpticalLut> {
        self.optical.resident().cloned()
    }

    pub fn set_optical_lut(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        lut: Option<&OpticalCorrectionLut>,
    ) -> Result<u64> {
        let Some(lut) = lut else {
            ctx.check_cancellation()?;
            self.clear_optical_lut(pool)?;
            return Ok(self.optical.revision());
        };
        ensure!(
            self.source.is_some(),
            "optical LUT requires a loaded source"
        );
        lut.validate()
            .map_err(|msg| anyhow!("invalid optical LUT: {msg}"))?;
        self.optical.publish(
            ctx,
            pool,
            self.gpu_bytes(),
            |host| **host == *lut,
            || Box::new(*lut),
        )
    }

    pub fn clear_optical_lut(&mut self, pool: &mut TexturePool) -> Result<()> {
        self.optical.clear(pool, self.gpu_bytes())
    }

    pub(crate) fn ensure_optical_lut(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
    ) -> Result<()> {
        if !self.optical.is_present() {
            return Ok(());
        }
        ensure!(
            self.source == Some(source),
            "optical LUT belongs to another source revision"
        );
        self.optical.ensure_resident(ctx, pool, self.gpu_bytes())
    }

    pub(crate) fn validate_display_optical_lut(&self, source: (u64, u64)) -> Result<()> {
        if !self.optical.is_present() {
            return Ok(());
        }
        ensure!(
            self.source == Some(source),
            "optical LUT belongs to another source revision"
        );
        ensure!(
            self.optical.resident().is_some(),
            "display texture requires resident optical LUT"
        );
        Ok(())
    }
}
