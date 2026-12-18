//! Source-owned S1 optical correction LUT host material, GPU residency, and revisions.
use super::{buffers, SidecarStore};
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

#[derive(Default)]
pub(super) struct OpticalLutSlot {
    host: Option<Box<OpticalCorrectionLut>>,
    buffer: Option<wgpu::Buffer>,
    revision: u64,
    content_hash: u64,
}

impl OpticalLutSlot {
    pub(super) fn bytes(&self) -> u64 {
        self.buffer.as_ref().map_or(0, wgpu::Buffer::size)
    }

    pub(super) fn retained_host_bytes(&self) -> u64 {
        if self.host.is_some() {
            OpticalCorrectionLut::BYTE_SIZE as u64
        } else {
            0
        }
    }

    pub(super) fn revision(&self) -> u64 {
        self.revision
    }

    pub(super) fn has_lut(&self) -> bool {
        self.host.is_some()
    }

    pub(super) fn trim(&mut self) {
        self.buffer = None;
    }

    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }
}

impl SidecarStore {
    pub fn optical_lut_revision(&self) -> u64 {
        self.optical.revision()
    }

    #[allow(dead_code)]
    pub fn optical_lut_binding<'a>(
        &'a self,
        device: &'a wgpu::Device,
    ) -> Option<OpticalLutBinding<'a>> {
        self.optical.buffer.as_ref().map(|buffer| OpticalLutBinding {
            owner: device,
            buffer,
            revision: self.optical.revision,
            content_hash: self.optical.content_hash,
        })
    }

    pub(crate) fn optical_lut_snapshot(&self) -> Option<ActiveOpticalLut> {
        self.optical.buffer.as_ref().map(|buffer| ActiveOpticalLut {
            buffer: buffer.clone(),
            revision: self.optical.revision,
            content_hash: self.optical.content_hash,
        })
    }

    pub fn set_optical_lut(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        lut: Option<&OpticalCorrectionLut>,
    ) -> Result<u64> {
        let Some(lut) = lut else {
            self.clear_optical_lut(pool)?;
            return Ok(self.optical.revision);
        };
        ensure!(self.source.is_some(), "optical LUT requires a loaded source");
        lut.validate()
            .map_err(|msg| anyhow!("invalid optical LUT: {msg}"))?;
        let content_hash = lut.content_hash();
        if self.optical.host.as_deref() == Some(lut) {
            if self.optical.buffer.is_none() {
                let bytes = lut.to_le_bytes();
                let buffer = buffers::upload(
                    ctx,
                    pool,
                    self.gpu_bytes(),
                    &bytes,
                    "S1 optical correction LUT",
                )?;
                self.optical.buffer = Some(buffer);
                pool.reserve_sidecars(self.gpu_bytes())?;
            }
            return Ok(self.optical.revision);
        }
        let revision = self
            .optical
            .revision
            .checked_add(1)
            .ok_or_else(|| anyhow!("optical LUT revision exhausted"))?;
        let bytes = lut.to_le_bytes();
        let buffer = buffers::upload(
            ctx,
            pool,
            self.gpu_bytes(),
            &bytes,
            "S1 optical correction LUT",
        )?;
        self.optical.host = Some(Box::new(*lut));
        self.optical.buffer = Some(buffer);
        self.optical.revision = revision;
        self.optical.content_hash = content_hash;
        pool.reserve_sidecars(self.gpu_bytes())?;
        Ok(revision)
    }

    pub fn clear_optical_lut(&mut self, pool: &mut TexturePool) -> Result<()> {
        if self.optical.host.is_none() && self.optical.buffer.is_none() {
            return Ok(());
        }
        let revision = self
            .optical
            .revision
            .checked_add(1)
            .ok_or_else(|| anyhow!("optical LUT revision exhausted"))?;
        self.optical.host = None;
        self.optical.buffer = None;
        self.optical.revision = revision;
        self.optical.content_hash = 0;
        pool.reserve_sidecars(self.gpu_bytes())?;
        Ok(())
    }

    pub(crate) fn ensure_optical_lut(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
    ) -> Result<()> {
        if !self.optical.has_lut() {
            return Ok(());
        }
        ensure!(
            self.source == Some(source),
            "optical LUT belongs to another source revision"
        );
        if self.optical.buffer.is_none() {
            let bytes = self
                .optical
                .host
                .as_deref()
                .ok_or_else(|| anyhow!("missing optical LUT host state"))?
                .to_le_bytes();
            let buffer = buffers::upload(
                ctx,
                pool,
                self.gpu_bytes(),
                &bytes,
                "S1 optical correction LUT residency",
            )?;
            self.optical.buffer = Some(buffer);
            pool.reserve_sidecars(self.gpu_bytes())?;
        }
        Ok(())
    }

    pub(crate) fn validate_display_optical_lut(&self, source: (u64, u64)) -> Result<()> {
        if !self.optical.has_lut() {
            return Ok(());
        }
        ensure!(
            self.source == Some(source),
            "optical LUT belongs to another source revision"
        );
        ensure!(
            self.optical.buffer.is_some(),
            "display texture requires resident optical LUT"
        );
        Ok(())
    }
}
