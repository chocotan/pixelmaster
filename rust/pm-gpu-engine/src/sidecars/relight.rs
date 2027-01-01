//! Source-owned 3D portrait relighting sidecar textures (`depth_r32f`, `lm194_normal`, `material_mask`).

use super::{
    publisher::{SidecarMaterial, VersionedPublisher},
    SidecarStore,
};
use crate::{passes::portrait_relight::RelightTextures, texture_pool::TexturePool, GpuContext};
use anyhow::{anyhow, ensure, Result};
use wgpu::util::DeviceExt;

/// Borrowed host payload used to upload or clear `RelightSidecar`.
pub struct RelightSidecarInput<'a> {
    pub width: u32,
    pub height: u32,
    pub depth_r32f: &'a [f32],
    pub lm194_normal: &'a [u8],
    pub material_mask: &'a [u8],
    pub content_hash: u64,
}

impl RelightSidecarInput<'_> {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.width > 0 && self.height > 0,
            "RelightSidecar dimensions must be nonzero"
        );
        let px = usize::try_from(self.width)?
            .checked_mul(usize::try_from(self.height)?)
            .ok_or_else(|| anyhow!("RelightSidecar pixel count overflow"))?;
        ensure!(
            self.depth_r32f.len() == px,
            "RelightSidecar depth_r32f len mismatch"
        );
        ensure!(
            self.depth_r32f.iter().all(|v| v.is_finite()),
            "RelightSidecar depth_r32f contains non-finite values"
        );
        let rgba_len = px
            .checked_mul(4)
            .ok_or_else(|| anyhow!("RelightSidecar RGBA len overflow"))?;
        ensure!(
            self.lm194_normal.len() == rgba_len,
            "RelightSidecar lm194_normal len mismatch"
        );
        ensure!(
            self.material_mask.len() == rgba_len,
            "RelightSidecar material_mask len mismatch"
        );
        Ok(())
    }
}

pub(super) struct RelightHostData {
    width: u32,
    height: u32,
    depth_r32f: Vec<f32>,
    lm194_normal: Vec<u8>,
    material_mask: Vec<u8>,
    content_hash: u64,
}

#[derive(Clone)]
pub(crate) struct ActiveRelightSidecar {
    pub depth_r32f: wgpu::Texture,
    pub lm194_normal: wgpu::Texture,
    pub material_mask: wgpu::Texture,
    pub revision: u64,
    pub content_hash: u64,
}

impl ActiveRelightSidecar {
    pub(crate) fn textures(&self) -> RelightTextures<'_> {
        RelightTextures {
            depth_r32f: &self.depth_r32f,
            lm194_normal: &self.lm194_normal,
            material_mask: &self.material_mask,
        }
    }
}

pub(super) type RelightSidecarSlot = VersionedPublisher<RelightHostData>;

impl SidecarMaterial for RelightHostData {
    type Resident = ActiveRelightSidecar;
    const NAME: &'static str = "relight sidecar";

    fn bytes(&self) -> u64 {
        // One R32F and two RGBA8 textures. Validation checks each plane.
        std::mem::size_of_val(self.depth_r32f.as_slice()) as u64
            + self.lm194_normal.len() as u64
            + self.material_mask.len() as u64
    }

    fn upload(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        old_bytes: u64,
        revision: u64,
    ) -> Result<Self::Resident> {
        let texture = |label, format, bytes: &[u8]| {
            ctx.device.create_texture_with_data(
                &ctx.queue,
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: self.width,
                        height: self.height,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                bytes,
            )
        };
        super::buffers::stage_upload(ctx, pool, old_bytes, self.bytes(), Self::NAME, || {
            Ok(ActiveRelightSidecar {
                depth_r32f: texture(
                    "S4.5 Relight depth_r32f",
                    wgpu::TextureFormat::R32Float,
                    bytemuck::cast_slice(&self.depth_r32f),
                ),
                lm194_normal: texture(
                    "S4.5 Relight lm194_normal",
                    wgpu::TextureFormat::Rgba8Unorm,
                    &self.lm194_normal,
                ),
                material_mask: texture(
                    "S4.5 Relight material_mask",
                    wgpu::TextureFormat::Rgba8Unorm,
                    &self.material_mask,
                ),
                revision,
                content_hash: self.content_hash,
            })
        })
    }
}

impl SidecarStore {
    pub fn relight_revision(&self) -> u64 {
        self.relight.revision()
    }

    pub(crate) fn relight_snapshot(&self) -> Option<ActiveRelightSidecar> {
        self.relight.resident().cloned()
    }

    pub(crate) fn validate_display_relight_sidecar(&self, source: (u64, u64)) -> Result<()> {
        ensure!(
            self.source == Some(source),
            "relight sidecar belongs to another source revision"
        );
        if self.relight.resident().is_none() {
            return Err(crate::DisplayRoiNotResident(
                "display texture requires resident relight sidecar",
            )
            .into());
        }
        Ok(())
    }

    pub(crate) fn ensure_relight_sidecar(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
    ) -> Result<()> {
        ensure!(
            self.source == Some(source),
            "relight sidecar belongs to another source revision"
        );
        self.relight.ensure_resident(ctx, pool, self.gpu_bytes())
    }

    pub fn set_relight_sidecar(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        sidecar: Option<&RelightSidecarInput<'_>>,
    ) -> Result<u64> {
        let Some(sidecar) = sidecar else {
            ctx.check_cancellation()?;
            self.clear_relight_sidecar(pool)?;
            return Ok(self.relight.revision());
        };
        ensure!(
            self.source.is_some(),
            "relight sidecar requires a loaded source"
        );
        sidecar.validate()?;
        self.relight.publish(
            ctx,
            pool,
            self.gpu_bytes(),
            |h| {
                h.content_hash == sidecar.content_hash
                    && h.width == sidecar.width
                    && h.height == sidecar.height
            },
            || RelightHostData {
                width: sidecar.width,
                height: sidecar.height,
                depth_r32f: sidecar.depth_r32f.to_vec(),
                lm194_normal: sidecar.lm194_normal.to_vec(),
                material_mask: sidecar.material_mask.to_vec(),
                content_hash: sidecar.content_hash,
            },
        )
    }

    pub fn clear_relight_sidecar(&mut self, pool: &mut TexturePool) -> Result<()> {
        self.relight.clear(pool, self.gpu_bytes())
    }
}
