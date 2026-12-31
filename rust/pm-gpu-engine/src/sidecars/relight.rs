//! Source-owned 3D portrait relighting sidecar textures (`depth_r32f`, `lm194_normal`, `material_mask`).

use super::SidecarStore;
use crate::{
    passes::portrait_relight::RelightTextures, texture_pool::TexturePool, GpuContext,
};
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

struct RelightHostData {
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

#[derive(Default)]
pub(super) struct RelightSidecarSlot {
    host: Option<RelightHostData>,
    gpu: Option<ActiveRelightSidecar>,
    revision: u64,
    content_hash: u64,
}

impl RelightSidecarSlot {
    pub(super) fn bytes(&self) -> u64 {
        self.gpu.as_ref().map_or(0, |g| {
            let px = u64::from(g.depth_r32f.width()) * u64::from(g.depth_r32f.height());
            // R32Float (4B) + Rgba8 (4B) + Rgba8 (4B) = 12 B/px
            px * 12
        })
    }

    pub(super) fn revision(&self) -> u64 {
        self.revision
    }

    pub(super) fn trim(&mut self) {
        self.gpu = None;
    }

    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }
}

fn upload_relight_textures(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    old_bytes: u64,
    host: &RelightHostData,
    revision: u64,
) -> Result<ActiveRelightSidecar> {
    let px = u64::from(host.width) * u64::from(host.height);
    let add_bytes = px
        .checked_mul(12)
        .ok_or_else(|| anyhow!("RelightSidecar GPU byte overflow"))?;
    pool.reserve_sidecars(
        old_bytes
            .checked_add(add_bytes)
            .ok_or_else(|| anyhow!("RelightSidecar peak overflow"))?,
    )?;
    let size = wgpu::Extent3d {
        width: host.width,
        height: host.height,
        depth_or_array_layers: 1,
    };
    ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let depth_r32f = ctx.device.create_texture_with_data(
        &ctx.queue,
        &wgpu::TextureDescriptor {
            label: Some("S4.5 Relight depth_r32f"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        bytemuck::cast_slice(&host.depth_r32f),
    );
    let lm194_normal = ctx.device.create_texture_with_data(
        &ctx.queue,
        &wgpu::TextureDescriptor {
            label: Some("S4.5 Relight lm194_normal"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &host.lm194_normal,
    );
    let material_mask = ctx.device.create_texture_with_data(
        &ctx.queue,
        &wgpu::TextureDescriptor {
            label: Some("S4.5 Relight material_mask"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &host.material_mask,
    );
    ctx.queue.submit([]);
    ctx.device.poll(wgpu::Maintain::Wait);
    pool.confirm_allocations();
    let validation = pollster::block_on(ctx.device.pop_error_scope());
    let memory = pollster::block_on(ctx.device.pop_error_scope());
    if validation.is_some() || memory.is_some() {
        drop(depth_r32f);
        drop(lm194_normal);
        drop(material_mask);
        let _ = pool.reserve_sidecars(old_bytes);
        anyhow::bail!("relight sidecar upload failed: {validation:?} {memory:?}");
    }
    if let Err(err) = ctx.check() {
        let _ = pool.reserve_sidecars(old_bytes);
        return Err(err);
    }
    Ok(ActiveRelightSidecar {
        depth_r32f,
        lm194_normal,
        material_mask,
        revision,
        content_hash: host.content_hash,
    })
}

impl SidecarStore {
    pub fn relight_revision(&self) -> u64 {
        self.relight.revision()
    }

    pub(crate) fn relight_snapshot(&self) -> Option<ActiveRelightSidecar> {
        self.relight.gpu.clone()
    }

    pub(crate) fn validate_display_relight_sidecar(&self, source: (u64, u64)) -> Result<()> {
        ensure!(
            self.source == Some(source),
            "relight sidecar belongs to another source revision"
        );
        if self.relight.gpu.is_none() {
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
        if self.relight.gpu.is_none() {
            if let Some(host) = &self.relight.host {
                let old = self.gpu_bytes();
                let active = upload_relight_textures(ctx, pool, old, host, self.relight.revision)?;
                self.relight.gpu = Some(active);
                pool.reserve_sidecars(self.gpu_bytes())?;
            }
        }
        Ok(())
    }

    pub fn set_relight_sidecar(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        sidecar: Option<&RelightSidecarInput<'_>>,
    ) -> Result<u64> {
        let Some(sidecar) = sidecar else {
            self.clear_relight_sidecar(pool)?;
            return Ok(self.relight.revision);
        };
        ensure!(
            self.source.is_some(),
            "relight sidecar requires a loaded source"
        );
        sidecar.validate()?;
        if self
            .relight
            .host
            .as_ref()
            .is_some_and(|h| h.content_hash == sidecar.content_hash && h.width == sidecar.width && h.height == sidecar.height)
        {
            if self.relight.gpu.is_none() {
                let old = self.gpu_bytes();
                let host = self.relight.host.as_ref().unwrap();
                let active = upload_relight_textures(ctx, pool, old, host, self.relight.revision)?;
                self.relight.gpu = Some(active);
                pool.reserve_sidecars(self.gpu_bytes())?;
            }
            return Ok(self.relight.revision);
        }
        let revision = self
            .relight
            .revision
            .checked_add(1)
            .ok_or_else(|| anyhow!("relight sidecar revision exhausted"))?;
        let host = RelightHostData {
            width: sidecar.width,
            height: sidecar.height,
            depth_r32f: sidecar.depth_r32f.to_vec(),
            lm194_normal: sidecar.lm194_normal.to_vec(),
            material_mask: sidecar.material_mask.to_vec(),
            content_hash: sidecar.content_hash,
        };
        let old = self.gpu_bytes();
        let active = upload_relight_textures(ctx, pool, old, &host, revision)?;
        self.relight.host = Some(host);
        self.relight.gpu = Some(active);
        self.relight.revision = revision;
        self.relight.content_hash = sidecar.content_hash;
        pool.reserve_sidecars(self.gpu_bytes())?;
        Ok(revision)
    }

    pub fn clear_relight_sidecar(&mut self, pool: &mut TexturePool) -> Result<()> {
        if self.relight.host.is_none() && self.relight.gpu.is_none() {
            return Ok(());
        }
        let revision = self
            .relight
            .revision
            .checked_add(1)
            .ok_or_else(|| anyhow!("relight sidecar revision exhausted"))?;
        self.relight.host = None;
        self.relight.gpu = None;
        self.relight.revision = revision;
        self.relight.content_hash = 0;
        pool.reserve_sidecars(self.gpu_bytes())?;
        Ok(())
    }
}
