//! Source-owned Warp residency and native-grid construction; no adjustment math here.
use super::SidecarStore;
use crate::{
    passes::{
        s1_geometry::GeometryTexture,
        warp_build::{GeometryAnchors, WarpBuild, WarpContent, WarpSlot},
    },
    texture_pool::{PoolTexture, TexturePool},
    uniforms::warp::WarpBuildParams,
    GpuContext,
};
use anyhow::{ensure, Result};

#[derive(Default)]
pub(super) struct WarpRuntime {
    pub slot: WarpSlot,
    builder: Option<WarpBuild>,
}
impl WarpRuntime {
    fn candidate(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        existing_buffers: u64,
        source_size: [u32; 2],
        anchors: &GeometryAnchors,
    ) -> Result<PoolTexture> {
        let params = WarpBuildParams::new(source_size, source_size.map(|n| n.div_ceil(4)));
        let plan = WarpBuild::resource_plan(&params, anchors.count())?;
        let total = existing_buffers
            .checked_add(plan.required_buffer_bytes)
            .ok_or_else(|| anyhow::anyhow!("warp buffer budget overflow"))?;
        // Reserve buffers before creating candidate; old warp remains charged by the texture pool.
        pool.reserve_sidecars(total)?;
        let result = (|| {
            let candidate = pool.acquire(&ctx.device, plan.output)?;
            ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
            if self.builder.is_none() {
                self.builder = Some(WarpBuild::new(&ctx.device));
            }
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            let encoded = self.builder.as_ref().unwrap().encode(
                &ctx.device,
                &mut encoder,
                &candidate.texture,
                &params,
                anchors,
            );
            if encoded.is_ok() {
                ctx.queue.submit(Some(encoder.finish()));
            } else {
                drop(encoder);
                ctx.queue.submit([]);
            }
            ctx.device.poll(wgpu::Maintain::Wait);
            let validation = pollster::block_on(ctx.device.pop_error_scope());
            let memory = pollster::block_on(ctx.device.pop_error_scope());
            let accepted = (|| {
                encoded?;
                ensure!(
                    validation.is_none() && memory.is_none(),
                    "warp GPU build failed: {validation:?} {memory:?}"
                );
                ctx.check()
            })();
            if let Err(error) = accepted {
                self.builder = None;
                pool.discard(candidate);
                return Err(error);
            }
            Ok(candidate)
        })();
        pool.reserve_sidecars(existing_buffers)?;
        result
    }
    fn replace_anchors(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        buffers: u64,
        source_id: u64,
        size: [u32; 2],
        anchors: GeometryAnchors,
    ) -> Result<()> {
        ensure!(
            self.slot.source_id() == Some(source_id),
            "warp source identity mismatch"
        );
        ensure!(self.slot.revision() < u64::MAX, "warp revision overflow");
        let candidate = self.candidate(ctx, pool, buffers, size, &anchors)?;
        // Host/meta change only after the complete candidate succeeds.
        if let Err(error) = self.slot.set_anchors(source_id, anchors, pool) {
            pool.discard(candidate);
            return Err(error);
        }
        let revision = self.slot.revision();
        ensure!(
            self.slot.accepts_build(source_id, revision),
            "stale warp candidate"
        );
        self.slot.commit_build(candidate, pool);
        Ok(())
    }
}
impl SidecarStore {
    pub fn warp_texture(&self) -> Option<GeometryTexture<'_>> {
        self.warp.slot.texture().map(|texture| GeometryTexture {
            texture,
            revision: self.warp.slot.revision(),
        })
    }
    pub fn has_warp(&self) -> bool {
        self.warp.slot.content().is_some()
    }
    pub fn replace_warp(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        width: u32,
        height: u32,
        xy: &[f32],
    ) -> Result<()> {
        let source = self
            .source
            .ok_or_else(|| anyhow::anyhow!("warp requires a loaded source"))?;
        self.warp
            .slot
            .set_dense(ctx, pool, source.0, width, height, xy)
    }
    pub fn replace_anchors(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        size: [u32; 2],
        faces: &[[[f32; 4]; 64]],
    ) -> Result<()> {
        let source = self
            .source
            .ok_or_else(|| anyhow::anyhow!("geometry requires a loaded source"))?;
        let anchors = if faces.is_empty() {
            GeometryAnchors::from_rows(&[[0.; 4]])?
        } else {
            GeometryAnchors::new(faces)
        };
        self.warp
            .replace_anchors(ctx, pool, self.gpu_bytes(), source.0, size, anchors)
    }
    pub fn ensure_warp(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
        size: [u32; 2],
    ) -> Result<()> {
        ensure!(
            self.source == Some(source),
            "warp belongs to another source revision"
        );
        self.warp.slot.ensure_dense(ctx, pool, source.0)?;
        if self.warp.slot.texture().is_none() {
            if let Some(WarpContent::Anchors(anchors)) = self.warp.slot.content() {
                let anchors = anchors.clone();
                let revision = self.warp.slot.revision();
                let candidate = self
                    .warp
                    .candidate(ctx, pool, self.gpu_bytes(), size, &anchors)?;
                if !self.warp.slot.accepts_build(source.0, revision) {
                    pool.discard(candidate);
                    anyhow::bail!("stale warp candidate");
                }
                self.warp.slot.commit_build(candidate, pool);
            }
        }
        Ok(())
    }
}
