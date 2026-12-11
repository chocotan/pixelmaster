use super::*;
use crate::{
    aux::local_controls::{control_extent, LocalControlsPass},
    sidecars::SidecarStore,
};
use pm_render_contract::RenderPurpose;

pub(super) struct LocalFrame {
    pub controls: wgpu::Texture,
    pub version: u64,
    pub dehaze_version: u64,
    pub dehaze_active: bool,
}
pub(super) struct Cached {
    key: u64,
    controls: crate::texture_pool::PoolTexture,
    weight: crate::texture_pool::PoolTexture,
}
pub(super) struct LocalStage {
    pass: LocalControlsPass,
    cache: Option<Cached>,
}
impl LocalStage {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_cached(device, None)
    }
    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        Self {
            pass: LocalControlsPass::new_cached(device, cache),
            cache: None,
        }
    }
    pub(super) fn take_cache(&mut self) -> Option<Cached> { self.cache.take() }
    pub(super) fn restore_cache(&mut self, saved: Option<Cached>, pool: &mut TexturePool) {
        self.clear(pool);
        self.cache = saved;
    }
    pub(super) fn clear_cache(saved: Option<Cached>, pool: &mut TexturePool) {
        if let Some(cached) = saved {
            pool.recycle(cached.controls);
            pool.recycle(cached.weight);
        }
    }
    pub fn clear(&mut self, pool: &mut TexturePool) {
        Self::clear_cache(self.cache.take(), pool);
    }
    pub fn prepare(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        source: &SourcePyramid,
        store: &mut SidecarStore,
        records: &[LocalControlRecord],
        target: (u32, u32),
        budget_buffers: bool,
    ) -> Result<Option<LocalFrame>> {
        crate::uniforms::local::validate_records(records)?;
        if !records.iter().any(|record| record.values.iter().any(|v| *v != 0.0)) {
            self.clear(pool);
            return Ok(None);
        }
        store.ensure_resident(ctx, pool, source.identity)?;
        let (ai, custom) = store.masks();
        let extent = control_extent(target, ai.metadata, custom.map(|m| m.metadata), RenderPurpose::Preview)?;
        let version = fingerprint(&(
            source.content_identity(),
            store.revision(),
            target,
            extent,
            bytemuck::cast_slice::<_, u8>(records),
        ));
        let dehaze_active = records.iter().any(|r| r.values[9] != 0.0);
        let dehaze_version = if dehaze_active {
            let values: Vec<_> = records
                .iter()
                .map(|r| (r.mask, r.semantic, r.values[9].to_bits()))
                .collect();
            fingerprint(&(source.content_identity(), store.revision(), target, extent, values))
        } else {
            0
        };
        if let Some(cached) = &self.cache {
            if cached.key == version {
                return Ok(Some(LocalFrame {
                    controls: cached.controls.texture.clone(),
                    version,
                    dehaze_version,
                    dehaze_active,
                }));
            }
        }
        let mut batch = Batch::with_buffer_budget(budget_buffers);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let result = (|| {
            let controls = batch.acquire_array(
                ctx,
                pool,
                graph,
                [extent.0, extent.1],
                wgpu::TextureFormat::Rgba32Float,
                3,
                &[],
            )?;
            let weight = batch.acquire(
                ctx,
                pool,
                graph,
                [extent.0, extent.1],
                wgpu::TextureFormat::Rgba32Float,
                &[],
            )?;
            batch.reserve_buffers(pool,
                std::mem::size_of::<crate::uniforms::local::LocalControlParams>() as u64
                + records.len().max(1) as u64 * std::mem::size_of::<LocalControlRecord>() as u64)?;
            self.pass.encode(
                &ctx.device,
                &mut encoder,
                ai,
                custom,
                records,
                target,
                RenderPurpose::Preview,
                &controls,
                &weight,
            )?;
            Ok((controls, weight))
        })();
        let (controls, weight) = match result {
            Ok(textures) => {
                ctx.queue.submit([encoder.finish()]);
                ctx.device.poll(wgpu::Maintain::Wait);
                if let Err(error) = ctx.check() {
                    batch.finish(pool, false)?;
                    return Err(error);
                }
                textures
            }
            Err(error) => {
                drop(encoder);
                batch.finish(pool, false)?;
                return Err(error);
            }
        };
        let cached = Cached {
            key: version,
            controls: batch.take(&controls),
            weight: batch.take(&weight),
        };
        self.clear(pool);
        self.cache = Some(cached);
        batch.finish(pool, true)?;
        // Weight is retained alongside the source field; controls are already normalized.
        Ok(Some(LocalFrame {
            controls,
            version,
            dehaze_version,
            dehaze_active,
        }))
    }
}
