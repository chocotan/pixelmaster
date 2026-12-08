use crate::{
    graph::{
        node::{fingerprint, NodeId, NodeKey, NodeRoi},
        RenderGraph,
    },
    passes::{
        s0_source_pyramid::{write_f16, SourcePyramid},
        s2_denoise_dehaze::{guide_scratch_extents, DenoiseDehazePass, GuideScratch},
    },
    texture_pool::{PoolTexture, TextureKey, TexturePool},
    GpuContext,
};
use anyhow::Result;

/// Owns only source-dependent guide/statistics. Node outputs belong to RenderGraph.
#[derive(Default)]
pub(crate) struct CoreResources {
    identity: Option<(u64, u64, u64)>,
    statistics: [f32; 3],
    alpha_wide: bool,
    guide: Option<PoolTexture>,
    portrait_source: Option<(NodeKey, PoolTexture)>,
}

/// Every acquired texture remains tracked until committed, recycled or discarded.
#[derive(Default)]
pub(crate) struct Batch {
    owned: Vec<PoolTexture>,
    budget_buffers: bool,
    buffers: Vec<crate::texture_pool::ExternalReservation>,
}
impl Batch {
    pub fn with_buffer_budget(enabled: bool) -> Self {
        Self { budget_buffers: enabled, ..Default::default() }
    }
    pub fn reserve_buffers(&mut self, pool: &mut TexturePool, bytes: u64) -> Result<()> {
        if self.budget_buffers {
            self.buffers.push(pool.reserve_external(bytes)?);
        }
        Ok(())
    }
    pub fn acquire(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        size: [u32; 2],
        format: wgpu::TextureFormat,
        protected: &[NodeId],
    ) -> Result<wgpu::Texture> {
        self.acquire_array(ctx, pool, graph, size, format, 1, protected)
    }
    pub fn acquire_array(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        size: [u32; 2],
        format: wgpu::TextureFormat,
        layers: u32,
        protected: &[NodeId],
    ) -> Result<wgpu::Texture> {
        let key = TextureKey {
            width: size[0],
            height: size[1],
            format,
        };
        let texture = loop {
            match pool.acquire_array(&ctx.device, key, layers) {
                Ok(texture) => break texture,
                Err(error) => {
                    if !graph.cache.evict_oldest(protected, pool) {
                        return Err(error);
                    }
                }
            }
        };
        let result = texture.texture.clone();
        self.owned.push(texture);
        Ok(result)
    }
    pub fn take(&mut self, texture: &wgpu::Texture) -> PoolTexture {
        let index = self
            .owned
            .iter()
            .position(|entry| entry.texture == *texture)
            .expect("core transaction must own every published texture");
        self.owned.swap_remove(index)
    }
    pub fn finish(self, pool: &mut TexturePool, success: bool) {
        for texture in self.owned {
            if success {
                pool.recycle(texture)
            } else {
                pool.discard(texture)
            }
        }
    }
}

impl CoreResources {
    pub fn clear(&mut self, pool: &mut TexturePool) {
        if let Some(guide) = self.guide.take() {
            pool.recycle(guide);
        }
        if let Some((_, source)) = self.portrait_source.take() {
            pool.recycle(source);
        }
        self.identity = None;
    }
    pub fn alpha_wide(&self) -> bool { self.alpha_wide }
    pub fn statistics(
        &mut self,
        source: &SourcePyramid,
        pool: &mut TexturePool,
    ) -> Result<[f32; 3]> {
        if self.identity != Some(source.content_identity()) {
            let statistics = source.tone_statistics()?;
            self.clear(pool);
            self.statistics = statistics;
            self.alpha_wide=source.alpha_is_wide();
            self.identity = Some(source.content_identity());
        }
        Ok(self.statistics)
    }
    pub fn source_key(source: &SourcePyramid, roi: NodeRoi) -> NodeKey {
        let (width, height, mip) = source.preview_level(roi.canvas_width, roi.canvas_height);
        NodeKey {
            node: NodeId::SourcePyramid,
            upstream: fingerprint(&source.content_identity()),
            parameters: fingerprint(&(source.encoding, "linear-core-v1")),
            sidecars: 0,
            roi: NodeRoi {
                width,
                height,
                canvas_width: source.width,
                canvas_height: source.height,
                mip,
                ..Default::default()
            },
        }
    }
    pub fn source(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        source: &SourcePyramid,
        roi: NodeRoi,
        wide: bool,
    ) -> Result<(wgpu::Texture, NodeKey, bool)> {
        let wide = wide || source.is_f32();
        let mut key = Self::source_key(source, roi);
        if wide {
            key.parameters = fingerprint(&(key.parameters, "portrait-source-f32"));
            if let Some((cached_key, texture)) = &self.portrait_source {
                if *cached_key == key {
                    return Ok((texture.texture.clone(), key, true));
                }
            }
        }
        let (width, height) = (key.roi.width, key.roi.height);
        if let Some(texture) = graph.cache.get(key) {
            return Ok((texture, key, true));
        }
        // Proxies already contain scene-linear fp16 values; never reuse a bare gamma preview.
        if let Some(proxy) = source.mips.iter().find(|t| {
            t.key.width == width && t.key.height == height
                && t.key.format == if wide {wgpu::TextureFormat::Rgba32Float} else {wgpu::TextureFormat::Rgba16Float}
        }) {
            return Ok((proxy.texture.clone(), key, true));
        }
        let format=if wide {wgpu::TextureFormat::Rgba32Float} else {wgpu::TextureFormat::Rgba16Float};
        let mut batch = Batch::default();
        let result = (|| {
            let input = batch.acquire(ctx, pool, graph, [width, height], format, &[])?;
            let upload=source.working_source(ctx, pool, roi.canvas_width, roi.canvas_height, wide)?;
            write_f16(
                &ctx.queue,
                &input,
                width,
                height,
                &upload.bytes,
                if wide { 16 } else { 8 },
            );
            ctx.queue.submit([]);
            ctx.check()?;
            Ok(input)
        })();
        match result {
            Ok(input) => {
                if wide {
                    if let Some((_, old)) = self.portrait_source.replace((key, batch.take(&input)))
                    {
                        pool.recycle(old);
                    }
                } else {
                    graph.cache.insert(key, batch.take(&input), pool);
                }
                batch.finish(pool, true);
                Ok((input, key, false))
            }
            Err(error) => {
                ctx.queue.submit([]);
                ctx.device.poll(wgpu::Maintain::Wait);
                batch.finish(pool, false);
                Err(error)
            }
        }
    }
    pub fn guide(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        source: &SourcePyramid,
        pass: &DenoiseDehazePass,
    ) -> Result<wgpu::Texture> {
        self.statistics(source, pool)?;
        if let Some(guide) = &self.guide {
            return Ok(guide.texture.clone());
        }
        let upload = source.guide_source()?;
        let size = [upload.width, upload.height];
        let _staging=pool.reserve_external(upload.bytes.len()as u64)?;
        let mut batch = Batch::default();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let result = (|| {
            let mut acquire = |size| {
                batch.acquire(
                    ctx,
                    pool,
                    graph,
                    size,
                    wgpu::TextureFormat::Rgba32Float,
                    &[NodeId::SourcePyramid],
                )
            };
            let input = acquire(size)?;
            let output = acquire(size)?;
            let extents = guide_scratch_extents(size[0], size[1])?;
            let a = acquire([extents[0].0, extents[0].1])?;
            let b = acquire([extents[1].0, extents[1].1])?;
            let c = acquire([extents[2].0, extents[2].1])?;
            write_f16(&ctx.queue, &input, size[0], size[1], &upload.bytes, 16);
            pass.encode_guide(
                &ctx.device,
                &mut encoder,
                &input,
                &output,
                &GuideScratch {
                    horizontal_stats: &a,
                    coefficients: &b,
                    horizontal_coefficients: &c,
                },
            )?;
            Ok(output)
        })();
        match result {
            Ok(output) => {
                ctx.queue.submit(Some(encoder.finish()));
                ctx.device.poll(wgpu::Maintain::Wait);
                if let Err(error) = ctx.check() {
                    batch.finish(pool, false);
                    return Err(error);
                }
                self.guide = Some(batch.take(&output));
                batch.finish(pool, true);
                Ok(output)
            }
            Err(error) => {
                drop(encoder);
                ctx.queue.submit([]);
                ctx.device.poll(wgpu::Maintain::Wait);
                batch.finish(pool, false);
                Err(error)
            }
        }
    }
}
