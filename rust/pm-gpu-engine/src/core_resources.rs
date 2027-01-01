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

pub(crate) fn exceeds_direct_source_limit(
    width: u32,
    height: u32,
    max_texture_dimension_2d: u32,
) -> bool {
    u64::from(width) * u64::from(height) > pm_render_contract::MAX_PREVIEW_PIXELS
        || width.max(height) > max_texture_dimension_2d
}

/// Owns only source-dependent guide/statistics. Node outputs belong to RenderGraph.
#[derive(Default)]
pub(crate) struct CoreResources {
    identity: Option<(u64, u64, u64)>,
    statistics: [f32; 3],
    alpha_wide: bool,
    guide: Option<PoolTexture>,
    portrait_sources: Vec<(NodeKey, PoolTexture)>,
    window_sources: Vec<PoolTexture>,
}

/// Every acquired texture remains tracked until committed, recycled or discarded.
#[derive(Default)]
pub(crate) struct Batch {
    owned: Vec<PoolTexture>,
    budget_buffers: bool,
    buffers: Vec<crate::texture_pool::ExternalReservation>,
    compositions: Vec<crate::passes::portrait_beauty::composition::CompositionAllocation>,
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
    pub fn retain_buffers(&mut self, queue: &wgpu::Queue) {
        if !self.buffers.is_empty() {
            let reservations = std::mem::take(&mut self.buffers);
            queue.on_submitted_work_done(move || drop(reservations));
        }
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
    pub fn retain_composition(&mut self, allocation: crate::passes::portrait_beauty::composition::CompositionAllocation) {
        self.compositions.push(allocation);
    }
    pub fn finish(self, pool: &mut TexturePool, success: bool) -> Result<()> {
        for allocation in self.compositions { allocation.release(pool)?; }
        for texture in self.owned {
            if success {
                pool.recycle(texture)
            } else {
                pool.discard(texture)
            }
        }
        Ok(())
    }
}

impl CoreResources {
    pub fn clear(&mut self, pool: &mut TexturePool) {
        if let Some(guide) = self.guide.take() {
            pool.recycle(guide);
        }
        for (_, source) in self.portrait_sources.drain(..) {
            pool.recycle(source);
        }
        for source in self.window_sources.drain(..) {pool.recycle(source);}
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
        &mut self, ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph,
        source: &SourcePyramid, roi: NodeRoi, wide: bool,
    ) -> Result<(wgpu::Texture, NodeKey, bool)> {
        self.source_for_output(ctx, pool, graph, source, roi, wide, false)
    }
    pub fn source_for_output(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        source: &SourcePyramid,
        roi: NodeRoi,
        wide: bool,
        direct: bool,
    ) -> Result<(wgpu::Texture, NodeKey, bool)> {
        let wide = wide || source.is_f32();
        let mut key = Self::source_key(source, roi);
        if wide {key.parameters = fingerprint(&(key.parameters, "portrait-source-f32"));}
        if wide {
            if let Some(pos) = self
                .portrait_sources
                .iter()
                .position(|(cached_key, _)| *cached_key == key)
            {
                let texture = self.portrait_sources[pos].1.texture.clone();
                if pos + 1 < self.portrait_sources.len() {
                    let entry = self.portrait_sources.remove(pos);
                    self.portrait_sources.push(entry);
                }
                return Ok((texture, key, true));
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
        let large = exceeds_direct_source_limit(
            width,
            height,
            ctx.device.limits().max_texture_dimension_2d,
        );
        // A native crop may cover an entire large preview. The S1 bounds pass
        // counts up to 256 taps per pixel including a four-pixel halo per side.
        let fits_window = u64::from(roi.width.saturating_add(8))
            * u64::from(roi.height.saturating_add(8)) <= u64::from(u32::MAX) / 256;
        if fits_window && (!direct || large) && key.roi.mip == 0
            && [roi.width,roi.height] != [roi.canvas_width,roi.canvas_height] {
            // No resident whole mip of the required precision. S1 will gather mapped taps.
            if let Some(placeholder)=source.mips.iter().chain(self.window_sources.iter()).find(|t|t.key.format==format) {
                return Ok((placeholder.texture.clone(),key,true));
            }
            if direct {
                return Err(crate::DisplayRoiNotResident("display ROI requires a prepared source window").into());
            }
            let placeholder=pool.acquire(&ctx.device,TextureKey {width:1,height:1,format})?;
            let texture=placeholder.texture.clone();self.window_sources.push(placeholder);
            return Ok((texture,key,true));
        }
        if direct {
            // A windowed S1 gather would read bounds back. Bind the exact whole mip instead.
            anyhow::ensure!(width.max(height) <= ctx.device.limits().max_texture_dimension_2d,
                "display ROI requires a whole source mip that exceeds device limits");
            anyhow::ensure!(source.is_f32() || !source.host.is_empty(),
                "display target cannot use GPU mip reduction with host readback");
        }
        let mut batch = Batch::default();
        let result = (|| {
            let input = loop {
                match batch.acquire(ctx, pool, graph, [width, height], format, &[]) {
                    Ok(tex) => break tex,
                    Err(err) => {
                        if !self.portrait_sources.is_empty() {
                            let (_, old) = self.portrait_sources.remove(0);
                            pool.discard(old);
                            continue;
                        }
                        return Err(err);
                    }
                }
            };
            let upload=source.working_source(ctx, pool, roi.canvas_width, roi.canvas_height, wide)?;
            let mut transfer = pool.reserve_transfer(upload.bytes.len() as u64)?;
            write_f16(
                &ctx.queue,
                &input,
                width,
                height,
                &upload.bytes,
                if wide { 16 } else { 8 },
            );
            let uploaded = ctx.queue.submit([]);
            pool.confirm_upload(&mut batch.owned, std::slice::from_mut(&mut transfer));
            if direct {
                ctx.queue.on_submitted_work_done(move || drop(transfer));
            } else {
                ctx.device.poll(wgpu::Maintain::WaitForSubmissionIndex(uploaded));
                drop(transfer);
            }
            ctx.check()?;
            Ok(input)
        })();
        match result {
            Ok(input) => {
                if wide {
                    while self.portrait_sources.len() >= 3 {
                        let (_, old) = self.portrait_sources.remove(0);
                        pool.recycle(old);
                    }
                    self.portrait_sources.push((key, batch.take(&input)));
                } else {
                    graph.cache.insert(key, batch.take(&input), pool);
                }
                batch.finish(pool, true)?;
                Ok((input, key, false))
            }
            Err(error) => {
                if !direct { ctx.device.poll(wgpu::Maintain::Wait); }
                batch.finish(pool, false)?;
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
        direct: bool,
    ) -> Result<wgpu::Texture> {
        self.statistics(source, pool)?;
        if let Some(guide) = &self.guide {
            return Ok(guide.texture.clone());
        }
        let upload = source.guide_source()?;
        let size = [upload.width, upload.height];
        let mut staging = pool.reserve_transfer(upload.bytes.len() as u64)?;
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
            // Queue writes precede the encoded pass, even when recorded after encoding.
            write_f16(&ctx.queue, &input, size[0], size[1], &upload.bytes, 16);
            Ok(output)
        })();
        match result {
            Ok(output) => {
                ctx.queue.submit(Some(encoder.finish()));
                pool.confirm_upload(&mut batch.owned, std::slice::from_mut(&mut staging));
                if direct {
                    ctx.queue.on_submitted_work_done(move || drop(staging));
                } else {
                    ctx.device.poll(wgpu::Maintain::Wait);
                }
                if let Err(error) = ctx.check() {
                    batch.finish(pool, false)?;
                    return Err(error);
                }
                self.guide = Some(batch.take(&output));
                batch.finish(pool, true)?;
                Ok(output)
            }
            Err(error) => {
                drop(encoder);
                batch.finish(pool, false)?;
                Err(error)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::exceeds_direct_source_limit;

    #[test]
    fn exceeds_direct_source_limit_checks_max_texture_dimension_2d() {
        // Wide panorama: 9000x1000 = 9M px (<= MAX_PREVIEW_PIXELS), yet > 8192 max_texture_dimension_2d.
        assert!(exceeds_direct_source_limit(9000, 1000, 8192));
        assert!(exceeds_direct_source_limit(1000, 9000, 8192));
        assert!(!exceeds_direct_source_limit(9000, 1000, 16384));

        // Within both pixel budget and 8192 dimension limit (e.g. DSC00173 3525x5287 = 18.6M px).
        assert!(!exceeds_direct_source_limit(3525, 5287, 8192));

        // Above MAX_PREVIEW_PIXELS (25,165,824) even when within 16384 max dimension.
        assert!(exceeds_direct_source_limit(6000, 5000, 16384));
    }
}
