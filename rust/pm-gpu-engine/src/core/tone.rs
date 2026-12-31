use super::*;
use super::{geometry::GeometryFrame, local::LocalFrame};
use crate::uniforms::{denoise::DenoiseParams, tone::ToneParams};
impl CorePipeline {
    pub(super) fn denoise_frame(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        batch: &mut Batch,
        encoder: &mut wgpu::CommandEncoder,
        pending: &mut Vec<Pending>,
        stats: &mut GraphStats,
        frame: &GeometryFrame,
        guide: Option<&wgpu::Texture>,
        params: &DenoiseParams,
        source: &SourcePyramid,
        roi: NodeRoi,
        active: bool,
        wide: bool,
        local: Option<&LocalFrame>,
    ) -> Result<(wgpu::Texture, NodeKey)> {
        if !active {
            stats.bypasses += 1;
            return Ok((frame.core.clone(), frame.key));
        }
        let key = NodeKey {
            node: NodeId::DenoiseDehaze,
            upstream: frame.key.fingerprint(),
            parameters: fingerprint(&(bytemuck::bytes_of(params), wide)),
            sidecars: fingerprint(&(source.identity, local.map_or(0, |l| l.dehaze_version))),
            roi,
        };
        if let Some(cached) = graph.cache.get(key) {
            stats.hits += 1;
            return Ok((cached, key));
        }
        let format = if wide { wgpu::TextureFormat::Rgba32Float } else { wgpu::TextureFormat::Rgba16Float };
        let pass = if wide {
            if self.denoise_f32.is_none() {
                let pass = DenoiseDehazePass::build(
                    &ctx.device,
                    wgpu::TextureFormat::Rgba32Float,
                    ctx.pipeline_cache(),
                );
                ctx.check()?;
                ctx.mark_pipeline_cache_dirty();
                self.denoise_f32 = Some(pass);
            }
            self.denoise_f32.as_ref().unwrap()
        } else { &self.denoise };
        let output = batch.acquire(
            ctx,
            pool,
            graph,
            [roi.width, roi.height],
            format,
            &[NodeId::SourcePyramid, NodeId::GeomWarp],
        )?;
        batch.reserve_buffers(pool, std::mem::size_of::<DenoiseParams>() as u64)?;
        pass.encode_with_local(
            &ctx.device,
            encoder,
            &frame.sampled,
            guide.unwrap(),
            &frame.fields,
            &output,
            params,
            local.filter(|l| l.dehaze_version != 0).map(|l| &l.controls),
        )?;
        pending.push(Pending {
            key,
            main: output.clone(),
            auxiliary: vec![],
        });
        stats.dispatches += 1;
        stats.dirty.insert(key.node);
        Ok((output, key))
    }
    pub(super) fn tone_frame(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        batch: &mut Batch,
        encoder: &mut wgpu::CommandEncoder,
        pending: &mut Vec<Pending>,
        stats: &mut GraphStats,
        frame: &GeometryFrame,
        guide: Option<&wgpu::Texture>,
        params: &ToneParams,
        roi: NodeRoi,
        halo: u32,
        working: &wgpu::Texture,
        working_key: NodeKey,
        need_tone: bool,
        local: Option<&LocalFrame>,
        native: Option<&NativeHdrParams>,
    ) -> Result<(wgpu::Texture, NodeKey, Option<wgpu::Texture>)> {
        let format = working.format();
        let tone_pass = if native.is_some() {
            ensure!(format == wgpu::TextureFormat::Rgba32Float, "native S5 requires scene-linear F32");
            if self.tone_native.is_none() {
                let delta = TonePass::IMMUTABLE_ASSET_BYTES + 64;
                pool.reserve_pipeline_asset_delta(delta)?;
                let candidate = TonePass::new_native_hdr_cached(&ctx.device, ctx.pipeline_cache());
                if let Err(error) = ctx.check() {
                    drop(candidate);
                    pool.rollback_pipeline_asset_delta(delta);
                    return Err(error);
                }
                ctx.mark_pipeline_cache_dirty();
                self.tone_native = Some(candidate);
            }
            self.tone_native.as_ref().unwrap()
        } else if format == wgpu::TextureFormat::Rgba32Float {
            if self.tone_f32.is_none() {
                let delta = TonePass::IMMUTABLE_ASSET_BYTES + 64;
                pool.reserve_pipeline_asset_delta(delta)?;
                let candidate =
                    TonePass::new_for_format_cached(&ctx.device, format, ctx.pipeline_cache());
                if let Err(error) = ctx.check() {
                    drop(candidate);
                    pool.rollback_pipeline_asset_delta(delta);
                    return Err(error);
                }
                ctx.mark_pipeline_cache_dirty();
                self.tone_f32 = Some(candidate);
            }
            self.tone_f32.as_ref().unwrap()
        } else {
            &self.tone
        };
        let mut node = ToneNode {
            pass: tone_pass,
            params,
            detail: None,
            support: None,
            fields_version: if need_tone {
                frame.key.fingerprint()
            } else {
                0
            },
            local_controls: local.map(|l| &l.controls),
            local_coordinates: local.map(|_| &frame.fields),
            local_version: local.map_or(0, |l| l.version),
            native,
            headroom: None,
        };
        let key = node_key(&node, working_key, roi);
        if let Some(cached) = graph.cache.get(key) {
            let headroom = graph.cache.auxiliary(key, 0);
            if native.is_none() || headroom.is_some() {
                stats.hits += 1;
                return Ok((cached, key, headroom));
            }
        }
        let size = [roi.width, roi.height];
        let protected = [
            NodeId::SourcePyramid,
            NodeId::GeomWarp,
            NodeId::DenoiseDehaze,
            NodeId::PortraitBeauty,
            NodeId::PortraitReferences,
            NodeId::ToneFields,
            NodeId::SkinToneLut,
            NodeId::PortraitRelight,
            if native.is_some() { NodeId::ToneExposureLocal } else { NodeId::SourcePyramid },
        ];
        let fields_key = NodeKey {
            node: NodeId::ToneFields, upstream: frame.key.fingerprint(),
            parameters: fingerprint(&(halo, params.source[3] > 0.5, params.sharpen[2] > 0. && params.detail[2] > 1e-4)),
            sidecars: 0, roi,
        };
        let fields_hit = need_tone.then(|| graph.cache.get(fields_key)).flatten();
        let (detail, support) = if let Some(detail) = fields_hit {
            stats.hits += 1;
            (Some(detail), graph.cache.auxiliary(fields_key, 0))
        } else if need_tone {
            let detail = batch.acquire(
                ctx,
                pool,
                graph,
                size,
                wgpu::TextureFormat::Rgba32Float,
                &protected,
            )?;
            let need_support =
                (params.sharpen[2] > 0. && params.detail[2] > 1e-4) || params.source[3] > 0.5;
            let support = if need_support {
                Some(batch.acquire(
                    ctx,
                    pool,
                    graph,
                    size,
                    wgpu::TextureFormat::Rgba32Float,
                    &protected,
                )?)
            } else {
                None
            };
            batch.reserve_buffers(pool, 16)?;
            self.tone_fields.encode_with_optional_support(
                &ctx.device,
                encoder,
                &frame.sampled,
                &frame.fields,
                guide.unwrap(),
                &detail,
                support.as_ref(),
                [halo, halo],
                frame.coverage.as_ref(),
            )?;
            pending.push(Pending { key: fields_key, main: detail.clone(), auxiliary: support.iter().cloned().collect() });
            stats.dispatches += 1;
            stats.dirty.insert(NodeId::ToneFields);
            (Some(detail), support)
        } else {
            (None, None)
        };
        node.detail = detail.as_ref();
        node.support = support.as_ref();
        let output = batch.acquire(ctx, pool, graph, size, format, &protected)?;
        let headroom = native.map(|_| batch.acquire(ctx, pool, graph, size,
            wgpu::TextureFormat::R32Float, &protected)).transpose()?;
        node.headroom = headroom.as_ref();
        batch.reserve_buffers(pool, std::mem::size_of::<ToneParams>() as u64
            + if native.is_some() { std::mem::size_of::<NativeHdrParams>() as u64 } else { 0 })?;
        node.encode(&ctx.device, encoder, working, &output)?;
        pending.push(Pending {
            key,
            main: output.clone(),
            auxiliary: headroom.iter().cloned().collect(),
        });
        stats.dispatches += 1;
        stats.dirty.insert(key.node);
        Ok((output, key, headroom))
    }
}
