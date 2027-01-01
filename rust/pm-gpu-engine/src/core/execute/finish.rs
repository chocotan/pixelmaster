use crate::core_nodes::{node_key, ColorNode};
use crate::core_pipeline::geometry::GeometryFrame;
use crate::core_pipeline::local::LocalFrame;
use crate::core_pipeline::{CorePipeline, Pending};
use crate::core_resources::Batch;
use crate::export::{ExportFormat, OutputContract, TilePixels};
use crate::graph::node::{NodeId, NodeKey, NodeRoi, RenderPassNode};
use crate::graph::{GraphStats, RenderGraph};
use crate::passes::beauty_makeup::MakeupBoundary;
use crate::passes::s5_tone_local::hdr::NativeHdrParams;
use crate::passes::s7_color_finish::ColorPass;
use crate::sidecars::portrait::PortraitFrame;
use crate::staging_ring::StagingRing;
use crate::texture_pool::TexturePool;
use crate::uniforms::color::{ColorParams, ColorSidecars};
use crate::uniforms::local_color::LocalColorBindings;
use crate::uniforms::portrait::PortraitParams;
use crate::uniforms::relight::RelightParams;
use crate::uniforms::tone::ToneParams;
use crate::GpuContext;
use anyhow::{ensure, Result};

const PROTECTED_S7: &[NodeId] = &[
    NodeId::SourcePyramid, NodeId::GeomWarp, NodeId::DenoiseDehaze, NodeId::PortraitReferences,
    NodeId::ToneFields, NodeId::PortraitBeauty, NodeId::SkinToneLut, NodeId::PortraitRelight,
    NodeId::ToneExposureLocal, NodeId::BeautyMakeup,
];

const PROTECTED_CROP: &[NodeId] = &[
    NodeId::SourcePyramid, NodeId::GeomWarp, NodeId::DenoiseDehaze, NodeId::PortraitReferences,
    NodeId::ToneFields, NodeId::PortraitBeauty, NodeId::SkinToneLut, NodeId::PortraitRelight,
    NodeId::ToneExposureLocal, NodeId::BeautyMakeup, NodeId::ColorGradeFinish,
];

pub(super) struct PostS3StageInputs<'a> {
    pub frame: &'a GeometryFrame,
    pub guide: Option<&'a wgpu::Texture>,
    pub tone: &'a ToneParams,
    pub portrait_params: &'a PortraitParams,
    pub skin_input_format: Option<wgpu::TextureFormat>,
    pub portrait: Option<&'a PortraitFrame>,
    pub relight: &'a RelightParams,
    pub local: Option<&'a LocalFrame>,
    pub roi: NodeRoi,
    pub halo: u32,
    pub need_tone: bool,
    pub native: Option<&'a NativeHdrParams>,
}

pub(super) struct ColorFinishInputs<'a> {
    pub frame: &'a GeometryFrame,
    pub input: &'a wgpu::Texture,
    pub guide: Option<&'a wgpu::Texture>,
    pub toned: &'a wgpu::Texture,
    pub tone_key: NodeKey,
    pub headroom: Option<&'a wgpu::Texture>,
    pub headroom_key: NodeKey,
    pub color: &'a ColorParams,
    pub curves: &'a ColorSidecars,
    pub local_color: Option<&'a LocalColorBindings>,
    pub need_coordinates: bool,
    pub roi: NodeRoi,
    pub requested_roi: NodeRoi,
    pub size: [u32; 2],
    pub read_size: [u32; 2],
    pub output_format: ExportFormat,
    pub texture_format: wgpu::TextureFormat,
    pub native: Option<(OutputContract, &'a NativeHdrParams)>,
    pub target: Option<&'a wgpu::Texture>,
}

#[allow(clippy::too_many_arguments)]
fn encode_color_node(
    ctx: &GpuContext, pool: &mut TexturePool, batch: &mut Batch,
    encoder: &mut wgpu::CommandEncoder, stats: &mut GraphStats, color_node: &ColorNode<'_>,
    curves: &ColorSidecars, native_active: bool, toned: &wgpu::Texture, output: &wgpu::Texture,
) -> Result<()> {
    batch.reserve_buffers(
        pool,
        std::mem::size_of::<ColorParams>() as u64
            + curves.packed_byte_len() + 48
            + if native_active { std::mem::size_of::<NativeHdrParams>() as u64 } else { 0 },
    )?;
    pm_render_contract::span_timing::measure("wgpu.colorEncode", "backend.wgpu", || {
        color_node.encode(&ctx.device, encoder, toned, output)
    })?;
    stats.dispatches += 1;
    stats.dirty.insert(color_node.id());
    Ok(())
}

impl CorePipeline {
    #[allow(clippy::too_many_arguments)]
    fn portrait_relight_frame(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        batch: &mut Batch,
        encoder: &mut wgpu::CommandEncoder,
        pending: &mut Vec<Pending>,
        stats: &mut GraphStats,
        params: &RelightParams,
        s1_fields: &wgpu::Texture,
        geometry_key: NodeKey,
        working: &wgpu::Texture,
        working_key: NodeKey,
        roi: NodeRoi,
    ) -> Result<(wgpu::Texture, NodeKey)> {
        if !params.is_active() {
            stats.bypasses += 1;
            return Ok((working.clone(), working_key));
        }
        let format = working.format();
        let sidecar_tag = self
            .active_relight
            .as_ref()
            .map_or((0u64, 0u64), |s| (s.revision, s.content_hash));
        let key = NodeKey {
            node: NodeId::PortraitRelight,
            upstream: working_key.fingerprint(),
            parameters: crate::graph::node::fingerprint(&(bytemuck::bytes_of(params), format)),
            sidecars: crate::graph::node::fingerprint(&(geometry_key.fingerprint(), sidecar_tag)),
            roi,
        };
        if let Some(cached) = graph.cache.get(key) {
            stats.hits += 1;
            return Ok((cached, key));
        }
        let pass = if format == wgpu::TextureFormat::Rgba32Float {
            if self.relight_f32.is_none() {
                let delta = crate::passes::portrait_relight::PortraitRelightPass::IMMUTABLE_ASSET_BYTES;
                pool.reserve_pipeline_asset_delta(delta)?;
                let candidate =
                    crate::passes::portrait_relight::PortraitRelightPass::new_for_format_cached(
                        &ctx.device,
                        &ctx.queue,
                        wgpu::TextureFormat::Rgba32Float,
                        ctx.pipeline_cache(),
                    );
                if let Err(err) = ctx.check() {
                    pool.rollback_pipeline_asset_delta(delta);
                    return Err(err);
                }
                self.relight_f32 = Some(candidate);
                ctx.mark_pipeline_cache_dirty();
            }
            self.relight_f32.as_ref().unwrap()
        } else {
            if self.relight.is_none() {
                let delta = crate::passes::portrait_relight::PortraitRelightPass::IMMUTABLE_ASSET_BYTES;
                pool.reserve_pipeline_asset_delta(delta)?;
                let candidate =
                    crate::passes::portrait_relight::PortraitRelightPass::new_for_format_cached(
                        &ctx.device,
                        &ctx.queue,
                        wgpu::TextureFormat::Rgba16Float,
                        ctx.pipeline_cache(),
                    );
                if let Err(err) = ctx.check() {
                    pool.rollback_pipeline_asset_delta(delta);
                    return Err(err);
                }
                self.relight = Some(candidate);
                ctx.mark_pipeline_cache_dirty();
            }
            self.relight.as_ref().unwrap()
        };
        const PROTECTED_RELIGHT: &[NodeId] = &[
            NodeId::SourcePyramid,
            NodeId::GeomWarp,
            NodeId::DenoiseDehaze,
            NodeId::PortraitReferences,
            NodeId::ToneFields,
            NodeId::PortraitBeauty,
            NodeId::SkinToneLut,
        ];
        let output = batch.acquire(
            ctx,
            pool,
            graph,
            [roi.width, roi.height],
            format,
            PROTECTED_RELIGHT,
        )?;
        batch.reserve_buffers(pool, std::mem::size_of::<RelightParams>() as u64)?;
        let sidecar = self.active_relight.as_ref().map(|s| s.textures());
        pass.encode(&ctx.device, &ctx.queue, encoder, working, &output, s1_fields, sidecar, params)?;
        pending.push(Pending {
            key,
            main: output.clone(),
            auxiliary: vec![],
        });
        stats.dispatches += 1;
        stats.dirty.insert(NodeId::PortraitRelight);
        Ok((output, key))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_s4_to_s6_stages(
        &mut self, ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph,
        batch: &mut Batch, encoder: &mut Option<wgpu::CommandEncoder>, pending: &mut Vec<Pending>,
        stats: &mut GraphStats, working: &wgpu::Texture, working_key: NodeKey,
        inputs: PostS3StageInputs<'_>,
    ) -> Result<(wgpu::Texture, NodeKey, Option<wgpu::Texture>, NodeKey)> {
        let pre_skin_key = working_key;
        let (working, working_key) = pm_render_contract::span_timing::measure(
            "wgpu.skinFrame", "backend.wgpu", || self.portrait.skin_frame(
                ctx, pool, graph, batch, encoder, pending, stats, &inputs.portrait_params.skin,
                inputs.portrait, &inputs.frame.fields, inputs.frame.key, working, working_key,
                inputs.roi,
            ),
        )?;
        let tone_format = inputs.skin_input_format.filter(|_| working_key == pre_skin_key)
            .unwrap_or_else(|| working.format());
        let (working, working_key) = pm_render_contract::span_timing::measure(
            "wgpu.relightFrame", "backend.wgpu", || self.portrait_relight_frame(
                ctx, pool, graph, batch, encoder.as_mut().unwrap(), pending, stats,
                inputs.relight, &inputs.frame.fields, inputs.frame.key, &working, working_key,
                inputs.roi,
            ),
        )?;
        let (toned, tone_key, headroom) = pm_render_contract::span_timing::measure(
            "wgpu.toneFrame", "backend.wgpu", || self.tone_frame(
                ctx, pool, graph, batch, encoder.as_mut().unwrap(), pending, stats, inputs.frame,
                inputs.guide, inputs.tone, inputs.roi, inputs.halo, &working, working_key,
                inputs.need_tone, inputs.local, inputs.native, tone_format,
            ),
        )?;
        let headroom_key = tone_key;
        let boundary = if inputs.native.is_some() {
            MakeupBoundary::NativeDisplaySrgbF32
        } else {
            MakeupBoundary::LegacyLinearF16
        };
        let (toned, tone_key) = pm_render_contract::span_timing::measure(
            "wgpu.makeupFrame", "backend.wgpu", || self.portrait.makeup_frame(
                ctx, pool, graph, batch, encoder, pending, stats, &inputs.portrait_params.makeup,
                inputs.portrait, &inputs.frame.fields, inputs.frame.key, &toned, tone_key,
                inputs.roi, boundary,
            ),
        )?;
        Ok((toned, tone_key, headroom, headroom_key))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_color_and_readback(
        &mut self, ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph,
        staging: &mut StagingRing, batch: &mut Batch, encoder: &mut Option<wgpu::CommandEncoder>,
        pending: &mut Vec<Pending>, stats: &mut GraphStats, inputs: ColorFinishInputs<'_>,
    ) -> Result<Option<TilePixels>> {
        if inputs.native.is_some() && self.color_native.is_none() {
            self.color_native = Some(ctx.with_validation_scope("S7 native HDR", |device, _| {
                ColorPass::new_native_hdr_cached(device, ctx.pipeline_cache())
            })?);
            ctx.mark_pipeline_cache_dirty();
        }
        let color_node = ColorNode {
            pass: if inputs.native.is_some() { self.color_native.as_ref().unwrap() } else { &self.color },
            params: inputs.color,
            sidecars: inputs.curves,
            guide: inputs.guide.unwrap_or(inputs.input),
            coordinates: inputs.need_coordinates.then_some(&inputs.frame.fields),
            s1_alpha: (inputs.native.is_some() || self.resources.alpha_wide())
                .then_some((&inputs.frame.core, inputs.frame.key)),
            local: inputs.local_color,
            native: inputs.native.map(|(_, hdr)| (hdr, inputs.headroom.unwrap(), inputs.headroom_key)),
        };
        if let Some(target) = inputs.target {
            ensure!(
                inputs.read_size == inputs.size
                    && inputs.requested_roi.origin_x == inputs.roi.origin_x
                    && inputs.requested_roi.origin_y == inputs.roi.origin_y,
                "display target cannot crop an expanded ROI"
            );
            // The caller owns S7. Only the upstream nodes are eligible for publication.
            ctx.with_validation_scope("display texture", |_, _| {
                encode_color_node(
                    ctx, pool, batch, encoder.as_mut().unwrap(), stats, &color_node, inputs.curves,
                    inputs.native.is_some(), inputs.toned, target,
                )
            })?;
            ctx.check_cancellation()?;
            ctx.queue.submit([encoder.take().unwrap().finish()]);
            batch.retain_buffers(&ctx.queue);
            ctx.check()?;
            return Ok(None);
        }
        let color_key = node_key(&color_node, inputs.tone_key, inputs.roi);
        let output = if let Some(cached) = graph.cache.get(color_key) {
            stats.hits += 1;
            cached
        } else {
            let output = pm_render_contract::span_timing::measure(
                "wgpu.outputAcquire", "backend.wgpu",
                || batch.acquire(ctx, pool, graph, inputs.size, inputs.texture_format, PROTECTED_S7),
            )?;
            encode_color_node(
                ctx, pool, batch, encoder.as_mut().unwrap(), stats, &color_node, inputs.curves,
                inputs.native.is_some(), inputs.toned, &output,
            )?;
            pending.push(Pending { key: color_key, main: output.clone(), auxiliary: vec![] });
            output
        };
        let output = if inputs.read_size != inputs.size
            || inputs.requested_roi.origin_x != inputs.roi.origin_x
            || inputs.requested_roi.origin_y != inputs.roi.origin_y
        {
            let crop = batch.acquire(ctx, pool, graph, inputs.read_size, output.format(), PROTECTED_CROP)?;
            encoder.as_mut().unwrap().copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &output, mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: inputs.requested_roi.origin_x - inputs.roi.origin_x,
                        y: inputs.requested_roi.origin_y - inputs.roi.origin_y,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                crop.as_image_copy(),
                wgpu::Extent3d { width: inputs.read_size[0], height: inputs.read_size[1], depth_or_array_layers: 1 },
            );
            crop
        } else {
            output
        };
        ctx.check_cancellation()?;
        let rgba = pm_render_contract::span_timing::measure(
            "wgpu.readbackWait", "backend.readback", || staging.read_texture(
                &ctx.device, &ctx.queue, encoder.take().unwrap(), &output,
                inputs.read_size[0], inputs.read_size[1],
            ),
        )?;
        ctx.check()?;
        ensure!(
            rgba.len() as u64
                == u64::from(inputs.read_size[0])
                    * u64::from(inputs.read_size[1])
                    * inputs.output_format.bytes_per_pixel(),
            "incomplete core readback"
        );
        if let Some((output_contract, _)) = inputs.native {
            let pixels = TilePixels::Rgba32Float(
                rgba.chunks_exact(4).map(|v| f32::from_ne_bytes(v.try_into().unwrap())).collect(),
            );
            output_contract.validate_pixels(
                &pixels, u64::from(inputs.read_size[0]) * u64::from(inputs.read_size[1]),
            )?;
            Ok(Some(pixels))
        } else {
            Ok(Some(TilePixels::Rgba8(rgba)))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn commit_core_batch(
    ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph, staging: &mut StagingRing,
    mut batch: Batch, encoder: Option<wgpu::CommandEncoder>, pending: Vec<Pending>,
    stats: GraphStats, succeeded: bool, direct: bool,
) -> Result<()> {
    pm_render_contract::span_timing::measure("wgpu.cacheCommit", "backend.wgpu", || -> Result<()> {
        drop(encoder);
        let low_vram_export = !direct && pool.should_defer_preview_mips();
        if succeeded {
            if low_vram_export {
                // Under tight-VRAM export, intermediate per-tile/per-pass textures are never
                // reused by subsequent tiles; discard them immediately instead of caching
                // hundreds of MiB of dead textures in `NodeHashCache` and `TexturePool::idle`.
                graph.clear(pool);
            } else {
                for entry in pending {
                    let main = batch.take(&entry.main);
                    let auxiliary = entry.auxiliary.iter().map(|t| batch.take(t)).collect();
                    graph.cache.insert_bundle(entry.key, main, auxiliary, pool);
                }
            }
            graph.last_stats = stats;
        } else {
            if !direct {
                ctx.queue.submit([]);
                ctx.device.poll(wgpu::Maintain::Wait);
            }
            graph.last_stats = GraphStats::default();
        }
        batch.finish(pool, succeeded && !low_vram_export)?;
        if low_vram_export {
            pool.trim(true);
        }
        if !direct { pool.reserve_staging(staging.allocated_bytes())?; }
        Ok(())
    })
}
