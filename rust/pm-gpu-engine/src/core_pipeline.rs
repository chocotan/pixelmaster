use crate::{
    core_nodes::{node_key, ToneNode},
    core_resources::{Batch, CoreResources},
    graph::{
        node::{fingerprint, NodeId, NodeKey, NodeRoi, RenderPassNode},
        GraphStats, RenderGraph,
    },
    passes::{
        s0_source_pyramid::SourcePyramid, s1_geometry::GeometryPass,
        s2_denoise_dehaze::DenoiseDehazePass, s5_tone_local::TonePass, s7_color_finish::ColorPass,
        tone_fields::ToneFieldsPass,
    },
    sidecars::SidecarStore,
    staging_ring::StagingRing,
    texture_pool::TexturePool,
    uniforms::{color::ColorSidecars, local::LocalControlRecord, RenderParams},
    GpuContext, GpuFrame, GpuFloatFrame,
};
use crate::{export::{ExportFormat, OutputContract}, passes::s5_tone_local::hdr::NativeHdrParams};
use anyhow::{ensure, Result};
#[path = "core/execute.rs"]
mod execute;
#[path = "core/geometry.rs"]
mod geometry;
#[path = "core/local.rs"]
mod local;
#[path = "core/portrait.rs"]
mod portrait;
#[path = "core/tone.rs"]
mod tone;
#[path = "core/output.rs"]
mod output;
pub(crate) use output::CoreOutput;

pub(crate) struct CorePipeline {
    geometry: GeometryPass,
    geometry_f32: Option<GeometryPass>,
    window_bounds: Option<crate::passes::s1_geometry::source_bounds_gpu::SourceBoundsPipeline>,
    repair: Option<crate::aux::repair::RepairCompositionPass>,
    pub(crate) denoise: DenoiseDehazePass,
    denoise_f32: Option<DenoiseDehazePass>,
    tone: TonePass,
    tone_f32: Option<TonePass>,
    tone_native: Option<TonePass>,
    color: ColorPass,
    color_native: Option<ColorPass>,
    pro_grading: Option<crate::passes::local_pro_grading::LocalProGradingPass>,
    pro_grading_f32: Option<crate::passes::local_pro_grading::LocalProGradingPass>,
    pub(crate) relight: Option<crate::passes::portrait_relight::PortraitRelightPass>,
    pub(crate) relight_f32: Option<crate::passes::portrait_relight::PortraitRelightPass>,
    tone_fields: ToneFieldsPass,
    resources: CoreResources,
    local: local::LocalStage,
    portrait: portrait::PortraitStage,
    retouch_composite: Option<crate::passes::retouch_composite::RetouchCompositePass>,
    retouch_composite_f32: Option<crate::passes::retouch_composite::RetouchCompositePass>,
    retouch_keep_texture: Option<crate::passes::retouch_composite::RetouchKeepTexturePass>,
    retouch_keep_texture_f32: Option<crate::passes::retouch_composite::RetouchKeepTexturePass>,
    transfer_l3: Option<crate::passes::retouch_composite::TransferL3Pass>,
    transfer_l3_f32: Option<crate::passes::retouch_composite::TransferL3Pass>,
    active_optical_lut: Option<crate::sidecars::optical_lut::ActiveOpticalLut>,
    pub(crate) active_relight: Option<crate::sidecars::relight::ActiveRelightSidecar>,
}
pub(crate) struct DerivedCoreResources {
    resources: CoreResources,
    local: Option<local::Cached>,
}
impl DerivedCoreResources {
    pub(crate) fn clear(&mut self, pool: &mut TexturePool) {
        self.resources.clear(pool);
        local::LocalStage::clear_cache(self.local.take(), pool);
    }
}
struct Pending {
    key: NodeKey,
    main: wgpu::Texture,
    auxiliary: Vec<wgpu::Texture>,
}
impl CorePipeline {
    // S1 fallback textures + identity optical LUT, S5 fallback textures (64B), ToneFields fallback (16B).
    pub const IMMUTABLE_ASSET_BYTES: u64 =
        TonePass::IMMUTABLE_ASSET_BYTES + GeometryPass::IMMUTABLE_ASSET_BYTES + 64 + 16;

    #[allow(dead_code)]
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::new_cached(device, None)
    }

    pub fn new_cached(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        Ok(Self {
            geometry: GeometryPass::new_for_format_cached(
                device,
                wgpu::TextureFormat::Rgba16Float,
                cache,
            ),
            geometry_f32: None,
            window_bounds: None,
            repair: None,
            denoise: DenoiseDehazePass::build(device, wgpu::TextureFormat::Rgba16Float, cache),
            denoise_f32: None,
            tone: TonePass::build_cached(device, wgpu::TextureFormat::Rgba16Float, false, cache),
            tone_f32: None,
            tone_native: None,
            color: ColorPass::new_cached(device, cache)?,
            color_native: None,
            pro_grading: None,
            pro_grading_f32: None,
            relight: None,
            relight_f32: None,
            tone_fields: ToneFieldsPass::new_cached(device, cache),
            resources: CoreResources::default(),
            local: local::LocalStage::new_cached(device, cache),
            portrait: portrait::PortraitStage::default(),
            retouch_composite: None,
            retouch_composite_f32: None,
            retouch_keep_texture: None,
            retouch_keep_texture_f32: None,
            transfer_l3: None,
            transfer_l3_f32: None,
            active_optical_lut: None,
            active_relight: None,
        })
    }

    pub fn prewarm_all(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        include_export: bool,
    ) -> Result<usize> {
        ctx.with_validation_scope("CorePipeline::prewarm_all", |device, _| {
            let mut warmed = 0usize;
            let cache = ctx.pipeline_cache();

            if self.geometry_f32.is_none() {
                pool.reserve_pipeline_asset_delta(GeometryPass::IMMUTABLE_ASSET_BYTES)?;
                self.geometry_f32 = Some(GeometryPass::new_for_format_cached(
                    device,
                    wgpu::TextureFormat::Rgba32Float,
                    cache,
                ));
                warmed += 1;
            }
            if self.window_bounds.is_none() {
                self.window_bounds = Some(
                    crate::passes::s1_geometry::source_bounds_gpu::SourceBoundsPipeline::new_cached(
                        device, cache,
                    )?,
                );
                warmed += 1;
            }
            if self.repair.is_none() {
                pool.reserve_pipeline_asset_delta(48)?;
                self.repair = Some(
                    crate::aux::repair::RepairCompositionPass::with_rgba_coverage_cached(
                        device, cache,
                    ),
                );
                warmed += 1;
            }
            if self.denoise_f32.is_none() {
                self.denoise_f32 = Some(DenoiseDehazePass::build(
                    device,
                    wgpu::TextureFormat::Rgba32Float,
                    cache,
                ));
                warmed += 1;
            }
            if self.tone_f32.is_none() {
                let delta = TonePass::IMMUTABLE_ASSET_BYTES + 64;
                pool.reserve_pipeline_asset_delta(delta)?;
                self.tone_f32 = Some(TonePass::new_for_format_cached(
                    device,
                    wgpu::TextureFormat::Rgba32Float,
                    cache,
                ));
                warmed += 1;
            }
            if self.tone_native.is_none() {
                let delta = TonePass::IMMUTABLE_ASSET_BYTES + 64;
                pool.reserve_pipeline_asset_delta(delta)?;
                self.tone_native = Some(TonePass::new_native_hdr_cached(device, cache));
                warmed += 1;
            }
            if self.color_native.is_none() {
                self.color_native = Some(ColorPass::new_native_hdr_cached(device, cache)?);
                warmed += 1;
            }
            if self.relight.is_none() {
                pool.reserve_pipeline_asset_delta(
                    crate::passes::portrait_relight::PortraitRelightPass::IMMUTABLE_ASSET_BYTES,
                )?;
                self.relight = Some(
                    crate::passes::portrait_relight::PortraitRelightPass::new_for_format_cached(
                        device,
                        &ctx.queue,
                        wgpu::TextureFormat::Rgba16Float,
                        cache,
                    ),
                );
                warmed += 1;
            }
            if self.relight_f32.is_none() {
                pool.reserve_pipeline_asset_delta(
                    crate::passes::portrait_relight::PortraitRelightPass::IMMUTABLE_ASSET_BYTES,
                )?;
                self.relight_f32 = Some(
                    crate::passes::portrait_relight::PortraitRelightPass::new_for_format_cached(
                        device,
                        &ctx.queue,
                        wgpu::TextureFormat::Rgba32Float,
                        cache,
                    ),
                );
                warmed += 1;
            }

            let _warp_build = crate::passes::warp_build::WarpBuild::new_cached(device, cache);
            warmed += 1;

            warmed += self.portrait.prewarm_all(ctx, pool)?;
            if self.retouch_composite.is_none() {
                pool.reserve_pipeline_asset_delta(
                    crate::passes::retouch_composite::RetouchCompositePass::IMMUTABLE_ASSET_BYTES,
                )?;
                self.retouch_composite = Some(
                    crate::passes::retouch_composite::RetouchCompositePass::with_format_cached(
                        device,
                        wgpu::TextureFormat::Rgba16Float,
                        cache,
                    )?,
                );
                warmed += 1;
            }
            if self.transfer_l3.is_none() {
                self.transfer_l3 = Some(
                    crate::passes::retouch_composite::TransferL3Pass::with_format_cached(
                        device,
                        wgpu::TextureFormat::Rgba16Float,
                        cache,
                    )?,
                );
                warmed += 1;
            }
            if self.retouch_keep_texture.is_none() {
                pool.reserve_pipeline_asset_delta(
                    crate::passes::retouch_composite::RetouchKeepTexturePass::IMMUTABLE_ASSET_BYTES,
                )?;
                self.retouch_keep_texture = Some(
                    crate::passes::retouch_composite::RetouchKeepTexturePass::with_format_cached(
                        device,
                        wgpu::TextureFormat::Rgba16Float,
                        cache,
                    )?,
                );
                warmed += 1;
            }

            if include_export {
                let _stream = crate::export::portrait_stream::gpu::WindowGpu::new(ctx, false)?;
                let _dom = crate::export::portrait_dominant::gpu::DominantGpu::with_arithmetic(
                    ctx,
                    crate::passes::portrait_beauty::NativeArithmetic::CanonicalSse41,
                )?;
                let _ckpt = crate::export::portrait_checkpoint::gpu::WindowGpu::new(ctx)?;
                let _m_pyr = crate::export::moisture_pyramid::gpu::PyramidGpu::new(ctx)?;
                let _m_con = crate::export::moisture_consumer::gpu::ConsumerGpu::new(ctx)?;
                let _mips = crate::export::product_renderer::SourceMipFactory::new(ctx)?;
                warmed += 6;
            }

            ctx.mark_pipeline_cache_dirty();
            Ok(warmed)
        })
    }
    pub(crate) fn take_derived_cache(&mut self) -> DerivedCoreResources {
        DerivedCoreResources {
            resources: std::mem::take(&mut self.resources),
            local: self.local.take_cache(),
        }
    }
    pub(crate) fn restore_derived_cache(&mut self, saved: DerivedCoreResources, pool: &mut TexturePool) {
        self.resources.clear(pool);
        self.local.restore_cache(saved.local, pool);
        self.resources = saved.resources;
    }
    pub(crate) fn export_registry(&mut self) -> (&mut crate::lut_registry::LutRegistry, Option<[wgpu::Texture; 2]>) {
        self.portrait.export_registry()
    }
    pub(crate) fn accept_source_resources(&mut self,resources:CoreResources,pool:&mut TexturePool) {
        self.clear(pool);
        self.resources=resources;
    }
    pub fn clear(&mut self, pool: &mut TexturePool) {
        self.resources.clear(pool);
        self.local.clear(pool);
        self.portrait.clear(pool);
        self.active_optical_lut = None;
        self.active_relight = None;
        if let Some(p) = &self.relight {
            p.clear_cache();
        }
        if let Some(p) = &self.relight_f32 {
            p.clear_cache();
        }
    }
    pub(crate) fn roi(params: &RenderParams) -> NodeRoi {
        let g = &params.geometry;
        NodeRoi {
            origin_x: g.tile_origin[0],
            origin_y: g.tile_origin[1],
            width: g.canvas_size[0].saturating_sub(g.tile_origin[0]),
            height: g.canvas_size[1].saturating_sub(g.tile_origin[1]),
            canvas_width: g.canvas_size[0],
            canvas_height: g.canvas_size[1],
            mip: 0,
        }
    }
    #[cfg(test)]
    pub fn render(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        staging: &mut StagingRing,
        source: &SourcePyramid,
        params: &RenderParams,
        curves: &ColorSidecars,
    ) -> Result<GpuFrame> {
        self.render_roi(
            ctx,
            pool,
            graph,
            staging,
            source,
            params,
            curves,
            Self::roi(params),
        )
    }
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn render_with_local_roi(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        staging: &mut StagingRing,
        source: &SourcePyramid,
        params: &RenderParams,
        curves: &ColorSidecars,
        store: &mut SidecarStore,
        records: &[LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        roi: NodeRoi,
        target: Option<&wgpu::Texture>,
    ) -> Result<CoreOutput> {
        self.render_with_local_roi_mode(
            ctx,
            pool,
            graph,
            staging,
            source,
            params,
            curves,
            store,
            records,
            local_color,
            portrait,
            roi,
            target.map(|t| (t, false)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_with_local_roi_mode(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        staging: &mut StagingRing,
        source: &SourcePyramid,
        params: &RenderParams,
        curves: &ColorSidecars,
        store: &mut SidecarStore,
        records: &[LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        roi: NodeRoi,
        target_mode: Option<(&wgpu::Texture, bool)>,
    ) -> Result<CoreOutput> {
        if target_mode.is_some() {
            store.validate_display_optical_lut(source.identity)?;
        } else {
            store.ensure_optical_lut(ctx, pool, source.identity)?;
            if params.relight.is_active() {
                store.ensure_relight_sidecar(ctx, pool, source.identity)?;
            }
        }
        self.active_optical_lut = store.optical_lut_snapshot();
        self.active_relight = store.relight_snapshot();
        let result = self.run_with_target_mode(
            ctx, pool, graph, staging, source, params, curves, Some(store), records,
            Some(local_color), portrait, roi, None, None, None, target_mode,
        );
        self.active_optical_lut = None;
        self.active_relight = None;
        result
    }
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_local_retouch_roi_and_keep_texture(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        staging: &mut StagingRing,
        source: &SourcePyramid,
        params: &RenderParams,
        curves: &ColorSidecars,
        store: &mut SidecarStore,
        records: &[LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        roi: NodeRoi,
        retouch: Option<&crate::passes::retouch_composite::RetouchPipelineStage<'_>>,
        keep_texture: Option<&crate::passes::retouch_composite::RetouchKeepTextureStage<'_>>,
    ) -> Result<GpuFrame> {
        store.ensure_optical_lut(ctx, pool, source.identity)?;
        if params.relight.is_active() {
            store.ensure_relight_sidecar(ctx, pool, source.identity)?;
        }
        self.active_optical_lut = store.optical_lut_snapshot();
        self.active_relight = store.relight_snapshot();
        let result = self.run_with_retouch_and_keep_texture(
            ctx,
            pool,
            graph,
            staging,
            source,
            params,
            curves,
            Some(store),
            records,
            Some(local_color),
            portrait,
            roi,
            None,
            retouch,
            keep_texture,
            None,
        );
        self.active_optical_lut = None;
        self.active_relight = None;
        result?.into_sdr()
    }
    pub fn render_hdr_with_local_roi(
        &mut self, ctx: &GpuContext, pool: &mut TexturePool, graph: &mut RenderGraph,
        staging: &mut StagingRing, source: &SourcePyramid, params: &RenderParams,
        curves: &ColorSidecars, store: &mut SidecarStore, records: &[LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams, roi: NodeRoi,
        output: OutputContract, hdr: &NativeHdrParams,
    ) -> Result<GpuFloatFrame> {
        output::validate_hdr(output, hdr)?;
        store.ensure_optical_lut(ctx, pool, source.identity)?;
        if params.relight.is_active() {
            store.ensure_relight_sidecar(ctx, pool, source.identity)?;
        }
        self.active_optical_lut = store.optical_lut_snapshot();
        self.active_relight = store.relight_snapshot();
        let result = self.run(ctx, pool, graph, staging, source, params, curves, Some(store), records,
            Some(local_color), portrait, roi, Some((output, hdr)));
        self.active_optical_lut = None;
        self.active_relight = None;
        result?.into_hdr(output)
    }
    #[cfg(test)]
    pub fn render_roi(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        graph: &mut RenderGraph,
        staging: &mut StagingRing,
        source: &SourcePyramid,
        params: &RenderParams,
        curves: &ColorSidecars,
        roi: NodeRoi,
    ) -> Result<GpuFrame> {
        self.run(
            ctx,
            pool,
            graph,
            staging,
            source,
            params,
            curves,
            None,
            &[],
            None,
            &Default::default(),
            roi,
            None,
        )?.into_sdr()
    }
}
#[cfg(test)]
#[path = "../tests/core/pipeline.rs"]
mod tests;
#[cfg(test)]
#[path = "../tests/core/hdr.rs"]
mod hdr_tests;
