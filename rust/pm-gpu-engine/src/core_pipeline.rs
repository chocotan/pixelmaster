use crate::{
    core_nodes::{node_key, ColorNode, ToneNode},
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
use std::time::Instant;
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
use output::CoreReadback;

pub(crate) struct CorePipeline {
    geometry: GeometryPass,
    geometry_f32: Option<GeometryPass>,
    repair: Option<crate::aux::repair::RepairCompositionPass>,
    denoise: DenoiseDehazePass,
    denoise_f32: Option<DenoiseDehazePass>,
    tone: TonePass,
    tone_f32: Option<TonePass>,
    tone_native: Option<TonePass>,
    color: ColorPass,
    color_native: Option<ColorPass>,
    tone_fields: ToneFieldsPass,
    resources: CoreResources,
    local: local::LocalStage,
    portrait: portrait::PortraitStage,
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
    // S1 fallback textures (28B), S5 fallback textures (64B), ToneFields fallback (16B).
    pub const IMMUTABLE_ASSET_BYTES: u64 = TonePass::IMMUTABLE_ASSET_BYTES + 28 + 64 + 16;

    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Ok(Self {
            geometry: GeometryPass::new(device),
            geometry_f32: None,
            repair: None,
            denoise: DenoiseDehazePass::new(device),
            denoise_f32: None,
            tone: TonePass::new(device),
            tone_f32: None,
            tone_native: None,
            color: ColorPass::new(device)?,
            color_native: None,
            tone_fields: ToneFieldsPass::new(device),
            resources: CoreResources::default(),
            local: local::LocalStage::new(device),
            portrait: portrait::PortraitStage::default(),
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
    }
    fn roi(params: &RenderParams) -> NodeRoi {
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
    pub fn render_with_local(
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
    ) -> Result<GpuFrame> {
        self.render_with_local_roi(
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
            Self::roi(params),
        )
    }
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
    ) -> Result<GpuFrame> {
        self.run(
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
        )?.into_sdr()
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
        self.run(ctx, pool, graph, staging, source, params, curves, Some(store), records,
            Some(local_color), portrait, roi, Some((output, hdr)))?.into_hdr(output)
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
