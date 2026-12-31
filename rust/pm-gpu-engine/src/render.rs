use super::*;
use crate::graph::node::{NodeId, NodeRoi};
mod source;
pub(crate) mod hdr;
pub(crate) mod retouch;
use anyhow::ensure;

pub(crate) fn ensure_core_pipeline_initialized(
    core_slot: &mut Option<crate::core_pipeline::CorePipeline>,
    pool: &mut TexturePool,
    ctx: &GpuContext,
) -> Result<()> {
    if core_slot.is_none() {
        let delta = crate::core_pipeline::CorePipeline::IMMUTABLE_ASSET_BYTES;
        pool.reserve_pipeline_asset_delta(delta)?;
        let cache = ctx.pipeline_cache();
        let candidate = ctx.with_validation_scope("CorePipeline", |device, _| {
            crate::core_pipeline::CorePipeline::new_cached(device, cache)
        });
        match candidate {
            Ok(core) => {
                ctx.mark_pipeline_cache_dirty();
                *core_slot = Some(core);
            }
            Err(error) => {
                pool.rollback_pipeline_asset_delta(delta);
                return Err(error);
            }
        }
    }
    Ok(())
}

impl WgpuRenderEngine {
    pub fn render_adjusted_rgba(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
    ) -> Result<GpuFrame> {
        self.render_adjusted_rgba_with_local(params, curves, &[])
    }

    /// Records are immutable frame arguments, consumed under the same lock as source/sidecars.
    pub fn render_adjusted_rgba_with_local(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
    ) -> Result<GpuFrame> {
        self.render_adjusted_rgba_with_local_color(
            params,
            curves,
            records,
            &crate::uniforms::local_color::LocalColorSidecars::default(),
        )
    }
    pub fn render_adjusted_rgba_with_local_color(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
    ) -> Result<GpuFrame> {
        self.render_adjusted_roi_rgba_with_local_color(params, curves, records, local_color, None)
    }
    pub fn render_adjusted_roi_rgba_with_local_color(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        region: Option<[u32; 4]>,
    ) -> Result<GpuFrame> {
        self.render_adjusted_roi_rgba_with_portrait(
            params,
            curves,
            records,
            local_color,
            &Default::default(),
            region,
        )
    }
    pub fn render_adjusted_roi_rgba_with_portrait(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        region: Option<[u32; 4]>,
    ) -> Result<GpuFrame> {
        self.render_adjusted(params, curves, records, local_color, portrait, region, None)?
            .into_sdr()
    }

    /// Submit SDR grading directly into a caller-owned texture from this engine's device.
    /// Use a single-layer, single-sample, single-mip D2 Rgba8Unorm texture with
    /// STORAGE_BINDING | TEXTURE_BINDING, sized to the ROI (not the full canvas).
    /// Region is [x, y, width, height]; its origin must match geometry.tile_origin.
    /// None covers the remaining canvas from that origin. Portrait/tools and synchronous
    /// local mask or color-binding rebuilds are unsupported. Sample on the same queue
    /// after this call; success means submission, not GPU completion.
    #[allow(clippy::too_many_arguments)]
    pub fn render_adjusted_to_texture(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        region: Option<[u32; 4]>,
        target: &wgpu::Texture,
    ) -> anyhow::Result<()> {
        self.render_adjusted(params, curves, records, local_color, portrait, region, Some((target, false)))?
            .into_submitted()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_adjusted_to_portrait_target(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        region: Option<[u32; 4]>,
        target: &wgpu::Texture,
    ) -> anyhow::Result<()> {
        self.render_adjusted(params, curves, records, local_color, portrait, region, Some((target, true)))?
            .into_submitted()
    }

    #[allow(clippy::too_many_arguments)]
    fn render_adjusted(
        &self,
        params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        region: Option<[u32; 4]>,
        target: Option<(&wgpu::Texture, bool)>,
    ) -> Result<crate::core_pipeline::CoreOutput> {
        local_color.validate()?;
        portrait.validate()?;
        crate::uniforms::local::validate_records(records)?;
        self.context.check()?;
        let mut inner = pm_render_contract::span_timing::measure("wgpu.innerLock", "backend.wgpu", || {
            self.inner
                .lock()
                .map_err(|_| anyhow!("GPU renderer state poisoned"))
        })?;
        if inner.source.is_none() {
            anyhow::bail!("no source loaded");
        }
        let Inner {
            core,
            pool,
            graph,
            staging,
            source,
            sidecars,
            ..
        } = &mut *inner;
        ensure_core_pipeline_initialized(core, pool, &self.context)?;
        let roi = region.map(|[x, y, width, height]| NodeRoi {
            origin_x: x,
            origin_y: y,
            width,
            height,
            canvas_width: params.geometry.canvas_size[0],
            canvas_height: params.geometry.canvas_size[1],
            mip: 0,
        }).unwrap_or_else(|| crate::core_pipeline::CorePipeline::roi(params));
        let frame_res = core.as_mut().unwrap().render_with_local_roi_mode(
            &self.context, pool, graph, staging, source.as_ref().unwrap(), params, curves,
            sidecars, records, local_color, portrait, roi, target,
        );
        {
            let _post_span = pm_render_contract::span_timing::SpanTimer::start("wgpu.postRender", "backend.wgpu");
            graph.cache.submitted();
            drop(inner);
            self.sync_gpu_budget();
            self.context.maybe_save_pipeline_cache();
        }
        frame_res
    }

    pub fn render_preview_rgba(&self, width: u32, height: u32) -> Result<GpuFrame> {
        RenderExtent::preview(width, height)?;
        self.context.check()?;
        let started = std::time::Instant::now();
        let mut inner = pm_render_contract::span_timing::measure("wgpu.innerLock", "backend.wgpu", || {
            self.inner
                .lock()
                .map_err(|_| anyhow!("GPU renderer state poisoned"))
        })?;
        let (input, mip, encoding) = self.preview_texture(&mut inner, width, height)?;
        let output = inner.acquire(
            &self.context.device,
            TextureKey {
                width,
                height,
                format: wgpu::TextureFormat::Rgba8Unorm,
            },
            &[NodeId::SourcePyramid],
        )?;
        let result = (|| {
            let projected = inner.staging.projected_bytes(width, height)?;
            if inner.pool.reserve_staging(projected).is_err() {
                inner.staging.trim();
                inner.pool.reserve_staging(0)?;
                let projected = inner.staging.projected_bytes(width, height)?;
                inner.pool.reserve_staging(projected)?;
            }
            let encoder = self.sampler.encode(
                &self.context.device,
                &input,
                &output.texture,
                width,
                height,
                encoding,
            );
            inner.staging.read_rgba(
                &self.context.device,
                &self.context.queue,
                encoder,
                &output.texture,
                width,
                height,
            )
        })();
        inner.graph.cache.submitted();
        inner.pool.recycle(output);
        let staging_bytes = inner.staging.allocated_bytes();
        inner.pool.reserve_staging(staging_bytes)?;
        let rgba = result?;
        self.context.check()?;
        ensure!(
            rgba.len() == width as usize * height as usize * 4,
            "incomplete GPU readback"
        );
        Ok(GpuFrame {
            rgba,
            width,
            height,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            mip,
        })
    }
}
