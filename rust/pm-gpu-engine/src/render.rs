use super::*;
use crate::graph::node::{NodeId, NodeRoi};
mod source;
pub(crate) mod hdr;
use anyhow::ensure;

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
        local_color.validate()?;
        portrait.validate()?;
        crate::uniforms::local::validate_records(records)?;
        self.context.check()?;
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        if inner.source.is_none() {
            anyhow::bail!("no source loaded");
        }
        if inner.core.is_none() {
            let previous = inner.pool.pipeline_asset_bytes();
            let total = previous
                .checked_add(crate::core_pipeline::CorePipeline::IMMUTABLE_ASSET_BYTES)
                .ok_or_else(|| anyhow!("pipeline asset reservation overflow"))?;
            inner.pool.reserve_pipeline_assets(total)?;
            let candidate = crate::core_pipeline::CorePipeline::new(&self.context.device)
                .and_then(|core| { self.context.check()?; Ok(core) });
            match candidate {
                Ok(core) => inner.core = Some(core),
                Err(error) => {
                    inner.pool.reserve_pipeline_assets(previous)?;
                    return Err(error);
                }
            }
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
        let roi = region.map(|[x, y, width, height]| NodeRoi {
            origin_x: x,
            origin_y: y,
            width,
            height,
            canvas_width: params.geometry.canvas_size[0],
            canvas_height: params.geometry.canvas_size[1],
            mip: 0,
        });
        if let Some(roi) = roi {
            return core.as_mut().unwrap().render_with_local_roi(
                &self.context,
                pool,
                graph,
                staging,
                source.as_ref().unwrap(),
                params,
                curves,
                sidecars,
                records,
                local_color,
                portrait,
                roi,
            );
        }
        core.as_mut().unwrap().render_with_local(
            &self.context,
            pool,
            graph,
            staging,
            source.as_ref().unwrap(),
            params,
            curves,
            sidecars,
            records,
            local_color,
            portrait,
        )
    }

    pub fn render_preview_rgba(&self, width: u32, height: u32) -> Result<GpuFrame> {
        RenderExtent::preview(width, height)?;
        self.context.check()?;
        let started = std::time::Instant::now();
        let mut inner = self
            .inner
            .lock()
            .map_err(|_| anyhow!("GPU renderer state poisoned"))?;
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
