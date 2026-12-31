//! Explicit native HDR product entry points; no SDR bytes are promoted to Float.
use super::*;
use crate::{export::{HdrColorMetadata, OutputContract}, passes::s5_tone_local::hdr::NativeHdrParams};

/// Straight linear sRGB/Rec.709 RGBA32F, D65, 100 nit reference white.
/// This full-frame API uses host memory proportional to the supported preview extent.
pub struct GpuFloatFrame {
    pub rgba: Vec<f32>,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub mip: u32,
    pub color: HdrColorMetadata,
}
impl GpuFloatFrame {
    pub fn as_render_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.rgba)
    }
}
impl WgpuRenderEngine {
    pub fn render_adjusted_hdr_f32(
        &self, params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        output: OutputContract, hdr: &NativeHdrParams,
    ) -> Result<GpuFloatFrame> {
        self.render_adjusted_roi_hdr_f32_with_portrait(params, curves, &[], &Default::default(),
            &Default::default(), None, output, hdr)
    }

    /// Uses the same source/sidecar transaction, graph cache and pool as SDR rendering.
    pub fn render_adjusted_roi_hdr_f32_with_portrait(
        &self, params: &crate::uniforms::RenderParams,
        curves: &crate::uniforms::color::ColorSidecars,
        records: &[crate::uniforms::local::LocalControlRecord],
        local_color: &crate::uniforms::local_color::LocalColorSidecars,
        portrait: &crate::uniforms::portrait::PortraitParams,
        region: Option<[u32; 4]>, output: OutputContract, hdr: &NativeHdrParams,
    ) -> Result<GpuFloatFrame> {
        hdr.validate()?;
        ensure!(hdr.is_hdr() && output.format() == crate::export::ExportFormat::HdrRgba32Float
            && output.hdr().is_some_and(|color| color.peak_linear.to_bits() == hdr.peak().to_bits()),
            "native Float requires matching explicit HDR output contract and companion");
        local_color.validate()?;
        portrait.validate()?;
        crate::uniforms::local::validate_records(records)?;
        self.context.check()?;
        let mut inner = self.inner.lock().map_err(|_| anyhow!("GPU renderer state poisoned"))?;
        ensure!(inner.source.is_some(), "no source loaded");
        if inner.core.is_none() {
            let previous = inner.pool.pipeline_asset_bytes();
            let total = previous.checked_add(crate::core_pipeline::CorePipeline::IMMUTABLE_ASSET_BYTES)
                .ok_or_else(|| anyhow!("pipeline asset reservation overflow"))?;
            inner.pool.reserve_pipeline_assets(total)?;
            let candidate = crate::core_pipeline::CorePipeline::new_cached(&self.context.device, self.context.pipeline_cache())
                .and_then(|core| { self.context.check()?; Ok(core) });
            match candidate {
                Ok(core) => inner.core = Some(core),
                Err(error) => { inner.pool.reserve_pipeline_assets(previous)?; return Err(error); }
            }
        }
        let g = &params.geometry;
        let [x, y, width, height] = region.unwrap_or([
            g.tile_origin[0], g.tile_origin[1],
            g.canvas_size[0].saturating_sub(g.tile_origin[0]),
            g.canvas_size[1].saturating_sub(g.tile_origin[1]),
        ]);
        let roi = NodeRoi { origin_x: x, origin_y: y, width, height,
            canvas_width: g.canvas_size[0], canvas_height: g.canvas_size[1], mip: 0 };
        let Inner { core, pool, graph, staging, source, sidecars, .. } = &mut *inner;
        core.as_mut().unwrap().render_hdr_with_local_roi(&self.context, pool, graph, staging,
            source.as_ref().unwrap(), params, curves, sidecars, records, local_color, portrait,
            roi, output, hdr)
    }
}
