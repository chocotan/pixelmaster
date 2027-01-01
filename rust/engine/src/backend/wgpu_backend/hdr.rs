//! Full-frame native Float adapter. Bounded 100MP streaming is a separate contract.
use super::*;
use pm_gpu_engine::{export::ExportFormat, passes::s5_tone_local::hdr::NativeHdrParams};
#[cfg(test)]
#[path = "hdr_tests.rs"]
mod tests;

impl WgpuBackend {
    pub(super) fn export_native_hdr(&self, requested: &AdjustParams) -> Result<crate::hdr::HdrFrame> {
        ensure!(requested.hdr_enabled, "HDR export requires HDR enabled");
        let state = self.state()?;
        let source = state.source.context("no wgpu source loaded")?;
        let params = state.source_params(requested)?;
        let (width, height) = params.crop.frame(crate::crop::SourceSize {
            width: source.width, height: source.height,
        }).map_err(anyhow::Error::msg)?.native_size();
        ensure!(pm_render_contract::RenderExtent::preview(width, height).is_ok(),
            "native HDR full-frame export exceeds the supported product envelope; bounded 100MP HDR export is not supported");
        let (output, mut packed, portrait) = wgpu_params::pack_frame(
            &params, source, [width, height], self.engine.has_geometry_sidecar()?,
            1, ExportFormat::HdrRgba32Float,
        )?;
        let hdr = NativeHdrParams::new(
            params.hdr_enabled, params.hdr_max_ev, true, params.sdr_rendition(),
        )?;
        let (effective_sidecars, lut_size) = state.effective_color_sidecars(&params)?;
        BackendState::patch_color_params(&mut packed, &effective_sidecars, lut_size);
        let records = wgpu_params::gpu_local_records(&params)?;
        let local_color = wgpu_params::local_color_sidecars(&params)?;
        self.engine.set_repair_strength(wgpu_params::repair_strength(&params)?)?;
        let frame = self.engine.render_adjusted_roi_hdr_f32_with_portrait(&packed, &effective_sidecars,
            &records, &local_color, &portrait, None, output, &hdr)?;
        crate::hdr::HdrFrame::from_render_bytes(frame.width, frame.height, frame.as_render_bytes(), params.hdr_max_ev)
    }
}
