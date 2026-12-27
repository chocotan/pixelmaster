//! Full-frame native Float adapter. Bounded 100MP streaming is a separate contract.
use super::*;
use pm_gpu_engine::{export::OutputContract, passes::s5_tone_local::hdr::NativeHdrParams};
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
        let parameters = crate::HalideParameterSnapshot::new(1, params, [])?
            .with_hdr_export()?.render_parameters();
        let output = OutputContract::from_parameters(&parameters)?;
        let hdr = NativeHdrParams::new(params.hdr_enabled, params.hdr_max_ev, true,
            [params.sdr_brightness, params.sdr_contrast, params.sdr_highlights,
                params.sdr_shadows, params.sdr_whites, params.sdr_clarity])?;
        let mut packed = wgpu_params::pack_with_geometry_for_output(&params, source, width, height,
            self.engine.has_geometry_sidecar()?, output.format())?;
        let (effective_sidecars, lut_size) = state.effective_color_sidecars(&params)?;
        BackendState::patch_color_params(&mut packed, &effective_sidecars, lut_size);
        let records: Vec<_> = wgpu_params::local_records(&params)?.into_iter().map(|record|
            pm_gpu_engine::uniforms::local::LocalControlRecord {
                mask: u32::from(record.mask), semantic: u32::from(record.semantic), values: record.values,
            }).collect();
        let local_color = wgpu_params::local_color_sidecars(&params)?;
        let portrait = wgpu_params::portrait::pack(&params)?;
        self.engine.set_repair_strength(wgpu_params::repair_strength(&params)?)?;
        let frame = self.engine.render_adjusted_roi_hdr_f32_with_portrait(&packed, &effective_sidecars,
            &records, &local_color, &portrait, None, output, &hdr)?;
        crate::hdr::HdrFrame::from_render_bytes(frame.width, frame.height, frame.as_render_bytes(), params.hdr_max_ev)
    }
}
