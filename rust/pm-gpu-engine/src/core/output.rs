//! The byte transport is private; public SDR and native Float frames remain distinct.
use super::*;
use crate::export::TilePixels;
pub(crate) enum CoreOutput {
    Submitted,
    Readback {
        pixels: TilePixels,
        width: u32,
        height: u32,
        elapsed_ms: f64,
        mip: u32,
    },
}

pub(super) fn validate_target(target: &wgpu::Texture, roi: NodeRoi) -> Result<()> {
    ensure!(
        target.dimension() == wgpu::TextureDimension::D2
            && target.depth_or_array_layers() == 1
            && target.mip_level_count() == 1
            && target.sample_count() == 1,
        "display target must be a single-layer, single-mip, single-sample D2 texture"
    );
    ensure!(
        target.format() == wgpu::TextureFormat::Rgba8Unorm
            && target.usage().contains(wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING),
        "display target requires Rgba8Unorm with STORAGE_BINDING | TEXTURE_BINDING"
    );
    ensure!(
        [target.width(), target.height()] == [roi.width, roi.height],
        "display target must match the requested ROI ({}x{})", roi.width, roi.height
    );
    Ok(())
}
pub(super) fn validate_hdr(output: OutputContract, hdr: &NativeHdrParams) -> Result<()> {
    hdr.validate()?;
    ensure!(output.format() == ExportFormat::HdrRgba32Float && hdr.is_hdr(),
        "native Float rendering requires an explicit HDR output contract and companion");
    ensure!(output.hdr().is_some_and(|color| color.peak_linear.to_bits() == hdr.peak().to_bits()),
        "HDR output metadata differs from native companion EV");
    Ok(())
}
impl CoreOutput {
    pub fn into_submitted(self) -> Result<()> {
        ensure!(matches!(self, Self::Submitted), "expected a submitted display texture");
        Ok(())
    }
    pub fn into_sdr(self) -> Result<GpuFrame> {
        let Self::Readback { pixels: TilePixels::Rgba8(rgba), width, height, elapsed_ms, mip } = self else {
            anyhow::bail!("Float readback cannot become an SDR frame");
        };
        Ok(GpuFrame { rgba, width, height, elapsed_ms, mip })
    }
    pub fn into_hdr(self, output: OutputContract) -> Result<GpuFloatFrame> {
        let Self::Readback { pixels: TilePixels::Rgba32Float(rgba), width, height, elapsed_ms, mip } = self else {
            anyhow::bail!("native Float readback format mismatch");
        };
        Ok(GpuFloatFrame { rgba, width, height, elapsed_ms, mip, color: output.hdr().unwrap() })
    }
}
