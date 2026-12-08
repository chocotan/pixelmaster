//! The byte transport is private; public SDR and native Float frames remain distinct.
use super::*;
use crate::export::TilePixels;
pub(super) struct CoreReadback {
    pub pixels: TilePixels,
    pub width: u32,
    pub height: u32,
    pub elapsed_ms: f64,
    pub mip: u32,
}
pub(super) fn validate_hdr(output: OutputContract, hdr: &NativeHdrParams) -> Result<()> {
    hdr.validate()?;
    ensure!(output.format() == ExportFormat::HdrRgba32Float && hdr.is_hdr(),
        "native Float rendering requires an explicit HDR output contract and companion");
    ensure!(output.hdr().is_some_and(|color| color.peak_linear.to_bits() == hdr.peak().to_bits()),
        "HDR output metadata differs from native companion EV");
    Ok(())
}
impl CoreReadback {
    pub fn into_sdr(self) -> Result<GpuFrame> {
        let TilePixels::Rgba8(rgba) = self.pixels else {
            anyhow::bail!("Float readback cannot become an SDR frame");
        };
        Ok(GpuFrame { rgba, width: self.width, height: self.height,
            elapsed_ms: self.elapsed_ms, mip: self.mip })
    }
    pub fn into_hdr(self, output: OutputContract) -> Result<GpuFloatFrame> {
        let TilePixels::Rgba32Float(rgba) = self.pixels else {
            anyhow::bail!("native Float readback format mismatch");
        };
        Ok(GpuFloatFrame { rgba, width: self.width, height: self.height,
            elapsed_ms: self.elapsed_ms, mip: self.mip, color: output.hdr().unwrap() })
    }
}
