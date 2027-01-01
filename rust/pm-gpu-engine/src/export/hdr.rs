use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ExportFormat {
    SdrRgba8,
    HdrRgba32Float,
}

impl ExportFormat {
    pub const fn bytes_per_pixel(self) -> u64 {
        match self {
            Self::SdrRgba8 => 4,
            Self::HdrRgba32Float => 16,
        }
    }
}

pub use pm_render_contract::hdr::HdrColorMetadata;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputContract {
    format: ExportFormat,
    hdr: Option<HdrColorMetadata>,
    sdr_rendition: [f32; 6],
}

impl OutputContract {
    /// Bind SDR or HDR output to the same validated controls for every tile.
    pub fn from_controls(
        format: ExportFormat,
        hdr_enabled: bool,
        max_ev: f32,
        rendition: [f32; 6],
    ) -> Result<Self> {
        let hdr_export = format == ExportFormat::HdrRgba32Float;
        ensure!(!hdr_export || hdr_enabled, "HDR export requires HDR enabled");
        ensure!(
            (0.0..=5.0).contains(&max_ev)
                && rendition.iter().all(|v| (-100.0..=100.0).contains(v)),
            "invalid HDR rendition parameters"
        );
        Ok(Self {
            format,
            hdr: hdr_export.then(|| HdrColorMetadata::linear_srgb_d65(max_ev)),
            sdr_rendition: if hdr_enabled && !hdr_export { rendition } else { [0.0; 6] },
        })
    }

    pub const fn format(self) -> ExportFormat {
        self.format
    }
    pub const fn hdr(self) -> Option<HdrColorMetadata> {
        self.hdr
    }
    pub const fn sdr_rendition(self) -> [f32; 6] {
        self.sdr_rendition
    }

    /// Validation only: no tone mapping, clipping, alpha replacement, or fp16 round trip.
    pub fn validate_pixels(self, pixels: &TilePixels, pixel_count: u64) -> Result<()> {
        ensure!(
            pixels.format() == self.format,
            "renderer output format differs from export contract"
        );
        ensure!(
            pixels.len() as u64
                == pixel_count
                    .checked_mul(4)
                    .ok_or_else(|| anyhow::anyhow!("pixel count overflow"))?,
            "renderer output length mismatch"
        );
        if let TilePixels::Rgba32Float(values) = pixels {
            let peak = self.hdr.expect("float output has HDR metadata").peak_linear;
            for pixel in values.chunks_exact(4) {
                ensure!(
                    pixel[..3]
                        .iter()
                        .all(|v| v.is_finite() && (0.0..=peak).contains(v))
                        && pixel[3].is_finite()
                        && (0.0..=1.0).contains(&pixel[3]),
                    "invalid native Float HDR pixel"
                );
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum TilePixels {
    Rgba8(Vec<u8>),
    Rgba32Float(Vec<f32>),
}

impl TilePixels {
    pub const fn format(&self) -> ExportFormat {
        match self {
            Self::Rgba8(_) => ExportFormat::SdrRgba8,
            Self::Rgba32Float(_) => ExportFormat::HdrRgba32Float,
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Rgba8(v) => v.len(),
            Self::Rgba32Float(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
