use anyhow::{ensure, Result};
use pm_render_contract::{render_parameter_index as index, RenderParameterBlock};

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

/// Matches engine::hdr::HdrColorMetadata; encoders remain in the product layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrColorMetadata {
    pub primaries: [[f32; 2]; 3],
    pub white_xy: [f32; 2],
    pub reference_white_nits: f32,
    pub peak_linear: f32,
    pub transfer: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutputContract {
    format: ExportFormat,
    hdr: Option<HdrColorMetadata>,
    sdr_rendition: [f32; 6],
}

impl OutputContract {
    /// Reads the existing native parameter schema, including EXPORT_HDR/HDR_ENABLED validation.
    pub fn from_parameters(parameters: &RenderParameterBlock) -> Result<Self> {
        parameters.validate()?;
        let hdr_export = parameters.get(index::EXPORT_HDR) == 1.0;
        let sdr_active = parameters.get(index::HDR_ENABLED) == 1.0 && !hdr_export;
        Ok(Self {
            format: if hdr_export {
                ExportFormat::HdrRgba32Float
            } else {
                ExportFormat::SdrRgba8
            },
            hdr: hdr_export.then(|| HdrColorMetadata {
                primaries: [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
                white_xy: [0.3127, 0.3290],
                reference_white_nits: 100.0,
                peak_linear: 2.0f32.powf(parameters.get(index::HDR_MAX_EV)),
                transfer: "linear",
            }),
            sdr_rendition: std::array::from_fn(|i| {
                if sdr_active {
                    parameters.get(index::SDR_RENDITION_BASE + i)
                } else {
                    0.0
                }
            }),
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
