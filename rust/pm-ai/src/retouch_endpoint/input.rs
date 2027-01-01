//! Validated source buffers. Keep interleaved storage intact through packing.
use anyhow::{ensure, Context, Result};

fn normalized(pixels: &[f32]) -> bool {
    pixels
        .iter()
        .all(|p| p.is_finite() && (0.0..=1.0).contains(p))
}

/// Owned, validated interleaved RGB. No image decoding or color conversion occurs here.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceRgb {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) pixels: Vec<f32>,
}

impl SourceRgb {
    pub fn new(width: usize, height: usize, pixels: Vec<f32>) -> Result<Self> {
        ensure!(width > 0 && height > 0, "empty retouch input");
        let len = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(3))
            .context("retouch image extent overflow")?;
        ensure!(
            pixels.len() == len,
            "retouch input RGB length does not match extent"
        );
        ensure!(
            normalized(&pixels),
            "retouch input must be finite RGB float32 in [0,1]"
        );
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn pixels(&self) -> &[f32] {
        &self.pixels
    }
}

/// Owned single-channel mask in the same coordinates as SourceRgb (row-major HW).
/// Nonzero soft values condition the network; they never scale its endpoint again.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceMask {
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) pixels: Vec<f32>,
}

impl SourceMask {
    pub fn new(width: usize, height: usize, pixels: Vec<f32>) -> Result<Self> {
        ensure!(width > 0 && height > 0, "empty retouch mask");
        let len = width
            .checked_mul(height)
            .context("retouch mask extent overflow")?;
        ensure!(
            pixels.len() == len,
            "retouch mask length does not match extent"
        );
        ensure!(
            normalized(&pixels),
            "retouch mask must be finite float32 in [0,1]"
        );
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn pixels(&self) -> &[f32] {
        &self.pixels
    }

    pub(super) fn validate_source(&self, source: &SourceRgb) -> Result<()> {
        ensure!(
            self.width == source.width && self.height == source.height,
            "retouch mask/source coordinates must match"
        );
        Ok(())
    }
}
