//! Source-domain skin mean; never sample the S1-warped or beautified image here.
use super::{ActiveFace, SkinToneStats};
use crate::SourceEncoding;
use anyhow::{ensure, Result};

pub enum SkinMeanPixels<'a> {
    /// Already prepared scene-linear source/denoise-blended mip; no extra f16 loss.
    LinearF32(&'a [[f32; 4]]),
    /// Encoded RGBA f16 mip in little-endian order. Gamma data is decoded BEFORE
    /// statistics; callers must not construct gamma-averaged substitute mips.
    EncodedF16 {
        rgba: &'a [u8],
        encoding: SourceEncoding,
    },
}
pub struct SkinMeanSource<'a> {
    /// The original source mip selected by native ensure_portrait_host_analysis:
    /// first mip with BOTH extents <=512, denoise-blended when denoise is active.
    pub extent: [u32; 2],
    pub pixels: SkinMeanPixels<'a>,
}
pub struct SkinMeanMask<'a> {
    pub extent: [u32; 2],
    /// Prepared source-space RGBA U8 [skin, protection, body, under-eye].
    pub rgba: &'a [u8],
    pub active_face: ActiveFace,
}
pub struct SkinMeanMeasurement {
    pub statistics: SkinToneStats,
    pub active_face: ActiveFace,
    pub eligible_samples: u32,
    /// Native producer explicitly uses 160 when fewer than 16 samples qualify.
    pub used_legacy_fallback: bool,
}

/// None means no prepared portrait mask: the caller retains the no-mask identity.
/// Statistics use nearest source-mask pixels, unlike S4's bilinear render coverage.
pub fn measure_skin_mean(
    source: SkinMeanSource<'_>,
    mask: Option<SkinMeanMask<'_>>,
) -> Result<Option<SkinMeanMeasurement>> {
    let [width, height] = source.extent;
    ensure!(
        width > 0 && height > 0 && width <= 512 && height <= 512,
        "skin statistics require the selected <=512 source mip"
    );
    let count = width as usize * height as usize;
    match &source.pixels {
        SkinMeanPixels::LinearF32(pixels) => {
            ensure!(pixels.len() == count, "skin source pixel count mismatch")
        }
        SkinMeanPixels::EncodedF16 { rgba, .. } => ensure!(
            rgba.len() == count * 8,
            "skin source f16 byte count mismatch"
        ),
    }
    let Some(mask) = mask else {
        return Ok(None);
    };
    let [mw, mh] = mask.extent;
    ensure!(
        mw > 0
            && mh > 0
            && mw <= 16384
            && mh <= 16384
            && mask.rgba.len() as u64 == u64::from(mw) * u64::from(mh) * 4,
        "invalid prepared source portrait mask"
    );
    let mut sum = 0.0f64;
    let mut samples = 0u32;
    if mw > 1 || mh > 1 {
        for y in 0..height {
            for x in 0..width {
                let mx = (((x as f32 + 0.5) / width as f32) * mw as f32) as usize;
                let my = (((y as f32 + 0.5) / height as f32) * mh as f32) as usize;
                let at = (my.min(mh as usize - 1) * mw as usize + mx.min(mw as usize - 1)) * 4;
                let face = mask.rgba[at] as f32 * (1.0 / 255.0);
                let protection = mask.rgba[at + 1] as f32 * (1.0 / 255.0);
                let body = mask.rgba[at + 2] as f32 * (1.0 / 255.0);
                if (face * (1.0 - protection)).max(body * (1.0 - protection)) <= 0.5 {
                    continue;
                }
                let index = (y * width + x) as usize;
                let rgb = match &source.pixels {
                    SkinMeanPixels::LinearF32(pixels) => {
                        [pixels[index][0], pixels[index][1], pixels[index][2]]
                    }
                    SkinMeanPixels::EncodedF16 { rgba, encoding } => std::array::from_fn(|c| {
                        let offset = index * 8 + c * 2;
                        let value = half::f16::from_bits(u16::from_le_bytes(
                            rgba[offset..offset + 2].try_into().unwrap(),
                        ))
                        .to_f32();
                        if *encoding == SourceEncoding::GammaSrgb {
                            decode(value)
                        } else {
                            value
                        }
                    }),
                };
                let srgb = rgb.map(|v| encode(v) * 255.0);
                sum += f64::from(0.299 * srgb[0] + 0.587 * srgb[1] + 0.114 * srgb[2]);
                samples += 1;
            }
        }
    }
    let fallback = samples < 16;
    let mean = if fallback {
        160.0
    } else {
        (sum / f64::from(samples)) as f32
    };
    Ok(Some(SkinMeanMeasurement {
        statistics: SkinToneStats::new(mean.clamp(0.0, 255.0))?,
        active_face: mask.active_face,
        eligible_samples: samples,
        used_legacy_fallback: fallback,
    }))
}
fn unit(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    }
}
fn encode(value: f32) -> f32 {
    let value = unit(value);
    if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}
fn decode(value: f32) -> f32 {
    let value = unit(value);
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}
