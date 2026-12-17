//! Legacy atlas decoding. No color transfer or new byte quantization is introduced.
use super::{CurveId, LutId};
use anyhow::{bail, ensure, Result};

/// Validate against the embedded migration snapshot, not just the asset's length.
/// SHA-256 identities of these snapshots are independently checked by the migration script.
pub fn validate_source(expected: &[u8], bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes.len() == expected.len(),
        "invalid LUT asset byte length"
    );
    ensure!(
        bytes == expected,
        "LUT asset differs from pinned migration snapshot"
    );
    Ok(())
}

pub fn decode_lut(id: LutId, bytes: &[u8]) -> Result<Vec<u8>> {
    validate_source(id.source(), bytes)?;
    let edge = id.metadata().edge as usize;
    let mut rgba = Vec::with_capacity(edge * edge * edge * 4);
    for b in 0..edge {
        for g in 0..edge {
            for r in 0..edge {
                if edge == 64 {
                    let index = (((b / 8) * 64 + g) * 512 + (b % 8) * 64 + r) * 3;
                    rgba.extend_from_slice(&bytes[index..index + 3]);
                } else {
                    // Match load_packed_skin_tone_presets' F32 interpolation and lround.
                    let rgb = [r, g, b].map(|v| v as f32 * (63.0 / 32.0));
                    for c in 0..3 {
                        rgba.push(sample_atlas(bytes, rgb, c).round().clamp(0.0, 255.0) as u8);
                    }
                }
                rgba.push(255);
            }
        }
    }
    Ok(rgba)
}

fn sample_atlas(bytes: &[u8], rgb: [f32; 3], c: usize) -> f32 {
    let lo = rgb.map(|v| v.floor() as usize);
    let hi = lo.map(|v| (v + 1).min(63));
    let f = std::array::from_fn::<_, 3, _>(|i| rgb[i] - lo[i] as f32);
    let at = |r, g, b| {
        let x = (b % 8) * 64 + r;
        let y = (b / 8) * 64 + g;
        bytes[(y * 512 + x) * 3 + c] as f32
    };
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let c00 = mix(at(lo[0], lo[1], lo[2]), at(hi[0], lo[1], lo[2]), f[0]);
    let c10 = mix(at(lo[0], hi[1], lo[2]), at(hi[0], hi[1], lo[2]), f[0]);
    let c01 = mix(at(lo[0], lo[1], hi[2]), at(hi[0], lo[1], hi[2]), f[0]);
    let c11 = mix(at(lo[0], hi[1], hi[2]), at(hi[0], hi[1], hi[2]), f[0]);
    mix(mix(c00, c10, f[1]), mix(c01, c11, f[1]), f[2])
}

/// Original normalized GL curve coordinates use value*256-0.5, not value*255.
pub struct Curve256 {
    samples: [u8; 256],
}

impl Curve256 {
    pub fn load(id: CurveId) -> Result<Self> {
        Self::parse(id.source())
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let samples = bytes
            .try_into()
            .map_err(|_| anyhow::anyhow!("curve must contain exactly 256 bytes"))?;
        Ok(Self { samples })
    }

    pub fn samples(&self) -> &[u8; 256] {
        &self.samples
    }

    pub fn sample(&self, value: f32) -> Result<f32> {
        ensure!(value.is_finite(), "curve input must be finite");
        let p = (value * 256.0 - 0.5).clamp(0.0, 255.0);
        let i = p.floor() as usize;
        let a = self.samples[i] as f32 / 255.0;
        let b = self.samples[(i + 1).min(255)] as f32 / 255.0;
        Ok(a + (b - a) * (p - i as f32))
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(usize)]
pub enum ContourChannel {
    FaceHighlight = 0,
    FaceShadow = 1,
    LeftEyeMakeup = 2,
    RightEyeMakeup = 3,
    LeftEyeStereoLuma = 4,
    LeftEyeStereoAlpha = 5,
    RightEyeStereoLuma = 6,
    RightEyeStereoAlpha = 7,
}

pub const CONTOUR_SOURCE: &[u8] = include_bytes!("../../assets/luts/portrait-contour-maps.bin");

pub struct ContourAtlas {
    bytes: Vec<u8>,
}

impl ContourAtlas {
    pub fn load() -> Result<Self> {
        Self::parse(CONTOUR_SOURCE)
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        ensure!(
            bytes.len() == 128 * 128 * 8,
            "contour atlas must contain 128*128*8 bytes"
        );
        Ok(Self {
            bytes: bytes.to_vec(),
        })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub fn sample(&self, uv: [f32; 2], channel: ContourChannel, exterior: f32) -> Result<f32> {
        ensure!(
            uv.iter().all(|v| v.is_finite()) && exterior.is_finite(),
            "contour inputs must be finite"
        );
        if uv.iter().any(|v| !(0.0..=1.0).contains(v)) {
            return Ok(exterior);
        }
        let p = uv.map(|v| v * 127.0);
        let x = p[0].floor() as usize;
        let y = p[1].floor() as usize;
        let at = |xx, yy| self.bytes[(yy * 128 + xx) * 8 + channel as usize] as f32 / 255.0;
        let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
        Ok(mix(
            mix(at(x, y), at((x + 1).min(127), y), p[0] - x as f32),
            mix(
                at(x, (y + 1).min(127)),
                at((x + 1).min(127), (y + 1).min(127)),
                p[0] - x as f32,
            ),
            p[1] - y as f32,
        ))
    }
}

/// Checked host equivalent of the shader's half-texel coordinate mapping.
pub fn lut_coordinates(rgb: [f32; 3], edge: u32) -> Result<[f32; 3]> {
    if edge < 2
        || rgb
            .iter()
            .any(|v| !v.is_finite() || !(0.0..=1.0).contains(v))
    {
        bail!("LUT inputs must be normalized finite RGB and edge >= 2");
    }
    Ok(rgb.map(|v| (v * (edge - 1) as f32 + 0.5) / edge as f32))
}
