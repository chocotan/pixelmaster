//! CPU color arithmetic shared by the renderer, masks and editor.
//! Keep the transfer's input policy explicit: scene RGB may exceed display white.
use std::sync::LazyLock;

/// Calibration of the statistical Lab fallback and the shared skin guard.
/// The spatial model already predicts its lightness response.
pub mod matching {
    /// Extra weight on the soft-limited L* correction in the fallback only.
    pub const STATS_LIGHTNESS_GAIN: f32 = 0.55;
    pub const LIGHTNESS_LIMIT: f32 = 20.0;
    pub const CHROMA_LIMIT: f32 = 34.0;
    /// Standard-deviation ratios apply to a* and b* independently of L*.
    pub const SOURCE_STD_FLOOR: f32 = 2.0;
    pub const CHROMA_SCALE_MIN: f32 = 0.55;
    pub const CHROMA_SCALE_MAX: f32 = 1.65;
    pub const SKIN_LIGHTNESS_ATTENUATION: f32 = 0.30;
    pub const SKIN_CHROMA_ATTENUATION: f32 = 1.35;
    pub const SKIN_CHROMA_CAP: f32 = 0.96;
}

const SRGB_ENCODE_KNEE: f32 = 0.003_130_8;
const SRGB_DECODE_KNEE: f32 = 0.040_45;
const SRGB_SLOPE: f32 = 12.92;
const SRGB_GAMMA: f32 = 2.4;

/// Piecewise sRGB, extending the linear branch below zero. No gamut clipping.
#[inline]
pub fn linear_to_srgb_unbounded(value: f32) -> f32 {
    if value <= SRGB_ENCODE_KNEE {
        SRGB_SLOPE * value
    } else {
        1.055 * value.powf(1.0 / SRGB_GAMMA) - 0.055
    }
}

/// Decode signed intermediates without removing negative values or highlights.
#[inline]
pub fn srgb_to_linear_unbounded(value: f32) -> f32 {
    if value <= SRGB_DECODE_KNEE {
        value / SRGB_SLOPE
    } else {
        ((value + 0.055) / 1.055).powf(SRGB_GAMMA)
    }
}

/// Scene-light policy: reject negative light and preserve highlights above 1.
#[inline]
pub fn linear_to_srgb_nonnegative(value: f32) -> f32 {
    linear_to_srgb_unbounded(value.max(0.0))
}

#[inline]
pub fn srgb_to_linear_nonnegative(value: f32) -> f32 {
    srgb_to_linear_unbounded(value.max(0.0))
}

/// Clamp the input before the curve. Unlike max(0), clamp preserves NaN.
#[inline]
pub fn linear_to_srgb_clamped(value: f32) -> f32 {
    linear_to_srgb_unbounded(value.clamp(0.0, 1.0))
}

#[inline]
pub fn srgb_to_linear_clamped(value: f32) -> f32 {
    srgb_to_linear_unbounded(value.clamp(0.0, 1.0))
}

/// Power-law transfer for legacy analysis inputs. The byte rounding policy
/// remains with the producer of each model input.
#[inline]
pub fn linear_to_gamma22_clamped(value: f32) -> f32 {
    value.clamp(0.0, 1.0).powf(1.0 / 2.2)
}

/// Nearest display code. Keep quantization after the floating point curve.
#[inline]
pub fn linear_to_srgb_u8(value: f32) -> u8 {
    (linear_to_srgb_clamped(value) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8
}

/// One exact f32 decode per 8-bit sRGB code. Never round a continuous mask
/// or color sample to an index unless its caller explicitly works in bytes.
#[inline]
pub fn srgb8_to_linear_lut() -> &'static [f32; 256] {
    static LUT: LazyLock<[f32; 256]> =
        LazyLock::new(|| std::array::from_fn(|i| srgb_to_linear_unbounded(i as f32 / 255.0)));
    &LUT
}

#[inline]
pub fn srgb8_to_linear(value: u8) -> f32 {
    srgb8_to_linear_lut()[usize::from(value)]
}

/// XYZ relative to the D65 reference white, preserving the order of the
/// multiply-adds used for the face color masks and reference color statistics.
#[inline]
fn relative_xyz_d65([r, g, b]: [f32; 3]) -> [f32; 3] {
    [
        (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047,
        0.2126729 * r + 0.7151522 * g + 0.0721750 * b,
        (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883,
    ]
}

#[inline]
fn lab_from_relative_xyz(xyz: [f32; 3]) -> [f32; 3] {
    let [x, y, z] = xyz.map(|v| {
        if v > 0.008856452 {
            v.cbrt()
        } else {
            7.787037 * v + 16.0 / 116.0
        }
    });
    [116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)]
}

/// CIELAB for bounded, display-referred sRGB, without intermediate quantization.
#[inline]
pub fn srgb_to_lab_d65(rgb: [f32; 3]) -> [f32; 3] {
    lab_from_relative_xyz(relative_xyz_d65(rgb.map(srgb_to_linear_clamped)))
}

/// CIELAB for a byte-domain color sample.
#[inline]
pub fn srgb8_to_lab_d65(rgb: [u8; 3]) -> [f32; 3] {
    lab_from_relative_xyz(relative_xyz_d65(rgb.map(srgb8_to_linear)))
}

/// Reference color matching clips negative XYZ after mixing the input RGB.
#[inline]
pub fn linear_srgb_to_lab_d65(lin: [f32; 3]) -> [f32; 3] {
    lab_from_relative_xyz(relative_xyz_d65(lin).map(|t| t.max(0.0)))
}

// EI and EK each have 256 intervals and one inclusive endpoint in little-endian f32.
const EI_INTERVALS: usize = 256;
pub const EI_EK_BYTES: usize = 2 * (EI_INTERVALS + 1) * std::mem::size_of::<f32>();

/// Project a scene-linear sRGB picker sample into the same space as the native
/// white-balance matrix in s5_tone_local.wgsl: ProPhoto, then hue-preserving EI.
#[inline]
pub fn white_balance_matrix_input(rgb: [f32; 3], ei_ek: &[u8; EI_EK_BYTES]) -> [f32; 3] {
    let [r, g, b] = rgb.map(|v| v.max(0.));
    let pp = [
        r * 0.52925831 + g * 0.33015621 + b * 0.14058548,
        r * 0.098386407 + g * 0.87345207 + b * 0.028161526,
        r * 0.016864598 + g * 0.11764175 + b * 0.86549366,
    ]
    .map(|v| v.clamp(0., 1.));
    let ei = |v: f32| {
        let pos = v * EI_INTERVALS as f32;
        let i = (pos as usize).min(EI_INTERVALS - 1);
        let f = pos - i as f32;
        let table = ei_ek.as_chunks::<4>().0;
        f32::from_le_bytes(table[i]) * (1. - f) + f32::from_le_bytes(table[i + 1]) * f
    };
    let lo = pp[0].min(pp[1]).min(pp[2]);
    let hi = pp[0].max(pp[1]).max(pp[2]);
    if hi - lo <= 1e-6 {
        return [ei(hi); 3];
    }
    let low = ei(lo);
    let slope = (ei(hi) - low) / (hi - lo);
    pp.map(|v| low + (v - lo) * slope)
}

// Composed matrices from LightCraft colorops.rs (MIT, b70ae174).
// Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
// See docs/technical/licenses/algorithm-MIT.txt.
#[inline]
fn composed_lms([r, g, b]: [f32; 3]) -> [f32; 3] {
    [
        0.41217646 * r + 0.53627396 * g + 0.051440373 * b,
        0.2119092 * r + 0.6807179 * g + 0.10739984 * b,
        0.08834481 * r + 0.28185397 * g + 0.6302809 * b,
    ]
}

#[inline]
fn oklab_from_lms_roots([l, m, s]: [f32; 3]) -> [f32; 3] {
    [
        0.21045426 * l + 0.7936178 * m - 0.004072047 * s,
        1.9779985 * l - 2.4285922 * m + 0.4505937 * s,
        0.025904037 * l + 0.78277177 * m - 0.80867577 * s,
    ]
}

/// Oklab for the point-color picker and grading wheels. Hair grading uses
/// a different conversion matrix.
#[inline]
pub fn linear_to_oklab(rgb: [f32; 3]) -> [f32; 3] {
    oklab_from_lms_roots(composed_lms(rgb).map(f32::cbrt))
}

/// The gamut mapper mirrors the shader's explicit sign extraction for wide RGB.
#[inline]
pub fn linear_to_oklab_gamut(rgb: [f32; 3]) -> [f32; 3] {
    oklab_from_lms_roots(composed_lms(rgb).map(|v| v.signum() * v.abs().cbrt()))
}
