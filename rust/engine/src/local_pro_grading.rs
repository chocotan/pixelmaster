//! Standalone Advanced Local Grading parameters:
//! - Local Point Color (`局部点颜色`, up to 4 targeted Oklab LCh / HSL range swatches per mask)
//! - Local 3D LUT (`局部 3D LUT`, `.cube` reference + strength)
//! - Local Detail (`局部锐化 / 局部降噪 / 局部去摩尔纹`)
//!
//! Designed as a zero-overhead sparse map keyed by canonical local mask record ID (`0..134`)
//! so photos without advanced local grading incur zero GPU dispatch cost and zero JSON bloat.

use std::collections::BTreeMap;

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

use crate::point_color::PointColor;

/// Maximum targeted Point Color swatches per local mask.
pub const MAX_LOCAL_POINT_COLORS: usize = 4;

fn default_fifty() -> f32 {
    50.0
}
fn default_sharpness_radius() -> f32 {
    1.0
}
fn default_sharpness_masking() -> f32 {
    25.0
}
fn default_lut_strength() -> f32 {
    1.0
}

/// One targeted color swatch inside a local mask (up to 4 per mask).
///
/// Shares identical Oklab LCh perceptual targeting semantics with global `PointColor`
/// (`rust/engine/src/point_color.rs` & `s7_color_finish.wgsl`), plus HSL convenience helpers.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LocalPointColor {
    /// Target Oklab lightness `L` in `[0, 1]`.
    pub lum: f32,
    /// Target Oklab chroma `C >= 0`.
    pub chroma: f32,
    /// Target Oklab hue angle in degrees `[0, 360)`.
    pub hue: f32,
    /// Hue shift in `[-100, 100]` (mapped to `±0.5 rad` in Oklab).
    pub hue_shift: f32,
    /// Saturation/chroma shift in `[-100, 100]`.
    pub sat_shift: f32,
    /// Lightness shift in `[-100, 100]`.
    pub lum_shift: f32,
    /// Color variance/contrast inside target range in `[-100, 100]`.
    pub variance: f32,
    /// Master range multiplier in `[0, 100]` (50 = 1.0x default).
    #[serde(default = "default_fifty")]
    pub range: f32,
    /// Hue selectivity range in `[0, 100]`.
    #[serde(default = "default_fifty")]
    pub hue_range: f32,
    /// Saturation/chroma selectivity range in `[0, 100]`.
    #[serde(default = "default_fifty")]
    pub sat_range: f32,
    /// Luminance selectivity range in `[0, 100]`.
    #[serde(default = "default_fifty")]
    pub lum_range: f32,
}

impl Default for LocalPointColor {
    fn default() -> Self {
        Self {
            lum: 0.0,
            chroma: 0.0,
            hue: 0.0,
            hue_shift: 0.0,
            sat_shift: 0.0,
            lum_shift: 0.0,
            variance: 0.0,
            range: 50.0,
            hue_range: 50.0,
            sat_range: 50.0,
            lum_range: 50.0,
        }
    }
}

impl LocalPointColor {
    /// Use the same user-facing direction as the global point color slider.
    pub fn uniformity(&self) -> f32 {
        self.as_point_color().uniformity()
    }

    pub fn set_uniformity(&mut self, value: f32) {
        let mut point = self.as_point_color();
        point.set_uniformity(value);
        self.variance = point.variance;
    }

    /// Sample a local Point Color swatch from display-encoded sRGB `[0, 1]^3`.
    pub fn from_srgb(rgb: [f32; 3]) -> Self {
        let p = PointColor::from_encoded(rgb);
        Self {
            lum: p.lum,
            chroma: p.chroma,
            hue: p.hue,
            ..Default::default()
        }
    }

    /// Sample a local Point Color swatch from standard display HSL (`h_deg ∈ [0,360)`, `s,l ∈ [0,1]`).
    pub fn from_hsl(h_deg: f32, s: f32, l: f32) -> Self {
        let s = s.clamp(0.0, 1.0);
        let l = l.clamp(0.0, 1.0);
        let h = h_deg.rem_euclid(360.0);
        let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
        let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
        let m = l - 0.5 * c;
        let (r1, g1, b1) = match h as u32 {
            0..=59 => (c, x, 0.0),
            60..=119 => (x, c, 0.0),
            120..=179 => (0.0, c, x),
            180..=239 => (0.0, x, c),
            240..=299 => (x, 0.0, c),
            _ => (c, 0.0, x),
        };
        Self::from_srgb([r1 + m, g1 + m, b1 + m])
    }

    #[inline]
    pub fn is_neutral(&self) -> bool {
        self.hue_shift.abs() <= f32::EPSILON
            && self.sat_shift.abs() <= f32::EPSILON
            && self.lum_shift.abs() <= f32::EPSILON
            && self.variance.abs() <= f32::EPSILON
    }

    pub fn validate(self) -> Result<()> {
        let vals = [
            self.lum,
            self.chroma,
            self.hue,
            self.hue_shift,
            self.sat_shift,
            self.lum_shift,
            self.variance,
            self.range,
            self.hue_range,
            self.sat_range,
            self.lum_range,
        ];
        ensure!(
            vals.iter().all(|v| v.is_finite()),
            "LocalPointColor contains non-finite value"
        );
        Ok(())
    }

    /// Convert to global `PointColor` to share exact range math and preview sRGB swatches.
    #[inline]
    pub fn as_point_color(self) -> PointColor {
        PointColor {
            lum: self.lum,
            chroma: self.chroma,
            hue: self.hue,
            hue_shift: self.hue_shift,
            sat_shift: self.sat_shift,
            lum_shift: self.lum_shift,
            variance: self.variance,
            range: self.range,
            hue_range: self.hue_range,
            sat_range: self.sat_range,
            lum_range: self.lum_range,
        }
    }

    /// Pack into `[sample, adjustment, widths]` (`3 x vec4f`) matching `local_pro_grading.wgsl`.
    pub fn pack_gpu(self) -> [[f32; 4]; 3] {
        let w = self.as_point_color().words();
        [
            [w[0], w[1], w[2], w[6]],
            [w[3], w[4], w[5], if self.is_neutral() { 0.0 } else { 1.0 }],
            [w[7], w[8], w[9], 0.0],
        ]
    }
}

/// Optional `.cube` 3D LUT binding for a single local mask.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LocalLut3DRef {
    /// Filesystem path or built-in preset identifier for the `.cube` 3D LUT.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Blend intensity in `[0.0, 1.0]` applied strictly inside mask alpha.
    #[serde(default = "default_lut_strength")]
    pub strength: f32,
}

impl Default for LocalLut3DRef {
    fn default() -> Self {
        Self {
            path: None,
            strength: 1.0,
        }
    }
}

impl LocalLut3DRef {
    #[inline]
    pub fn is_neutral(&self) -> bool {
        self.path.as_deref().is_none_or(|p| p.trim().is_empty()) || self.strength.abs() <= 1e-4
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.strength.is_finite() && (0.0..=1.0).contains(&self.strength),
            "LocalLut3DRef strength must be finite in 0..=1"
        );
        Ok(())
    }
}

/// Masked local sharpness, edge-preserving denoise, and chroma-frequency de-moire controls.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LocalDetailParams {
    /// Edge-masked multi-scale Unsharp Mask amount in `[0, 100]`.
    pub sharpness: f32,
    /// Unsharp Mask radius in `[0.5, 3.0]` (default `1.0`).
    #[serde(default = "default_sharpness_radius")]
    pub sharpness_radius: f32,
    /// Smooth-area protection threshold in `[0, 100]` (default `25.0`).
    #[serde(default = "default_sharpness_masking")]
    pub sharpness_masking: f32,
    /// Edge-preserving bilateral luminance denoise strength in `[0, 100]`.
    pub denoise_luma: f32,
    /// Edge-aware opponent chroma denoise strength in `[0, 100]`.
    pub denoise_chroma: f32,
    /// Chroma-frequency fabric/architecture de-moire strength in `[0, 100]`.
    pub moire: f32,
}

impl Default for LocalDetailParams {
    fn default() -> Self {
        Self {
            sharpness: 0.0,
            sharpness_radius: 1.0,
            sharpness_masking: 25.0,
            denoise_luma: 0.0,
            denoise_chroma: 0.0,
            moire: 0.0,
        }
    }
}

impl LocalDetailParams {
    #[inline]
    pub fn is_neutral(&self) -> bool {
        self.sharpness.abs() <= 1e-4
            && self.denoise_luma.abs() <= 1e-4
            && self.denoise_chroma.abs() <= 1e-4
            && self.moire.abs() <= 1e-4
    }

    pub fn validate(self) -> Result<()> {
        let vals = [
            self.sharpness,
            self.sharpness_radius,
            self.sharpness_masking,
            self.denoise_luma,
            self.denoise_chroma,
            self.moire,
        ];
        ensure!(
            vals.iter().all(|v| v.is_finite()),
            "LocalDetailParams contains non-finite value"
        );
        ensure!(
            (0.0..=100.0).contains(&self.sharpness)
                && (0.5..=3.0).contains(&self.sharpness_radius)
                && (0.0..=100.0).contains(&self.sharpness_masking)
                && (0.0..=100.0).contains(&self.denoise_luma)
                && (0.0..=100.0).contains(&self.denoise_chroma)
                && (0.0..=100.0).contains(&self.moire),
            "LocalDetailParams value out of range"
        );
        Ok(())
    }
}

/// Layer blend mode applied when compositing a mask's local Pro Grading over the base image.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum LocalBlendMode {
    #[default]
    Normal = 0,
    Luminosity = 1,
    Color = 2,
    SoftLight = 3,
    Multiply = 4,
    Screen = 5,
}

impl LocalBlendMode {
    pub const ALL: [Self; 6] = [
        Self::Normal,
        Self::Luminosity,
        Self::Color,
        Self::SoftLight,
        Self::Multiply,
        Self::Screen,
    ];
}

/// Complete advanced local grading record attached to one canonical local mask slot (`0..134`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct LocalProGradingRecord {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub point_colors: Vec<LocalPointColor>,
    #[serde(default, skip_serializing_if = "LocalLut3DRef::is_neutral")]
    pub lut_3d: LocalLut3DRef,
    #[serde(default, skip_serializing_if = "LocalDetailParams::is_neutral")]
    pub detail: LocalDetailParams,
    #[serde(default, skip_serializing_if = "LocalBlendMode::is_normal")]
    pub blend_mode: LocalBlendMode,
}

impl LocalBlendMode {
    #[inline]
    pub fn is_normal(&self) -> bool {
        *self == Self::Normal
    }
}

impl LocalProGradingRecord {
    #[inline]
    pub fn has_point_color(&self) -> bool {
        self.point_colors.iter().any(|p| !p.is_neutral())
    }

    #[inline]
    pub fn has_lut(&self) -> bool {
        !self.lut_3d.is_neutral()
    }

    #[inline]
    pub fn has_detail(&self) -> bool {
        !self.detail.is_neutral()
    }

    #[inline]
    pub fn is_neutral(&self) -> bool {
        !self.has_point_color() && !self.has_lut() && !self.has_detail()
    }

    /// True if this record holds any user-visible UI state (e.g. a newly added Point Color swatch
    /// before shifts are dragged, or a selected 3D LUT temporarily dialed to 0% strength).
    #[inline]
    pub fn has_any_state(&self) -> bool {
        !self.point_colors.is_empty()
            || self.lut_3d.path.as_deref().is_some_and(|p| !p.trim().is_empty())
            || self.has_detail()
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.point_colors.len() <= MAX_LOCAL_POINT_COLORS,
            "at most {MAX_LOCAL_POINT_COLORS} local point color swatches are allowed per mask"
        );
        for p in &self.point_colors {
            p.validate()?;
        }
        self.lut_3d.validate()?;
        self.detail.validate()?;
        Ok(())
    }
}

/// Sparse map of advanced local grading records keyed by canonical mask record index (`0..134`).
pub type LocalProGradingBank = BTreeMap<u8, LocalProGradingRecord>;
