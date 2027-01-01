//! LightCraft Point Color metadata/parameter resolution (colorops.rs, b70ae174, MIT).
//! Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
//! See docs/technical/licenses/algorithm-MIT.txt.
use serde::{Deserialize, Serialize};
pub const MAX_POINTS: usize = 8;
pub const POINT_COUNT: usize = 1634;
pub const POINT_BASE: usize = 1635;
pub const POINT_WORDS: usize = 10;
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct PointColor {
    pub lum: f32,
    pub chroma: f32,
    pub hue: f32,
    pub hue_shift: f32,
    pub sat_shift: f32,
    pub lum_shift: f32,
    /// Stored spread from the sample. Keep this sign for existing projects and GPU uniforms.
    pub variance: f32,
    pub range: f32,
    pub hue_range: f32,
    pub sat_range: f32,
    pub lum_range: f32,
}
impl Default for PointColor {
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
impl PointColor {
    /// Desktop Color Uniformity. Positive amounts bring nearby colors closer to the sample.
    pub fn uniformity(&self) -> f32 {
        0.0 - self.variance
    }

    /// Convert the user-facing slider value to the existing signed variance parameter.
    pub fn set_uniformity(&mut self, value: f32) {
        self.variance = 0.0 - value.clamp(-100.0, 100.0);
    }

    pub fn is_neutral(self) -> bool {
        self.hue_shift == 0.0
            && self.sat_shift == 0.0
            && self.lum_shift == 0.0
            && self.variance == 0.0
    }
    pub fn words(self) -> [f32; POINT_WORDS] {
        let k = (self.range.clamp(0.0, 100.0) / 50.0).max(0.05);
        [
            self.lum,
            self.chroma.max(0.0),
            self.hue.to_radians(),
            self.hue_shift.clamp(-100.0, 100.0) / 100.0 * 0.5,
            self.sat_shift.clamp(-100.0, 100.0) / 100.0,
            self.lum_shift.clamp(-100.0, 100.0) / 100.0 * 0.2,
            self.variance.clamp(-100.0, 100.0) / 100.0 * 0.8,
            (0.1 + 0.6 * self.hue_range.clamp(0.0, 100.0) / 100.0) * k,
            (0.02 + 0.12 * self.sat_range.clamp(0.0, 100.0) / 100.0) * k,
            (0.05 + 0.4 * self.lum_range.clamp(0.0, 100.0) / 100.0) * k,
        ]
    }
    /// A single already Halide-rendered probe colour, used only to choose controls.
    pub fn from_encoded(rgb: [f32; 3]) -> Self {
        let [r, g, b] = rgb.map(|v| {
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        });
        let l = (0.4121764600 * r + 0.5362739563 * g + 0.05144037306 * b).cbrt();
        let m = (0.2119092047 * r + 0.6807178855 * g + 0.1073998436 * b).cbrt();
        let s = (0.08834481239 * r + 0.2818539739 * g + 0.6302809119 * b).cbrt();
        let a = 1.977998495 * l - 2.428592205 * m + 0.4505937099 * s;
        let bb = 0.02590403706 * l + 0.7827717662 * m - 0.8086757660 * s;
        Self {
            lum: 0.2104542553 * l + 0.7936177850 * m - 0.004072046839 * s,
            chroma: a.hypot(bb),
            hue: bb.atan2(a).to_degrees().rem_euclid(360.0),
            ..Default::default()
        }
    }

    /// Convert any Oklab `(L, C, h_rad)` triple into display-encoded sRGB `[u8; 3]`
    /// while preserving perceptual hue and lightness via chroma gamut intersection.
    pub fn oklab_lch_to_srgb8(lum: f32, chroma: f32, hue_rad: f32) -> [u8; 3] {
        let l = lum.clamp(0.0, 1.0);
        let c = chroma.max(0.0);
        let (sin_h, cos_h) = hue_rad.sin_cos();
        let to_linear = |scale: f32| -> [f32; 3] {
            let a = c * scale * cos_h;
            let b = c * scale * sin_h;
            let l_ = l + 0.3963377774 * a + 0.2158037573 * b;
            let m_ = l - 0.1055613458 * a - 0.06385417283 * b;
            let s_ = l - 0.08948418498 * a - 1.291485548 * b;
            let lc = l_ * l_ * l_;
            let mc = m_ * m_ * m_;
            let sc = s_ * s_ * s_;
            [
                4.077186584 * lc - 3.307622433 * mc + 0.2308591902 * sc,
                -1.268576503 * lc + 2.609687090 * mc - 0.3411557376 * sc,
                -0.004196542781 * lc - 0.7033996582 * mc + 1.706796050 * sc,
            ]
        };
        let mut rgb = to_linear(1.0);
        if c > 1e-6 && rgb.iter().any(|&v| !(0.0..=1.0).contains(&v)) {
            let mut lo = 0.0f32;
            let mut hi = 1.0f32;
            for _ in 0..10 {
                let mid = 0.5 * (lo + hi);
                let candidate = to_linear(mid);
                if candidate.iter().all(|&v| (0.0..=1.0).contains(&v)) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            rgb = to_linear(lo);
        }
        rgb.map(|v| (crate::decode::linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8)
    }

    /// Display-encoded sRGB `[u8; 3]` of the sampled Oklab source color.
    pub fn source_srgb8(self) -> [u8; 3] {
        Self::oklab_lch_to_srgb8(self.lum, self.chroma, self.hue.to_radians())
    }

    /// Display-encoded sRGB `[u8; 3]` after applying this swatch's hue/sat/lum shifts.
    pub fn shifted_srgb8(self) -> [u8; 3] {
        let w = self.words();
        let h = w[2] + w[3];
        let c = (w[1] * (1.0 + w[4])).max(0.0);
        let l = (w[0] + w[5]).clamp(0.0, 1.0);
        Self::oklab_lch_to_srgb8(l, c, h)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn neutral_probe_and_bounded_ranges() {
        let p = PointColor::from_encoded([0.5; 3]);
        assert!(p.chroma < 0.001);
        assert!((0.0..1.0).contains(&p.lum));
        let w = PointColor { range: 0.0, ..p }.words();
        assert!(w[7..].iter().all(|v| *v > 0.0));
    }
}
