//! LightCraft Point Color metadata/parameter resolution (colorops.rs, b70ae174, MIT).
//! Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
//! See docs/technical/licenses/algorithm-MIT.txt.
use serde::{Deserialize, Serialize};
pub const MAX_POINTS: usize = 8;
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
    /// Half widths of the Oklab selection, in radians, chroma and lightness.
    pub fn widths(self) -> [f32; 3] {
        const RANGE_AT_UNIT_SCALE: f32 = 50.;
        const MIN_SCALE: f32 = 0.05;
        let scale = (self.range.clamp(0., 100.) / RANGE_AT_UNIT_SCALE).max(MIN_SCALE);
        let width = |value: f32, min: f32, span: f32| {
            (min + span * value.clamp(0., 100.) / 100.) * scale
        };
        [
            width(self.hue_range, 0.10, 0.60),
            width(self.sat_range, 0.02, 0.12),
            width(self.lum_range, 0.05, 0.40),
        ]
    }

    /// cbindgen:ignore
    pub const MAX_HUE_SHIFT_RAD: f32 = 0.5;
    /// cbindgen:ignore
    pub const MAX_LIGHTNESS_SHIFT: f32 = 0.2;
    const MAX_VARIANCE: f32 = 0.8;

    fn shifts(self) -> [f32; 4] {
        let signed = |value: f32| value.clamp(-100., 100.) / 100.;
        [
            signed(self.hue_shift) * Self::MAX_HUE_SHIFT_RAD,
            signed(self.sat_shift),
            signed(self.lum_shift) * Self::MAX_LIGHTNESS_SHIFT,
            signed(self.variance) * Self::MAX_VARIANCE,
        ]
    }

    pub fn words(self) -> [f32; POINT_WORDS] {
        let [dh, dc, dl, variance] = self.shifts();
        let [hue, chroma, lightness] = self.widths();
        [self.lum, self.chroma.max(0.), self.hue.to_radians(), dh, dc, dl, variance,
         hue, chroma, lightness]
    }

    /// Local point adjustments carry an active bit. The global pass compacts
    /// neutral samples away and leaves that lane reserved.
    pub(crate) fn gpu_vectors(self, local_active: bool) -> [[f32; 4]; 3] {
        let [l, c, h, dh, dc, dl, variance, wh, wc, wl] = self.words();
        [[l, c, h, variance], [dh, dc, dl, u8::from(local_active) as f32], [wh, wc, wl, 0.]]
    }

    /// Display-encoded probe colour used only to choose controls.
    pub fn from_encoded(rgb: [f32; 3]) -> Self {
        use pm_render_contract::color::{linear_to_oklab, srgb_to_linear_unbounded};
        let [lum, a, bb] = linear_to_oklab(rgb.map(srgb_to_linear_unbounded));
        Self {
            lum,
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
        let [dh, dc, dl, _] = self.shifts();
        let h = self.hue.to_radians() + dh;
        let c = (self.chroma.max(0.) * (1.0 + dc)).max(0.0);
        let l = (self.lum + dl).clamp(0.0, 1.0);
        Self::oklab_lch_to_srgb8(l, c, h)
    }
}

/// The serialized count is a float for legacy hosts. Use bounded integer
/// indices for all operations and write back only when the list changes.
impl crate::AdjustParams {
    pub fn point_samples(&self) -> &[PointColor] {
        &self.point_colors[..(self.point_count as usize).min(MAX_POINTS)]
    }

    pub(crate) fn active_points(&self) -> impl Iterator<Item = PointColor> + '_ {
        self.point_samples().iter().copied().filter(|p| !p.is_neutral())
    }

    pub fn push_point_color(&mut self, point: PointColor) -> bool {
        let index = self.point_samples().len();
        let Some(slot) = self.point_colors.get_mut(index) else { return false };
        *slot = point;
        self.point_count = (index + 1) as f32;
        true
    }

    pub fn remove_point_color(&mut self, index: usize) -> bool {
        let count = self.point_samples().len();
        if index >= count { return false; }
        self.point_colors.copy_within(index + 1..count, index);
        self.point_colors[count - 1] = PointColor::default();
        self.point_count = (count - 1) as f32;
        true
    }

    pub fn clear_point_colors(&mut self) {
        self.point_colors.fill(PointColor::default());
        self.point_count = 0.;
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
