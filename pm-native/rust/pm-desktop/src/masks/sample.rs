use super::{Geometry, Masks, Tool};

impl Masks {
    pub(super) fn sampled_range(&mut self, rgb: [f32; 3]) -> Geometry {
        if self.tool == Tool::Luminance {
            let luma = rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722;
            let span = if self.upper == self.lower {
                0.25
            } else {
                (self.upper - self.lower).max(0.08)
            };
            self.lower = (luma - span * 0.5).clamp(0., 0.95);
            self.upper = (luma + span * 0.5).clamp(self.lower + 0.04, 1.);
            self.luminance_range()
        } else {
            self.color =
                rgb.map(|v| (pm_engine::linear_to_srgb(v.clamp(0., 1.)) * 255.).round() as u8);
            self.color_range(rgb)
        }
    }
}
