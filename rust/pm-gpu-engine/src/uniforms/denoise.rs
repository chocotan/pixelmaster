//! S2 values map directly to graph/common.h and tone_color.cpp (no slider remapping).

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DenoiseParams {
    pub luminance_amount: f32,
    pub chroma_amount: f32,
    pub luminance_detail: f32,
    pub luminance_contrast: f32,
    pub color_detail: f32,
    pub color_smoothness: f32,
    pub dehaze: f32,
    /// Source-analysis high-percentile EV (Halide parameter 170), not a slider.
    pub tone_high_ev: f32,
    /// Top-left of the output inside the sampled input, including its S1 halo.
    pub input_origin: [u32; 2],
    /// x is populated at dispatch for local controls. y is defringe strength in hundredths.
    pub padding: [u32; 2],
}

// All members have the same four-byte alignment; the WGSL uniform is 48 bytes.
unsafe impl bytemuck::Zeroable for DenoiseParams {}
unsafe impl bytemuck::Pod for DenoiseParams {}

impl DenoiseParams {
    /// Keep preview, bounded export and export precision planning in sync.
    pub(crate) fn global_active(&self) -> bool {
        self.luminance_amount != 0.
            || self.chroma_amount != 0.
            || self.dehaze != 0.
            || self.padding[1] != 0
    }

    /// Mirrors finite_or_zero(params(index)) at the Halide boundary.
    pub fn from_halide(values: &[f32; 1920], input_origin: [u32; 2]) -> Self {
        let p = |i: usize| {
            let v = values[i];
            if v.is_finite() && v.abs() <= 65504.0 {
                v
            } else {
                0.0
            }
        };
        Self {
            luminance_amount: p(147),
            chroma_amount: p(150),
            luminance_detail: p(1727),
            luminance_contrast: p(1728),
            color_detail: p(1729),
            color_smoothness: p(1730),
            dehaze: p(145),
            tone_high_ev: p(170),
            input_origin,
            padding: [0; 2],
        }
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            [
                self.luminance_amount,
                self.chroma_amount,
                self.luminance_detail,
                self.luminance_contrast,
                self.color_detail,
                self.color_smoothness,
                self.dehaze,
                self.tone_high_ev
            ]
            .iter()
            .all(|v| v.is_finite() && v.abs() <= 65504.0),
            "S2 parameters must be finite and inside the Halide f16 domain"
        );
        Ok(())
    }
}
