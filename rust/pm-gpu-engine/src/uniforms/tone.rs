use anyhow::{bail, Result};

/// Halide S5 controls; all slots match WGSL vec4 alignment. RGB matrices are row-major.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ToneParams {
    /// Exposure EV, contrast, highlights, shadows (sliders in -100..100).
    pub basic: [f32; 4],
    /// Whites, blacks, brightness, unused.
    pub endpoints: [f32; 4],
    /// Kelvin, relative temperature, tint, Native WB matrix enabled.
    /// Host packing must zero relative temperature/tint when applying the Native matrix.
    pub white_balance: [f32; 4],
    /// Rows multiply RGB. For relative Ohno WB, the first two .w values
    /// carry the reference white xy on the same locus as the source.
    pub wb_matrix: [[f32; 4]; 3],
    /// Row 0 .w enables calibration. Rows 1 and 2 .w carry Ohno source xy.
    pub calibration: [[f32; 4]; 3],
    /// Source low/median/high EV statistics, valid flag; required for highlights/shadows.
    pub statistics: [f32; 4],
    /// Texture, clarity, sharpen amount, noise reduction amount.
    pub detail: [f32; 4],
    /// Sharpen radius, sharpen detail, sharpen masking, Ohno WB enabled.
    pub sharpen: [f32; 4],
    /// RAW defaults enabled, exposure white = 2^(-0.7-baselineEV), HDR export, repairs active.
    pub source: [f32; 4],
    /// Internal resource presence flags; set by TonePass, never by the caller.
    pub resources: [u32; 4],
}

// SAFETY: repr(C), exclusively 16-byte arrays, no implicit padding or invalid bit patterns.
unsafe impl bytemuck::Zeroable for ToneParams {}
unsafe impl bytemuck::Pod for ToneParams {}

impl Default for ToneParams {
    fn default() -> Self {
        Self {
            basic: [0.0; 4],
            endpoints: [0.0; 4],
            white_balance: [0.0; 4],
            wb_matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            calibration: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            statistics: [0.0; 4],
            detail: [0.0; 4],
            sharpen: [1.0, 25.0, 0.0, 0.0],
            source: [0.0, 0.61557221, 0.0, 0.0],
            resources: [0; 4],
        }
    }
}

impl ToneParams {
    pub fn validate(&self) -> Result<()> {
        let floats = bytemuck::cast_slice::<_, f32>(std::slice::from_ref(self));
        // Resource flags are integer bit patterns and are overwritten before upload.
        if floats[..floats.len() - 4]
            .iter()
            .any(|v| !v.is_finite() || v.abs() > 65504.0)
        {
            bail!("S5 tone uniforms must be finite f16-range values");
        }
        if self.source[2] > 0.5 {
            bail!("S5 HDR export requires a separate headroom sidecar; not supported yet");
        }
        if self.source[0] > 0.5 && self.source[1] <= 0.01 {
            bail!("S5 RAW defaults require source exposure white metadata");
        }
        if self.statistics[3] > 0.5
            && !(self.statistics[0] <= self.statistics[1]
                && self.statistics[1] <= self.statistics[2])
        {
            bail!("S5 scene EV statistics must be ordered low <= median <= high");
        }
        Ok(())
    }

    pub fn needs_guide(&self) -> bool {
        self.basic[2].abs() > 1e-3
            || self.basic[3].abs() > 1e-3
            || self.detail[..3].iter().any(|v| v.abs() > 1e-5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn uniform_layout_and_metadata_are_explicit() {
        assert_eq!(std::mem::size_of::<ToneParams>(), 14 * 16);
        let mut p = ToneParams::default();
        p.validate().unwrap();
        assert!(!p.needs_guide());
        p.basic[2] = 30.0;
        assert!(p.needs_guide());
        p.statistics = [-8.0, -3.0, -1.0, 1.0];
        p.validate().unwrap();
        p.statistics[0] = 0.0;
        assert!(p.validate().is_err());
        p.statistics[3] = 0.0;
        p.source = [1.0, 0.0, 0.0, 0.0];
        assert!(p.validate().is_err());
        p.source[1] = 0.61557221;
        p.source[2] = 1.0;
        assert!(p.validate().is_err());
    }
}
