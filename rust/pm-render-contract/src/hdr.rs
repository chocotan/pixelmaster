//! Shared HDR colorimetry metadata contract for linear sRGB/Rec.709 D65 HDR transport.

use serde::Serialize;

/// Linear sRGB/Rec.709 D65 HDR color metadata shared across GPU export contracts and encoders.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct HdrColorMetadata {
    pub primaries: [[f32; 2]; 3],
    pub white_xy: [f32; 2],
    pub reference_white_nits: f32,
    pub peak_linear: f32,
    pub transfer: &'static str,
}

impl HdrColorMetadata {
    /// Construct Rec.709/sRGB primaries, D65 reference white (100 nit), linear transfer metadata.
    pub fn linear_srgb_d65(max_ev: f32) -> Self {
        Self {
            primaries: [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]],
            white_xy: [0.3127, 0.3290],
            reference_white_nits: 100.0,
            peak_linear: 2.0f32.powf(max_ev),
            transfer: "linear",
        }
    }
}
