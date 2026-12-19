//! S3 controls in UI slider units; passive high/low values do not activate a pass.
#[path = "beauty/surface.rs"]
pub mod surface;
use anyhow::{ensure, Result};
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct BeautyParams {
    pub face_hl: [f32; 4], // amount, high, low, reserved
    pub body_hl: [f32; 4],
    pub smooth: [f32; 4], // skin smooth, keep texture, neutral gray, signed gloss
    pub repair: [f32; 4], // blemish, dark circle, deoil, signed skin texture
    pub unify: [f32; 4],  // face unify, body unify, skin clarity, reserved
    pub moisturize: [f32; 4], // face, body, reserved, reserved
}
unsafe impl bytemuck::Zeroable for BeautyParams {}
unsafe impl bytemuck::Pod for BeautyParams {}
impl Default for BeautyParams {
    fn default() -> Self {
        Self {
            face_hl: [0., 55., 50., 0.],
            body_hl: [0., 55., 50., 0.],
            smooth: [0., 50., 0., 0.],
            repair: [0.; 4],
            unify: [0.; 4],
            moisturize: [0.; 4],
        }
    }
}
impl BeautyParams {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.unify[2] >= 0., "skinClarity must be nonnegative");
        let floats: &[f32] = bytemuck::cast_slice(std::slice::from_ref(self));
        ensure!(
            floats
                .iter()
                .all(|v| v.is_finite() && (-100. ..=100.).contains(v)),
            "S3 controls must be finite slider values in -100..100"
        );
        ensure!(
            self.face_hl[..3]
                .iter()
                .chain(&self.body_hl[..3])
                .all(|v| *v >= 0.),
            "HL frequency controls must be nonnegative"
        );
        Ok(())
    }
    pub fn unsupported(&self) -> Vec<&'static str> {
        [
            (self.smooth[0], "skin_smooth"),
            (self.smooth[2], "neutral_gray_stereoscopic"),
            (self.smooth[3], "skin_glow"),
            (self.repair[0], "blemish"),
            (self.repair[1], "dark_circle"),
            (self.repair[2], "deoil"),
            (self.repair[3], "skin_texture"),
            (self.unify[0], "face_skin_uniform"),
            (self.unify[1], "body_skin_uniform"),
            (self.unify[2], "skin_clarity"),
            (self.moisturize[0], "face_moisturize"),
            (self.moisturize[1], "body_moisturize"),
        ]
        .into_iter()
        .filter_map(|(v, name)| if v != 0. { Some(name) } else { None })
        .collect()
    }
    pub fn is_identity(&self) -> bool {
        self.face_hl[0] == 0. && self.body_hl[0] == 0. && self.unsupported().is_empty()
    }
}
