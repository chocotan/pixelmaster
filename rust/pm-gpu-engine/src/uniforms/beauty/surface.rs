//! Three early S3 controls. These run before post-texture HLFreq (#22/#23).
use super::BeautyParams;
use anyhow::{ensure, Result};
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct SurfaceParams {
    /// Skin smoothing, keep texture, neutral-gray stereoscopic, deoil; UI units.
    pub effects: [f32; 4],
}
unsafe impl bytemuck::Zeroable for SurfaceParams {}
unsafe impl bytemuck::Pod for SurfaceParams {}
impl Default for SurfaceParams {
    fn default() -> Self {
        Self {
            effects: [0., 50., 0., 0.],
        }
    }
}
impl SurfaceParams {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.effects
                .iter()
                .all(|v| v.is_finite() && (0. ..=100.).contains(v)),
            "S3 surface controls must be finite in 0..100"
        );
        Ok(())
    }
    pub fn is_identity(&self) -> bool {
        self.effects[0] == 0. && self.effects[2] == 0. && self.effects[3] == 0.
    }
}
impl TryFrom<&BeautyParams> for SurfaceParams {
    type Error = anyhow::Error;
    fn try_from(p: &BeautyParams) -> Result<Self> {
        p.validate()?;
        ensure!([p.face_hl[0],p.body_hl[0],p.smooth[3],p.repair[0],p.repair[1],p.repair[3],p.unify[0],p.unify[1],p.unify[2],p.moisturize[0],p.moisturize[1]].iter().all(|v|*v==0.),"S3 SurfacePass only consumes skin_smooth/keep_texture/neutral_gray/deoil; other controls require their own ordered plugins");
        let params = Self {
            effects: [p.smooth[0], p.smooth[1], p.smooth[2], p.repair[2]],
        };
        params.validate()?;
        Ok(params)
    }
}
