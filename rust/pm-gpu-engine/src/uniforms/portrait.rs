//! Typed frame companions; these controls never share an untyped parameter slab.
use super::{beauty::BeautyParams, makeup::MakeupParams, skin::SkinToneParams};
use anyhow::{ensure, Result};
const _: () = assert!(std::mem::size_of::<BeautyParams>() <= 512);
const _: () = assert!(std::mem::size_of::<super::skin::SkinToneUniform>() <= 512);
const _: () = assert!(std::mem::size_of::<super::makeup::MakeupUniform>() <= 16 * 1024);
#[derive(Clone, Copy, Debug, Default)]
pub struct PortraitParams {
    pub beauty: BeautyParams,
    pub skin: SkinToneParams,
    pub makeup: MakeupParams,
}
impl PortraitParams {
    pub fn validate(&self) -> Result<()> {
        self.beauty.validate()?;
        ensure!(self.beauty.face_hl[3]==0. && self.beauty.body_hl[3]==0. && self.beauty.unify[3]==0. && self.beauty.moisturize[2..]==[0.,0.], "S3 composition reserved control lanes must be zero");
        self.skin.validate()?;
        self.makeup.validate()?;
        ensure!(
            self.skin.active_face == self.makeup.active_face,
            "portrait stages disagree on activeFace"
        );
        Ok(())
    }
    pub fn is_identity(&self) -> bool {
        self.beauty.is_identity() && self.skin.is_identity() && self.makeup.is_identity()
    }
}
