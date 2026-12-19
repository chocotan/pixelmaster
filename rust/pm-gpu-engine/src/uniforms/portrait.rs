//! Typed frame companions; these controls never share an untyped parameter slab.
use super::{beauty::BeautyParams, makeup::MakeupParams, skin::SkinToneParams};
use anyhow::{ensure, Result};
const _: () = assert!(std::mem::size_of::<BeautyParams>() <= 512);
const _: () = assert!(std::mem::size_of::<super::skin::SkinToneUniform>() <= 512);
const _: () = assert!(std::mem::size_of::<super::makeup::MakeupUniform>() <= 16 * 1024);
#[derive(Clone, Copy, Debug)]
pub struct PortraitParams {
    pub beauty: BeautyParams,
    pub skin_texture_overrides: pm_render_contract::SkinTextureOverrides,
    pub skin: SkinToneParams,
    pub makeup: MakeupParams,
}
impl Default for PortraitParams {
    fn default() -> Self {
        Self {
            beauty: Default::default(),
            skin_texture_overrides: [None; pm_render_contract::semantics::PERSON_SLOTS],
            skin: Default::default(),
            makeup: Default::default(),
        }
    }
}
impl PortraitParams {
    pub fn skin_texture_values(&self) -> pm_render_contract::SkinTextureValues {
        pm_render_contract::SkinTextureValues {
            gloss: self.beauty.smooth[3],
            texture: self.beauty.repair[3],
            clarity: self.beauty.unify[2],
        }
    }

    pub fn skin_texture_active(&self) -> bool {
        let global = self.skin_texture_values();
        global != Default::default()
            || self
                .skin_texture_overrides
                .iter()
                .flatten()
                .any(|edit| edit.resolve(global) != Default::default())
    }

    pub fn validate(&self) -> Result<()> {
        self.beauty.validate()?;
        pm_render_contract::validate_skin_texture_overrides(&self.skin_texture_overrides)
            .map_err(anyhow::Error::msg)?;
        ensure!(
            self.beauty.face_hl[3] == 0.
                && self.beauty.body_hl[3] == 0.
                && self.beauty.unify[3] == 0.
                && self.beauty.moisturize[2..] == [0., 0.],
            "S3 composition reserved control lanes must be zero"
        );
        self.skin.validate()?;
        self.makeup.validate()?;
        ensure!(
            self.skin.active_face == self.makeup.active_face,
            "portrait stages disagree on activeFace"
        );
        Ok(())
    }
    pub fn is_identity(&self) -> bool {
        self.beauty.is_identity()
            && !self.skin_texture_active()
            && self.skin.is_identity()
            && self.makeup.is_identity()
    }
}
