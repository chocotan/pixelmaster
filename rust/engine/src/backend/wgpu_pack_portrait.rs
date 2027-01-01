//! Product parameter mapping for verified S3/S4/S6 controls; Core owns activation.
use crate::AdjustParams;
use anyhow::{ensure, Result};
use pm_gpu_engine::uniforms::{
    beauty::BeautyParams,
    makeup::MakeupParams,
    portrait::PortraitParams,
    skin::{ActiveFace, SkinPreset, SkinToneParams},
};
pub(crate) use crate::backend::validate_face_selection as active_face;

pub(crate) fn pack(p: &AdjustParams) -> Result<PortraitParams> {
    crate::render_params::validate_finite_params(p)?;
    pack_validated(p)
}

/// RecipeValidator has checked the original controls. Validate the actual
/// portrait uniforms here before a profile can adjust any color controls.
pub(super) fn pack_validated(p: &AdjustParams) -> Result<PortraitParams> {
    ensure!(
        p.skin_tone_preset.fract() == 0. && (0.0..=8.0).contains(&p.skin_tone_preset),
        "skinTonePreset must be an integer 0..8"
    );
    let active_face: ActiveFace = active_face(p.active_face)?;
    let params = PortraitParams {
        skin_texture_overrides: p.skin_texture_overrides,
        beauty: BeautyParams {
            face_hl: [p.face_hl_smooth, p.face_hl_high, p.face_hl_low, 0.],
            body_hl: [p.retouch_body_hlsmooth, p.body_hl_high, p.body_hl_low, 0.],
            smooth: [
                p.skin_smooth,
                p.keep_texture,
                p.neutral_gray_stereoscopic,
                p.skin_glow,
            ],
            repair: [p.blemish, p.dark_circle, p.deoil, p.skin_texture],
            unify: [p.face_skin_uniform, p.body_skin_uniform, p.skin_clarity, 0.],
            moisturize: [p.face_moisturize, p.body_moisturize, 0., 0.],
        },
        skin: SkinToneParams {
            whiten: p.skin_whiten,
            ruddy: p.skin_ruddy,
            temperature: p.skin_temperature,
            tint: p.skin_tint,
            face_bright: p.face_bright,
            translucency: p.skin_translucency,
            preset: SkinPreset::try_from(p.skin_tone_preset as u8)?,
            preset_amount: p.skin_tone_preset_amount,
            active_face,
        },
        makeup: MakeupParams {
            teeth_white: p.teeth_white,
            teeth_desaturation: p.teeth_desaturation,
            teeth_brightness: p.teeth_brightness,
            eye_bright: p.eye_bright,
            eye_white: p.eye_bright_white,
            eye_highlight: p.eye_bright_highlight,
            eyelight: p.eyelight_params()?,
            eye_pupil: p.eye_bright_pupil,
            eye_red: p.eye_red,
            silkworm: p.silkworm,
            stereo_highlight: p.stereo_highlight,
            stereo_shadow: p.stereo_shadow,
            brow_enhance: p.brow_enhance,
            eye_enhance: p.eye_makeup_enhance,
            eye_saturation: p.eye_makeup_sat,
            eye_luma: p.eye_makeup_luma,
            eye_stereo: p.eye_makeup_stereo,
            lip_enhance: p.lip_enhance,
            lip_saturation: p.lip_sat,
            lip_luma: p.lip_luma,
            lip_stereo: p.lip_stereo,
            active_face,
        },
    };
    params.validate()?;
    Ok(params)
}

#[cfg(test)]
#[path = "wgpu_s3_mapping_tests.rs"]
mod tests;
