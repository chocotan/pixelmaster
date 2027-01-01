use super::{local::local_record_count, AdjustParams, LOCAL_ADJUSTMENT_RECORDS};
use anyhow::{bail, ensure, Result};

/// Recipe-level checks do not require a renderer, a sidecar list or a wire layout.
pub(crate) struct RecipeValidator;

impl RecipeValidator {
    pub(crate) fn validate(revision: u64, params: &AdjustParams) -> Result<()> {
        ensure!(revision != 0, "render parameter revision must be non-zero");
        validate_finite_params(params)?;
        Self::validate_curve_and_detail(params)?;
        ensure!(
            params.ai_denoise_amount.is_finite()
                && (0.0..=100.0).contains(&params.ai_denoise_amount),
            "AI denoise amount must be within 0..100"
        );
        ensure!(
            local_record_count(params) <= LOCAL_ADJUSTMENT_RECORDS,
            "at most {} non-zero local adjustment masks are supported",
            LOCAL_ADJUSTMENT_RECORDS
        );
        Ok(())
    }

    pub(crate) fn validate_curve_and_detail(params: &AdjustParams) -> Result<()> {
        ensure!(
            params.parametric_regions.iter().all(|v| v.is_finite() && (-100.0..=100.0).contains(v)),
            "parameter curve regions must be finite within -100..100"
        );
        let [a, b, c] = params.parametric_splits;
        ensure!(
            [a, b, c].iter().all(|v| v.is_finite()) && a >= 10.0 && c <= 90.0 && a < b && b < c,
            "parameter curve split points must be ordered within 10..90"
        );
        ensure!(
            [
                params.noise_reduction_detail,
                params.noise_reduction_contrast,
                params.color_noise_detail,
                params.color_noise_smoothness,
                params.sharpen_masking,
            ]
            .iter()
            .all(|v| v.is_finite() && (0.0..=100.0).contains(v)),
            "noise detail and sharpening masking must be finite within 0..100"
        );
        Ok(())
    }

    #[cfg(feature = "wgpu-backend")]
    pub(crate) fn output(
        revision: u64,
        params: &AdjustParams,
        format: pm_gpu_engine::export::ExportFormat,
    ) -> Result<pm_gpu_engine::export::OutputContract> {
        Self::validate(revision, params)?;
        pm_gpu_engine::export::OutputContract::from_controls(
            format, params.hdr_enabled, params.hdr_max_ev, params.sdr_rendition(),
        )
    }
}

impl AdjustParams {
    pub(crate) fn sdr_rendition(&self) -> [f32; 6] {
        [
            self.sdr_brightness,
            self.sdr_contrast,
            self.sdr_highlights,
            self.sdr_shadows,
            self.sdr_whites,
            self.sdr_clarity,
        ]
    }
}

/// Checks numeric validity and control-specific bounds without requiring a render session.
pub fn validate_finite_params(params: &AdjustParams) -> Result<()> {
    params.validate_skin_texture()?;
    params.validate_body_controls()?;
    anyhow::ensure!([params.skin_temperature, params.skin_tint, params.body_slim,
        params.distortion, params.chromatic_aberration, params.keystone_v, params.keystone_h]
        .iter().all(|value| value.is_finite() && (-100.0..=100.0).contains(value)),
        "signed skin, body reshape, and lens geometry controls must be finite within -100..100");
    anyhow::ensure!([params.silkworm, params.fade, params.soft_glow, params.portrait_blur, params.color_dispersion, params.radial_blur]
        .iter().all(|value| value.is_finite() && (0.0..=100.0).contains(value)),
        "silkworm and optical/film effect controls must be finite within 0..100");
    anyhow::ensure!([params.teeth_brightness, params.teeth_desaturation]
        .iter().all(|value| (0.0..=100.0).contains(value)), "invalid teeth color settings");
    anyhow::ensure!((0.0..=5.0).contains(&params.hdr_max_ev)
        && params.sdr_rendition().iter().all(|v|(-100.0..=100.0).contains(v)),"invalid HDR/SDR rendition settings");
    if !(0.0..=2.0).contains(&params.vignette_style) || params.vignette_style.fract() != 0.0 {
        bail!("invalid vignette style");
    }
    if !(0.0..=crate::point_color::MAX_POINTS as f32).contains(&params.point_count)
        || params.point_count.fract() != 0.0
    {
        bail!("invalid point color sample count");
    }
    if !(0.0..=5.0).contains(&params.profile_id)
        || params.profile_id.fract() != 0.0
        || !(0.0..=200.0).contains(&params.profile_amount)
    {
        bail!("unsupported profile or profile amount");
    }
    if !(0.0..=4.0).contains(&params.lens_profile_mode)
        || params.lens_profile_mode.fract() != 0.0
        || !(0.0..=1.0).contains(&params.lens_auto_crop)
        || params.lens_auto_crop.fract() != 0.0
        || ![
            params.lens_distortion_amount,
            params.lens_tca_amount,
            params.lens_vignette_amount,
        ]
        .iter()
        .all(|v| v.is_finite() && (0.0..=200.0).contains(v))
    {
        bail!("invalid lens profile optical correction settings");
    }
    if !(0.0..=1000.0).contains(&params.global_lut_id)
        || params.global_lut_id.fract() != 0.0
        || !(0.0..=4.0).contains(&params.global_lut_color_space)
        || params.global_lut_color_space.fract() != 0.0
        || !(0.0..=12.0).contains(&params.creative_look_id)
        || params.creative_look_id.fract() != 0.0
        || !(0.0..=3.0).contains(&params.creative_look_illuminant)
        || params.creative_look_illuminant.fract() != 0.0
        || ![
            params.global_lut_strength,
            params.color_match_strength,
            params.color_match_skin_protect,
            params.creative_look_strength,
        ]
        .iter()
        .all(|v| v.is_finite() && (0.0..=100.0).contains(v))
    {
        bail!("invalid global 3D LUT, creative look, or color match settings");
    }
    if ![params.color_match_tone, params.color_match_color]
        .iter()
        .all(|v| v.is_finite() && (0.0..=200.0).contains(v))
    {
        bail!("invalid color match tone/color scaling");
    }
    if !(0.0..=100.0).contains(&params.defringe_amount) {
        bail!("invalid defringe amount");
    }
    if params.lens_blur_amount > 0.0
        && (!(0.0..=100.0).contains(&params.lens_blur_amount)
            || !(0.0..=1.0).contains(&params.lens_blur_focus)
            || !(0.05..=0.5).contains(&params.lens_blur_range)
            || !(0.0..=100.0).contains(&params.lens_blur_catseye))
    {
        bail!("invalid lens blur controls");
    }
    if params.relight_preset > 6
        || params.relight_active_slot > 3
        || ![
            params.relight_amount,
            params.relight_bg_dim,
            params.relight_delight,
            params.relight_sss,
            params.relight_ao,
        ]
        .iter()
        .all(|v| v.is_finite() && (0.0..=100.0).contains(v))
        || ![params.relight_ambient, params.relight_normal_strength]
            .iter()
            .all(|v| v.is_finite() && (0.0..=200.0).contains(v))
    {
        bail!("invalid portrait relight controls");
    }
    for slot in &params.relight_lights {
        if slot.kind > 4
            || !( -180.0..=180.0).contains(&slot.azimuth)
            || !(-75.0..=85.0).contains(&slot.elevation)
            || !(0.3..=3.0).contains(&slot.distance)
            || !(0.0..=200.0).contains(&slot.intensity)
            || !(2000.0..=10000.0).contains(&slot.kelvin)
            || !(0.0..=100.0).contains(&slot.color_sat)
            || !(0.0..=360.0).contains(&slot.color_hue)
            || !(15.0..=120.0).contains(&slot.cone_angle)
            || ![slot.softness, slot.shadow, slot.falloff]
                .iter()
                .all(|v| v.is_finite() && (0.0..=100.0).contains(v))
            || !slot
                .target_offset
                .iter()
                .all(|v| v.is_finite() && (-2.0..=2.0).contains(v))
        {
            bail!("invalid portrait relight slot parameters");
        }
    }
    if let Some(anchor) = params.relight_anchor {
        if !anchor.iter().all(|v| v.is_finite()) {
            bail!("invalid portrait relight anchor");
        }
    }
    params.color_match_stats.validate()?;
    super::finite::check(params)?;
    Ok(())
}
