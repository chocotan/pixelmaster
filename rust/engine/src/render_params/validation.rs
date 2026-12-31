use super::*;

pub(crate) fn validate_finite_params(params: &AdjustParams) -> Result<()> {
    params.validate_skin_texture()?;
    anyhow::ensure!([params.skin_temperature, params.skin_tint, params.body_slim, params.long_legs,
        params.distortion, params.chromatic_aberration, params.keystone_v, params.keystone_h]
        .iter().all(|value| value.is_finite() && (-100.0..=100.0).contains(value)),
        "signed skin, body reshape, and lens geometry controls must be finite within -100..100");
    anyhow::ensure!([params.silkworm, params.fade, params.soft_glow, params.portrait_blur, params.color_dispersion, params.radial_blur]
        .iter().all(|value| value.is_finite() && (0.0..=100.0).contains(value)),
        "silkworm and optical/film effect controls must be finite within 0..100");
    anyhow::ensure!([params.teeth_brightness, params.teeth_desaturation]
        .iter().all(|value| (0.0..=100.0).contains(value)), "invalid teeth color settings");
    anyhow::ensure!((0.0..=5.0).contains(&params.hdr_max_ev) && [params.sdr_brightness,params.sdr_contrast,params.sdr_highlights,
        params.sdr_shadows,params.sdr_whites,params.sdr_clarity].iter().all(|v|(-100.0..=100.0).contains(v)),"invalid HDR/SDR rendition settings");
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
    let mut value = serde_json::to_value(params).context("serialize typed Halide parameters")?;
    if let Some(object)=value.as_object_mut() {
        object.remove("hdrEnabled");
    }
    // Crop has a typed enum and booleans; its finite values and ranges are
    // validated explicitly in new()/with_crop_source(), not as scalar controls.
    if let Some(fields) = value.as_object_mut() {
        fields.remove("crop");
    }
    fn finite(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Bool(_) => true,
            serde_json::Value::Number(number) => number.as_f64().is_some_and(f64::is_finite),
            serde_json::Value::Array(values) => values.iter().all(finite),
            serde_json::Value::Object(values) => values.values().all(finite),
            _ => false,
        }
    }
    if !finite(&value) {
        bail!("typed Halide parameters contain a non-finite or unexpected value");
    }
    Ok(())
}
