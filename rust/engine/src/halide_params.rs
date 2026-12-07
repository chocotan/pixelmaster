use crate::{AdjustParams, LOCAL_ADJUSTMENT_RECORDS};
use anyhow::{bail, Context, Result};
use pm_render_contract::{
    MappingDescriptor, RenderParameterBlock, SidecarKind, SidecarRevisions, MAX_RENDER_SIDECARS,
};

pub use pm_render_contract::render_parameter_index as indices;

pub const HALIDE_PARAMETER_SCHEMA_REVISION: u64 = 18;

// 1605..1609 already belong to body skin / eyes / teeth; preserve their owner.
pub const BW_ENABLED: usize = 1610;
pub const BW_MIX_BASE: usize = 1611;
pub const COLOR_GRADING_BASE: usize = 1619;
pub const COLOR_GRADING_ENABLED: usize = 1631;
pub const GRADING_BLENDING: usize = 1632;
pub const GRADING_BALANCE: usize = 1633;
pub const VIGNETTE_STYLE: usize = 1715;
pub const VIGNETTE_FEATHER: usize = 1716;
pub const VIGNETTE_ROUNDNESS: usize = 1717;
pub const VIGNETTE_HIGHLIGHTS: usize = 1718;
pub const GRAIN_ROUGHNESS: usize = 1719;
pub const PARAMETRIC_REGIONS: usize = indices::PARAMETRIC_REGIONS;
pub const PARAMETRIC_SPLITS: usize = indices::PARAMETRIC_SPLITS;
pub const NOISE_DETAIL_BASE: usize = indices::NOISE_DETAIL_BASE;

/// Luminance-preserving linear-RGB white-balance gains calibrated to match
/// PixCake / Lightroom / Turing temperature (-100..100) and tint (-100..100) strength
/// without negative-channel clipping at extreme corners.
pub fn wb_linear_gains(temperature: f32, tint: f32) -> [f32; 3] {
    let t = (temperature / 100.0).clamp(-1.0, 1.0);
    let g = (tint / 100.0).clamp(-1.0, 1.0);
    let rr = (0.62 * t + 0.30 * g).exp();
    let gr = (0.04 * t - 0.34 * g).exp();
    let br = (-0.88 * t + 0.28 * g).exp();
    let norm = 1.0 / (0.2126 * rr + 0.7152 * gr + 0.0722 * br);
    [rr * norm, gr * norm, br * norm]
}

// LightCraft wheel() (MIT, b70ae174): resolve HSV -> OkLCh hue once per render,
// using the same composed sRGB matrices as the Halide color stage.
pub fn grading_wheel([hue, sat, lum]: [f32; 3]) -> [f32; 3] {
    let h = hue.rem_euclid(360.0) / 60.0;
    let x = 1.0 - (h.rem_euclid(2.0) - 1.0).abs();
    let rgb = match h as u32 {
        0 => [1.0, x, 0.0],
        1 => [x, 1.0, 0.0],
        2 => [0.0, 1.0, x],
        3 => [0.0, x, 1.0],
        4 => [x, 0.0, 1.0],
        _ => [1.0, 0.0, x],
    }
    .map(|v: f32| {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    });
    let [r, g, b] = rgb;
    let l = (0.4121764600 * r + 0.5362739563 * g + 0.05144037306 * b).cbrt();
    let m = (0.2119092047 * r + 0.6807178855 * g + 0.1073998436 * b).cbrt();
    let s = (0.08834481239 * r + 0.2818539739 * g + 0.6302809119 * b).cbrt();
    let angle = (0.02590403706 * l + 0.7827717662 * m - 0.8086757660 * s)
        .atan2(1.977998495 * l - 2.428592205 * m + 0.4505937099 * s);
    let strength = sat.clamp(0.0, 100.0) / 100.0 * 0.09;
    [
        strength * angle.cos(),
        strength * angle.sin(),
        lum.clamp(-100.0, 100.0) / 100.0 * 0.12,
    ]
}

#[derive(Clone, Copy, Debug)]
pub struct HalideSidecarDescriptor {
    pub kind: SidecarKind,
    pub mapping: MappingDescriptor,
}

#[derive(Clone, Copy, Debug)]
pub struct HalideParameterSnapshot {
    pub schema_revision: u64,
    pub params_revision: u64,
    pub params: AdjustParams,
    crop_affine: Option<[f32; 6]>,
    export_hdr:bool,
    sidecars: [Option<HalideSidecarDescriptor>; MAX_RENDER_SIDECARS],
}

impl HalideParameterSnapshot {
    pub fn new<I>(params_revision: u64, params: AdjustParams, sidecars: I) -> Result<Self>
    where
        I: IntoIterator<Item = (SidecarKind, MappingDescriptor)>,
    {
        if params_revision == 0 {
            bail!("Halide parameter revision must be non-zero");
        }
        validate_finite_params(&params)?;
        anyhow::ensure!(params.parametric_regions.iter().all(|v| v.is_finite() && (-100.0..=100.0).contains(v)),"parameter curve regions must be finite within -100..100");
        let [a,b,c]=params.parametric_splits;
        anyhow::ensure!([a,b,c].iter().all(|v| v.is_finite()) && a>=10.0 && c<=90.0 && a<b && b<c,
            "parameter curve split points must be ordered within 10..90");
        anyhow::ensure!([params.noise_reduction_detail,params.noise_reduction_contrast,params.color_noise_detail,
            params.color_noise_smoothness,params.sharpen_masking].iter().all(|v| v.is_finite() && (0.0..=100.0).contains(v)),
            "noise detail and sharpening masking must be finite within 0..100");
        anyhow::ensure!(params.ai_denoise_amount.is_finite() && (0.0..=100.0).contains(&params.ai_denoise_amount),"AI denoise amount must be within 0..100");
        if local_record_count(&params) > indices::LOCAL_ADJUSTMENT_MAX_RECORDS {
            bail!(
                "at most {} non-zero local adjustment masks are supported",
                indices::LOCAL_ADJUSTMENT_MAX_RECORDS
            );
        }

        let mut slots: [Option<HalideSidecarDescriptor>; MAX_RENDER_SIDECARS] =
            [None; MAX_RENDER_SIDECARS];
        let mut source_id = None;
        for (count, (kind, mapping)) in sidecars.into_iter().enumerate() {
            if count >= slots.len() {
                bail!("Halide parameter sidecar capacity exceeded");
            }
            if !kind.is_render_sidecar() {
                bail!("{kind:?} is not a persistent render sidecar");
            }
            kind.validate_capacity(mapping)?;
            if slots[..count]
                .iter()
                .flatten()
                .any(|slot| slot.kind == kind)
            {
                bail!("duplicate {kind:?} sidecar descriptor");
            }
            if source_id.is_some_and(|current| current != mapping.source_id) {
                bail!("Halide parameter sidecars belong to different sources");
            }
            source_id = Some(mapping.source_id);
            slots[count] = Some(HalideSidecarDescriptor { kind, mapping });
        }

        Ok(Self {
            schema_revision: HALIDE_PARAMETER_SCHEMA_REVISION,
            params_revision,
            params,
            crop_affine: None,
            export_hdr:false,
            sidecars: slots,
        })
    }

    pub fn with_crop_source(mut self, width: u32, height: u32) -> Result<Self> {
        let frame = self
            .params
            .crop
            .frame(crate::crop::SourceSize { width, height })
            .map_err(anyhow::Error::msg)?;
        if self.params.crop != crate::crop::CropSettings::default() {
            self.crop_affine = Some(frame.halide_affine());
        }
        Ok(self)
    }

    pub fn with_hdr_export(mut self)->Result<Self> {
        anyhow::ensure!(self.params.hdr_enabled,"HDR export requires HDR enabled");self.export_hdr=true;Ok(self)
    }
    pub fn sidecar_count(&self) -> usize {
        self.sidecars.iter().flatten().count()
    }

    pub fn sidecars(&self) -> impl Iterator<Item = HalideSidecarDescriptor> + '_ {
        self.sidecars.iter().flatten().copied()
    }

    pub fn sidecar_revisions(&self) -> SidecarRevisions {
        let mut revisions = SidecarRevisions::default();
        for sidecar in self.sidecars() {
            let revision = sidecar.mapping.revision;
            match sidecar.kind {
                SidecarKind::Geometry => revisions.geometry = revision,
                SidecarKind::FaceMask => revisions.face_mask = revision,
                SidecarKind::SubjectMask => revisions.subject_mask = revision,
                SidecarKind::BodyMask => revisions.body_mask = revision,
                SidecarKind::LocalTone => revisions.local_tone = revision,
                SidecarKind::LocalCurve => revisions.local_curve = revision,
                SidecarKind::LocalHsl => revisions.local_hsl = revision,
                SidecarKind::CustomMask => revisions.custom_mask = revision,
                SidecarKind::Curve => revisions.curve = revision,
                SidecarKind::ColorEditor => revisions.color_editor = revision,
                SidecarKind::Inpaint => revisions.inpaint = revision,
                _ => unreachable!("non-render sidecar passed validation"),
            }
        }
        revisions
    }

    pub fn render_parameters(&self) -> RenderParameterBlock {
        use indices as index;
        let effective_params = crate::profiles::effective(&self.params);
        let params = &effective_params;
        let mut block = RenderParameterBlock::default();
        if let Some(affine) = self.crop_affine {
            block.set(crate::crop::CROP_ACTIVE, 1.0);
            for (offset, value) in affine.into_iter().enumerate() {
                block.set(crate::crop::CROP_AFFINE + offset, value);
            }
        }
        let wb_temp = if params.kelvin > 0.0 {
            0.0
        } else {
            params.temperature
        };
        let wb_tint = params.tint;
        let wb_override_active = wb_temp.abs() > 1e-5 || wb_tint.abs() > 1e-5;
        for (slot, value) in [
            params.exposure,
            params.contrast,
            params.highlights,
            params.shadows,
            params.whites,
            params.blacks,
            params.kelvin,
            if wb_override_active && params.kelvin <= 0.0 {
                0.0
            } else {
                params.temperature
            },
            if wb_override_active { 0.0 } else { params.tint },
            params.levels_in_black,
            params.levels_in_white,
            params.levels_gamma,
            params.levels_out_black,
            params.levels_out_white,
            params.brightness,
            params.saturation,
            params.vibrance,
            params.apply_curve,
            params.lt_mask,
            params.lt_exposure,
            params.lt_contrast,
            params.lt_highlights,
            params.lt_shadows,
            params.lt_whites,
            params.lt_blacks,
            params.lt_brightness,
            params.lt_vibrance,
            params.lt_saturation,
        ]
        .into_iter()
        .enumerate()
        {
            block.set(slot, value);
        }
        for (offset, value) in [
            params.calib_rh,
            params.calib_rs,
            params.calib_gh,
            params.calib_gs,
            params.calib_bh,
            params.calib_bs,
        ]
        .into_iter()
        .enumerate()
        {
            block.set(index::CALIBRATION_BASE + offset, value);
        }
        for (sector, values) in params.hsl.iter().enumerate() {
            for (component, value) in values.iter().copied().enumerate() {
                block.set(index::HSL_BASE + sector * 3 + component, value);
            }
        }
        let (calibration, calibration_enabled) = crate::calibration_matrix(params);
        if wb_override_active {
            let wb_mat = crate::pixcake_wb_tables::pixcake_wb_matrix(wb_temp, wb_tint);
            for (offset, value) in wb_mat.into_iter().enumerate() {
                block.set(index::PIXCAKE_WB_MATRIX_BASE + offset, value);
            }
            block.set(index::PIXCAKE_WB_ENABLED, 1.0);
        }
        for (row, values) in calibration.iter().enumerate() {
            for (column, value) in values.iter().copied().enumerate() {
                block.set(index::CALIBRATION_MATRIX_BASE + row * 3 + column, value);
            }
        }
        block.set(index::CALIBRATION_MATRIX_ENABLED, calibration_enabled);
        block.set(BW_ENABLED, if params.bw_enabled > 0.5 { 1.0 } else { 0.0 });
        for (i, value) in params.bw_mix.into_iter().enumerate() {
            block.set(BW_MIX_BASE + i, value.clamp(-100.0, 100.0) / 100.0);
        }
        let mut grading_active = false;
        for (i, wheel) in params.color_grading.into_iter().enumerate() {
            for (j, value) in grading_wheel(wheel).into_iter().enumerate() {
                block.set(COLOR_GRADING_BASE + i * 3 + j, value);
                grading_active |= value != 0.0;
            }
        }
        block.set(
            COLOR_GRADING_ENABLED,
            if grading_active { 1.0 } else { 0.0 },
        );
        block.set(
            GRADING_BLENDING,
            params.grading_blending.clamp(0.0, 100.0) / 100.0,
        );
        block.set(
            GRADING_BALANCE,
            params.grading_balance.clamp(-100.0, 100.0) / 100.0,
        );
        for (index, value) in [
            (VIGNETTE_STYLE, params.vignette_style),
            (VIGNETTE_FEATHER, params.vignette_feather / 100.0),
            (VIGNETTE_ROUNDNESS, params.vignette_roundness / 100.0),
            (VIGNETTE_HIGHLIGHTS, params.vignette_highlights / 100.0),
            (GRAIN_ROUGHNESS, params.grain_roughness / 100.0),
        ] {
            block.set(index, value);
        }
        for (index,value) in params.parametric_regions.into_iter().enumerate() { block.set(PARAMETRIC_REGIONS+index,value); }
        for (index,value) in params.parametric_splits.into_iter().enumerate() { block.set(PARAMETRIC_SPLITS+index,value/100.0); }
        for (index,value) in [params.noise_reduction_detail,params.noise_reduction_contrast,params.color_noise_detail,
            params.color_noise_smoothness,params.sharpen_masking].into_iter().enumerate() { block.set(NOISE_DETAIL_BASE+index,value); }
        block.set(1732,params.ai_denoise_amount/100.0);
        block.set(indices::HDR_ENABLED,if params.hdr_enabled {1.0} else {0.0});
        block.set(indices::HDR_MAX_EV,params.hdr_max_ev);
        block.set(indices::EXPORT_HDR,if self.export_hdr {1.0} else {0.0});
        for (i,value) in [params.sdr_brightness,params.sdr_contrast,params.sdr_highlights,params.sdr_shadows,params.sdr_whites,params.sdr_clarity].into_iter().enumerate() {
            block.set(indices::SDR_RENDITION_BASE+i,value);
        }
        let active_points = params
            .point_colors
            .into_iter()
            .take(params.point_count as usize)
            .filter(|point| !point.is_neutral())
            .collect::<Vec<_>>();
        block.set(crate::point_color::POINT_COUNT, active_points.len() as f32);
        for (i, point) in active_points.into_iter().enumerate() {
            for (j, value) in point.words().into_iter().enumerate() {
                block.set(
                    crate::point_color::POINT_BASE + i * crate::point_color::POINT_WORDS + j,
                    value,
                );
            }
        }
        for (offset, value) in [
            params.texture,
            params.clarity,
            params.dehaze,
            params.sharpen,
            params.noise_reduction,
            params.sharpen_radius,
            params.sharpen_detail,
            params.color_noise,
            params.lt_texture,
            params.lt_clarity,
            params.lt_dehaze,
        ]
        .into_iter()
        .enumerate()
        {
            block.set(index::TEXTURE + offset, value);
        }
        for (slot, value) in [
            (index::SKIN_SMOOTH, params.skin_smooth),
            (index::BLEMISH, params.blemish),
            (index::KEEP_TEXTURE, params.keep_texture),
            (index::NEUTRAL_GRAY_STEREOSCOPIC, params.neutral_gray_stereoscopic),
            (index::DEOIL, params.deoil),
            (index::SKIN_TEXTURE, params.skin_texture),
            (index::SKIN_GLOW, params.skin_glow),
            (index::SKIN_WHITEN, params.skin_whiten),
            (index::SKIN_RUDDY, params.skin_ruddy),
            (index::SKIN_TEMPERATURE, params.skin_temperature),
            (index::SKIN_TINT, params.skin_tint),
            (index::FACE_BRIGHT, params.face_bright),
            (index::FACE_SKIN_UNIFORM, params.face_skin_uniform),
            (index::BODY_SKIN_UNIFORM, params.body_skin_uniform),
            (index::DARK_CIRCLE, params.dark_circle),
            (index::TEETH_WHITE, params.teeth_white),
            (index::TEETH_BRIGHTNESS, params.teeth_brightness),
            (index::TEETH_DESATURATION, params.teeth_desaturation),
            (index::EYE_BRIGHT, params.eye_bright),
            (index::EYE_RED, params.eye_red),
            (index::SILKWORM, params.silkworm),
            (index::BODY_SLIM, params.body_slim),
            (
                index::LONG_LEGS,
                // Keep thigh/calf vertical stretching strictly in pose-driven `DenseWarpField`
                // (`body.rs`) instead of double-stacking onto global vertical stretch.
                (params.long_legs + params.body_height * 0.65).clamp(-100.0, 100.0),
            ),
            (index::FADE, params.fade),
            (index::SOFT_GLOW, params.soft_glow),
            (index::PORTRAIT_BLUR, params.portrait_blur),
            (index::COLOR_DISPERSION, params.color_dispersion),
            (index::RADIAL_BLUR, params.radial_blur),
            (index::DISTORTION, params.distortion),
            (index::CHROMATIC_ABERRATION, params.chromatic_aberration),
            (index::KEYSTONE_V, params.keystone_v),
            (index::KEYSTONE_H, params.keystone_h),
            (index::SKIN_CLARITY, params.skin_clarity),
            (index::SKIN_TRANSLUCENCY, params.skin_translucency),
            (index::SKIN_TONE_PRESET, params.skin_tone_preset),
            (index::SKIN_TONE_PRESET_AMOUNT, params.skin_tone_preset_amount),
            (index::FACE_HL_SMOOTH, params.face_hl_smooth),
            (index::FACE_HL_HIGH, params.face_hl_high),
            (index::FACE_HL_LOW, params.face_hl_low),
            (index::FACE_MOISTURIZE, params.face_moisturize),
            (index::BODY_MOISTURIZE, params.body_moisturize),
            (index::STEREO_HIGHLIGHT, params.stereo_highlight),
            (index::STEREO_SHADOW, params.stereo_shadow),
            (index::BROW_ENHANCE, params.brow_enhance),
            (index::EYE_MAKEUP_ENHANCE, params.eye_makeup_enhance),
            (index::EYE_MAKEUP_SAT, params.eye_makeup_sat),
            (index::EYE_MAKEUP_LUMA, params.eye_makeup_luma),
            (index::EYE_MAKEUP_STEREO, params.eye_makeup_stereo),
            (index::LIP_ENHANCE, params.lip_enhance),
            (index::LIP_SAT, params.lip_sat),
            (index::LIP_LUMA, params.lip_luma),
            (index::LIP_STEREO, params.lip_stereo),
            (index::EYE_BRIGHT_WHITE, params.eye_bright_white),
            (index::EYE_BRIGHT_HIGHLIGHT, params.eye_bright_highlight),
            (index::EYE_BRIGHT_PUPIL, params.eye_bright_pupil),
            (index::BODY_HL_SMOOTH, params.retouch_body_hlsmooth),
            (index::BODY_HL_HIGH, params.body_hl_high),
            (index::BODY_HL_LOW, params.body_hl_low),
        ] {
            block.set(slot, value);
        }
        for (offset, value) in [
            params.grain_amount,
            params.grain_size,
            params.vignette,
            params.vignette_mid,
        ]
        .into_iter()
        .enumerate()
        {
            block.set(index::GRAIN_AMOUNT + offset, value);
        }
        block.set(index::LOCAL_SEMANTIC, params.lt_semantic);
        let mut record = 0usize;
        for (slot, values) in params
            .lt_adjustment_bank
            .chunks_exact(index::LOCAL_ADJUSTMENT_VALUE_COUNT)
            .enumerate()
            .filter(|(slot, _)| record_active(params, *slot))
        {
            pack_local_record(&mut block, record, slot, values);
            record += 1;
        }
        if let Some(slot) = local_scalar_slot(params) {
            let base = slot * index::LOCAL_ADJUSTMENT_VALUE_COUNT;
            if params.lt_adjustment_bank[base..base + index::LOCAL_ADJUSTMENT_VALUE_COUNT]
                .iter()
                .all(|value| value.abs() <= f32::EPSILON)
            {
                let values = local_scalar_values(params);
                if values.iter().any(|value| value.abs() > f32::EPSILON) {
                    pack_local_record(&mut block, record, slot, &values);
                }
            }
        }
        block.set(
            index::LOCAL_ADJUSTMENT_COUNT,
            local_record_count(params) as f32,
        );
        block
    }
}

fn local_scalar_values(params: &AdjustParams) -> [f32; 12] {
    [
        params.lt_exposure,
        params.lt_contrast,
        params.lt_brightness,
        params.lt_highlights,
        params.lt_shadows,
        params.lt_whites,
        params.lt_blacks,
        params.lt_texture,
        params.lt_clarity,
        params.lt_dehaze,
        params.lt_vibrance,
        params.lt_saturation,
    ]
}

fn local_scalar_slot(params: &AdjustParams) -> Option<usize> {
    let mask = params.lt_mask.round() as i32;
    let semantic = params.lt_semantic.round() as i32;
    (mask >= 1 && mask <= 6 && semantic >= 0)
        .then(|| pm_render_contract::local_adjustment_record(mask as u8, semantic as u8))
        .flatten()
}

fn record_active(params: &AdjustParams, slot: usize) -> bool {
    let base = slot * indices::LOCAL_ADJUSTMENT_VALUE_COUNT;
    params.lt_adjustment_bank[base..base + indices::LOCAL_ADJUSTMENT_VALUE_COUNT]
        .iter()
        .any(|value| value.abs() > f32::EPSILON)
        || params.lt_hsl_bank[slot * 24..(slot + 1) * 24]
            .iter()
            .any(|value| value.abs() > f32::EPSILON)
        || params.lt_curve_active[slot] != 0
}

fn local_record_count(params: &AdjustParams) -> usize {
    let dense = (0..LOCAL_ADJUSTMENT_RECORDS)
        .filter(|&slot| record_active(params, slot))
        .count();
    let scalar = local_scalar_slot(params).is_some_and(|slot| {
        let base = slot * indices::LOCAL_ADJUSTMENT_VALUE_COUNT;
        params.lt_adjustment_bank[base..base + indices::LOCAL_ADJUSTMENT_VALUE_COUNT]
            .iter()
            .all(|value| value.abs() <= f32::EPSILON)
            && local_scalar_values(params)
                .iter()
                .any(|value| value.abs() > f32::EPSILON)
    });
    dense + usize::from(scalar)
}

fn pack_local_record(block: &mut RenderParameterBlock, record: usize, slot: usize, values: &[f32]) {
    let base = indices::LOCAL_ADJUSTMENT_BANK + record * indices::LOCAL_ADJUSTMENT_RECORD_VALUES;
    let (mask, semantic) = pm_render_contract::local_adjustment_address(slot)
        .expect("local record slot is within the canonical mapping");
    block.set(base, f32::from(mask) * 32.0 + f32::from(semantic));
    for (control, value) in values.iter().copied().enumerate() {
        block.set(base + 1 + control, value);
    }
}

pub(crate) fn validate_finite_params(params: &AdjustParams) -> Result<()> {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skin_color_defaults_signed_values_and_packing_are_compatible() {
        let legacy: AdjustParams = serde_json::from_str(r#"{"skinWhiten":55,"futurePortraitField":42}"#).unwrap();
        assert_eq!((legacy.skin_temperature, legacy.skin_tint), (0.0, 0.0));
        let default_block = HalideParameterSnapshot::new(1, legacy, []).unwrap().render_parameters();
        assert_eq!(default_block.get(indices::SKIN_TEMPERATURE).to_bits(), 0.0f32.to_bits());
        assert_eq!(default_block.get(indices::SKIN_TINT).to_bits(), 0.0f32.to_bits());
        for (temperature, tint) in [(-100.0, 100.0), (100.0, -100.0), (-37.5, 18.25)] {
            let params: AdjustParams = serde_json::from_value(serde_json::json!({
                "skinTemperature": temperature, "skinTint": tint
            })).unwrap();
            let json = serde_json::to_value(params).unwrap();
            assert_eq!(json["skinTemperature"], temperature);
            assert_eq!(json["skinTint"], tint);
            let block = HalideParameterSnapshot::new(1, params, []).unwrap().render_parameters();
            assert_eq!(block.get(indices::SKIN_TEMPERATURE), temperature);
            assert_eq!(block.get(indices::SKIN_TINT), tint);
            assert_eq!(block.get(indices::TEETH_BRIGHTNESS), 70.0);
            assert_eq!(block.get(indices::TEETH_DESATURATION), 70.0);
            assert_eq!(block.get(indices::NEUTRAL_GRAY_STEREOSCOPIC), 0.0);
            assert_eq!(block.as_flat_vec().len(), 1920);
            block.validate().unwrap();
        }
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -100.01, 100.01] {
            assert!(HalideParameterSnapshot::new(1, AdjustParams { skin_temperature: value, ..Default::default() }, []).is_err());
            assert!(HalideParameterSnapshot::new(1, AdjustParams { skin_tint: value, ..Default::default() }, []).is_err());
        }
    }

    #[test]
    fn skin_color_project_snapshots_and_general_presets_preserve_photo_state() {
        let mut project: crate::project::Project = serde_json::from_value(serde_json::json!({
            "version": 1, "current": 1, "photos": [
                {"path": "legacy.jpg", "params": {"futurePortrait": {"enabled": true}}},
                {"path": "signed.jpg", "params": {"skinTemperature": -65, "skinTint": -23,
                    "futurePortrait": {"strength": 7}}, "futurePhoto": [1, 2]}
            ]
        })).unwrap();
        assert_eq!((project.photos[0].params.skin_temperature, project.photos[0].params.skin_tint), (0.0, 0.0));
        let photo = &mut project.photos[1];
        let snapshot = photo.editor_snapshot();
        photo.params.skin_temperature = 100.0;
        photo.params.skin_tint = 100.0;
        photo.restore_snapshot(&snapshot);
        let preset = crate::presets::EditPreset::capture("skin excluded".into(), photo.params, photo.curves.clone()).unwrap();
        assert!(!preset.adjustments.contains_key("skinTemperature"));
        assert!(!preset.adjustments.contains_key("skinTint"));
        let (applied, _) = preset.apply(photo.params).unwrap();
        assert_eq!((applied.skin_temperature, applied.skin_tint), (-65.0, -23.0));
        let saved = serde_json::to_value(&project).unwrap();
        assert_eq!(saved["current"], 1);
        assert_eq!(saved["photos"][0]["params"]["futurePortrait"]["enabled"], true);
        assert_eq!(saved["photos"][1]["params"]["futurePortrait"]["strength"], 7);
        assert_eq!(saved["photos"][1]["futurePhoto"], serde_json::json!([1, 2]));
        let restored: crate::project::Project = serde_json::from_value(saved).unwrap();
        assert_eq!((restored.photos[1].params.skin_temperature, restored.photos[1].params.skin_tint), (-65.0, -23.0));
    }

    #[test]
    fn teeth_children_keep_legacy_defaults_and_pack_independently() {
        let old: AdjustParams = serde_json::from_str(r#"{"teethWhite":55}"#).unwrap();
        assert_eq!((old.teeth_brightness, old.teeth_desaturation), (70.0, 70.0));
        let params: AdjustParams = serde_json::from_str(r#"{"teethBrightness":0,"teethDesaturation":83}"#).unwrap();
        let block = HalideParameterSnapshot::new(1, params, []).unwrap().render_parameters();
        assert_eq!(block.get(indices::TEETH_BRIGHTNESS), 0.0);
        assert_eq!(block.get(indices::TEETH_DESATURATION), 83.0);
        assert_eq!(block.get(indices::TEETH_WHITE), 0.0);
        assert_eq!(block.get(indices::NEUTRAL_GRAY_STEREOSCOPIC), 0.0);
        for value in [f32::NAN, f32::INFINITY, -1.0, 101.0] {
            assert!(HalideParameterSnapshot::new(1, AdjustParams { teeth_brightness: value, ..Default::default() }, []).is_err());
            assert!(HalideParameterSnapshot::new(1, AdjustParams { teeth_desaturation: value, ..Default::default() }, []).is_err());
        }
    }

    #[test]
    fn packs_every_cosmetic_without_overlapping_local_records() {
        let params = AdjustParams {
            keep_texture: 11.0,
            neutral_gray_stereoscopic: 23.0,
            deoil: 12.0,
            skin_texture: 13.0,
            skin_whiten: 14.0,
            skin_ruddy: 15.0,
            face_bright: 16.0,
            face_skin_uniform: 17.0,
            body_skin_uniform: 18.0,
            dark_circle: 19.0,
            teeth_white: 20.0,
            eye_bright: 21.0,
            eye_red: 22.0,
            ..AdjustParams::default()
        };
        let block = HalideParameterSnapshot::new(1, params, [])
            .unwrap()
            .render_parameters();
        for (slot, value) in [
            (indices::KEEP_TEXTURE, 11.0),
            (indices::NEUTRAL_GRAY_STEREOSCOPIC, 23.0),
            (indices::DEOIL, 12.0),
            // skin_smooth is 0 here, so skin_texture passes through unchanged.
            (indices::SKIN_TEXTURE, 13.0),
            (indices::SKIN_WHITEN, 14.0),
            (indices::SKIN_RUDDY, 15.0),
            (indices::FACE_BRIGHT, 16.0),
            (indices::FACE_SKIN_UNIFORM, 17.0),
            (indices::BODY_SKIN_UNIFORM, 18.0),
            (indices::DARK_CIRCLE, 19.0),
            (indices::TEETH_WHITE, 20.0),
            (indices::EYE_BRIGHT, 21.0),
            (indices::EYE_RED, 22.0),
        ] {
            assert_eq!(block.get(slot), value);
        }
        assert_eq!(
            indices::BODY_SKIN_UNIFORM,
            indices::LOCAL_ADJUSTMENT_BANK
                + indices::LOCAL_ADJUSTMENT_MAX_RECORDS * indices::LOCAL_ADJUSTMENT_RECORD_VALUES
        );
    }

    #[test]
    fn reports_all_extended_local_sidecar_revisions() {
        use pm_render_contract::{
            ElementType, MappingRole, LOCAL_ADJUSTMENT_RECORDS, LOCAL_CURVE_SAMPLES,
        };
        let descriptors = [
            (
                SidecarKind::LocalCurve,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    LOCAL_CURVE_SAMPLES as u32,
                    LOCAL_ADJUSTMENT_RECORDS as u32,
                    4,
                    7,
                    11,
                )
                .unwrap(),
            ),
            (
                SidecarKind::LocalHsl,
                MappingDescriptor::tight(
                    MappingRole::Sidecar,
                    ElementType::F32,
                    24,
                    LOCAL_ADJUSTMENT_RECORDS as u32,
                    1,
                    7,
                    12,
                )
                .unwrap(),
            ),
            (
                SidecarKind::CustomMask,
                MappingDescriptor::tight(MappingRole::Sidecar, ElementType::U8, 8, 8, 8, 7, 13)
                    .unwrap(),
            ),
        ];
        let revisions = HalideParameterSnapshot::new(1, AdjustParams::default(), descriptors)
            .unwrap()
            .sidecar_revisions();
        assert_eq!(revisions.local_curve, 11);
        assert_eq!(revisions.local_hsl, 12);
        assert_eq!(revisions.custom_mask, 13);
    }

    #[test]
    fn packs_all_local_controls_as_runtime_records() {
        let mut params = AdjustParams::default();
        params.lt_adjustment_bank[4] = 80.0; // slot 0 shadows
        let second = 5 * indices::LOCAL_ADJUSTMENT_VALUE_COUNT;
        params.lt_adjustment_bank[second] = 1.25; // slot 5 exposure
        let block = HalideParameterSnapshot::new(1, params, [])
            .unwrap()
            .render_parameters();
        assert_eq!(block.get(indices::LOCAL_ADJUSTMENT_COUNT), 2.0);
        assert_eq!(block.get(indices::LOCAL_ADJUSTMENT_BANK), 32.0);
        assert_eq!(block.get(indices::LOCAL_ADJUSTMENT_BANK + 1 + 4), 80.0);
        let record = indices::LOCAL_ADJUSTMENT_BANK + indices::LOCAL_ADJUSTMENT_RECORD_VALUES;
        assert_eq!(block.get(record), 37.0);
        assert_eq!(block.get(record + 1), 1.25);
    }

    #[test]
    fn rejects_non_finite_public_parameter() {
        let params = AdjustParams {
            exposure: f32::NAN,
            ..AdjustParams::default()
        };
        assert!(HalideParameterSnapshot::new(1, params, []).is_err());
    }
}
