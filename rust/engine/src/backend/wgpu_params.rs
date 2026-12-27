//! Typed Phase-1 adapter. Source statistics and persistent sidecars are attached by RenderGraph.
use crate::{AdjustParams, AsShotWb, DecodedImage, SourceEncoding};
use anyhow::{ensure, Result};
use pm_gpu_engine::uniforms::{
    denoise::DenoiseParams, geometry::GeometryParams, tone::ToneParams, RenderParams,
};

#[cfg(test)]
#[path = "wgpu_params_boundary_tests.rs"]
mod boundary_tests;
#[path = "wgpu_pack_color.rs"]
mod color;
#[path = "wgpu_fields.rs"]
pub(crate) mod fields;
#[path = "wgpu_pack_portrait.rs"]
pub(crate) mod portrait;
#[cfg(test)]
#[path = "wgpu_params_tests.rs"]
mod tests;

#[derive(Clone, Copy, Debug)]
pub(crate) struct GpuSourceInfo {
    pub width: u32,
    pub height: u32,
    pub encoding: SourceEncoding,
    pub as_shot_wb: Option<AsShotWb>,
    pub exposure_bias: f32,
}
impl GpuSourceInfo {
    pub(crate) fn validate(self) -> Result<()> {
        ensure!(
            self.width > 0 && self.height > 0,
            "wgpu source dimensions must be nonzero"
        );
        ensure!(
            self.exposure_bias.is_finite(),
            "wgpu source exposure bias must be finite"
        );
        pm_render_contract::SourceMetadata {
            as_shot_kelvin: self.as_shot_wb.map(|wb| wb.kelvin),
            as_shot_tint: self.as_shot_wb.map(|wb| wb.tint),
            exposure_bias: Some(self.exposure_bias),
        }
        .validate()
        .map_err(anyhow::Error::msg)
    }
}
impl From<&DecodedImage> for GpuSourceInfo {
    fn from(source: &DecodedImage) -> Self {
        Self {
            width: source.width,
            height: source.height,
            encoding: source.encoding,
            as_shot_wb: source.as_shot_wb,
            exposure_bias: source.exif.exposure_bias,
        }
    }
}

/// Controls consumed by aux_local_controls, in canonical mask/semantic order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LocalToneRecord {
    pub mask: u8,
    pub semantic: u8,
    pub values: [f32; crate::LOCAL_ADJUSTMENT_VALUES],
}

/// Equivalent to Halide's dense records followed by a non-overriding legacy record.
/// Mask uploads and field generation are owned by the renderer; hash these records
/// with the mask revisions, not only the four pointwise uniforms.
pub(crate) fn local_records(params: &AdjustParams) -> Result<Vec<LocalToneRecord>> {
    const N: usize = crate::LOCAL_ADJUSTMENT_VALUES;
    let values = [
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
        0.0,
        0.0,
    ];
    ensure!(
        params
            .lt_adjustment_bank
            .iter()
            .chain(values.iter())
            .chain(params.lt_hsl_bank.iter())
            .chain([&params.lt_mask, &params.lt_semantic])
            .all(|v| v.is_finite()),
        "wgpu local controls must be finite"
    );
    let mut records = Vec::new();
    for (slot, values) in params.lt_adjustment_bank.chunks_exact(N).enumerate() {
        if values.iter().any(|v| v.abs() > f32::EPSILON)
            || params.lt_hsl_bank[slot * 24..(slot + 1) * 24]
                .iter()
                .any(|v| v.abs() > f32::EPSILON)
            || params.lt_curve_active[slot] != 0
        {
            let (mask, semantic) = pm_render_contract::local_adjustment_address(slot)
                .expect("canonical local bank extent");
            records.push(LocalToneRecord {
                mask,
                semantic,
                values: values.try_into().unwrap(),
            });
        }
    }
    let mask = params.lt_mask.round() as i32;
    let semantic = params.lt_semantic.round() as i32;
    if (1..=6).contains(&mask) && (0..17).contains(&semantic) {
        if let Some(slot) = pm_render_contract::local_adjustment_record(mask as u8, semantic as u8)
        {
            if params.lt_adjustment_bank[slot * N..slot * N + N]
                .iter()
                .all(|v| v.abs() <= f32::EPSILON)
                && values.iter().any(|v| v.abs() > f32::EPSILON)
            {
                records.push(LocalToneRecord {
                    mask: mask as u8,
                    semantic: semantic as u8,
                    values,
                });
            }
        }
    }
    ensure!(
        records.len() <= pm_render_contract::LOCAL_ADJUSTMENT_RECORDS,
        "wgpu supports at most {} local adjustment records",
        pm_render_contract::LOCAL_ADJUSTMENT_RECORDS
    );
    Ok(records)
}

pub(crate) fn repair_strength(params: &AdjustParams) -> Result<f32> {
    ensure!(params.blemish.is_finite() && (-100.0..=100.0).contains(&params.blemish), "invalid blemish repair strength");
    Ok(params.blemish.max(0.0))
}

pub(crate) fn local_color_sidecars(
    params: &AdjustParams,
) -> Result<pm_gpu_engine::uniforms::local_color::LocalColorSidecars> {
    let sidecars = pm_gpu_engine::uniforms::local_color::LocalColorSidecars {
        hsl: params
            .lt_hsl_bank
            .chunks_exact(24)
            .map(|row| row.try_into().expect("fixed local HSL layout"))
            .collect(),
    };
    sidecars.validate()?;
    Ok(sidecars)
}

#[cfg(test)]
pub(crate) fn pack(
    params: &AdjustParams,
    source: GpuSourceInfo,
    out_width: u32,
    out_height: u32,
) -> Result<RenderParams> {
    pack_with_geometry(params, source, out_width, out_height, false)
}
pub(crate) fn pack_with_geometry(
    params: &AdjustParams,
    source: GpuSourceInfo,
    out_width: u32,
    out_height: u32,
    has_geometry: bool,
) -> Result<RenderParams> {
    pack_with_geometry_for_output(params, source, out_width, out_height, has_geometry,
        pm_gpu_engine::export::ExportFormat::SdrRgba8)
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct OpticalControls {
    pub mode: u8,
    pub distortion_amount: f32,
    pub tca_amount: f32,
    pub vignette_amount: f32,
    pub auto_crop: bool,
}

pub(crate) fn optical_controls(params: &AdjustParams) -> Result<OpticalControls> {
    let mode = params.lens_profile_mode;
    ensure!(
        mode.is_finite() && (0.0..=4.0).contains(&mode) && mode.fract() == 0.0,
        "invalid lensProfileMode"
    );
    ensure!(
        params.lens_auto_crop.is_finite()
            && (0.0..=1.0).contains(&params.lens_auto_crop)
            && params.lens_auto_crop.fract() == 0.0,
        "invalid lensAutoCrop"
    );
    for (name, v) in [
        ("lensDistortionAmount", params.lens_distortion_amount),
        ("lensTcaAmount", params.lens_tca_amount),
        ("lensVignetteAmount", params.lens_vignette_amount),
    ] {
        ensure!(v.is_finite() && (0.0..=200.0).contains(&v), "invalid {name}");
    }
    Ok(OpticalControls {
        mode: mode as u8,
        distortion_amount: params.lens_distortion_amount,
        tca_amount: params.lens_tca_amount,
        vignette_amount: params.lens_vignette_amount,
        auto_crop: params.lens_auto_crop > 0.5,
    })
}

pub(crate) fn pack_with_geometry_for_output(
    params: &AdjustParams, source: GpuSourceInfo, out_width: u32, out_height: u32,
    has_geometry: bool, output: pm_gpu_engine::export::ExportFormat,
) -> Result<RenderParams> {
    crate::render_params::validate_finite_params(params)?;
    fields::validate_supported(params, has_geometry)?;
    ensure!(
        source.width > 0 && source.height > 0 && out_width > 0 && out_height > 0,
        "wgpu image dimensions must be nonzero"
    );
    source.validate()?;
    ensure!(
        params
            .parametric_regions
            .iter()
            .all(|v| (-100.0..=100.0).contains(v)),
        "invalid parametric curve regions"
    );
    let [a, b, c] = params.parametric_splits;
    ensure!(
        a >= 10.0 && c <= 90.0 && a < b && b < c,
        "invalid ordered parametric split points"
    );
    ensure!(
        [
            params.noise_reduction_detail,
            params.noise_reduction_contrast,
            params.color_noise_detail,
            params.color_noise_smoothness,
            params.sharpen_masking
        ]
        .iter()
        .all(|v| (0.0..=100.0).contains(v)),
        "invalid noise/sharpen detail controls"
    );
    let _ = local_records(params)?;
    let _ = optical_controls(params)?;
    let mut effective = crate::profiles::effective(params);
    // Halide resolves the source default before temperature/tint matrix packing.
    let shot = source.as_shot_wb.or_else(|| {
        (source.encoding == SourceEncoding::LinearSrgb).then_some(AsShotWb {
            kelvin: 6500.0,
            tint: 0.0,
        })
    });
    if let Some(shot) = shot {
        if effective.kelvin == 0.0 {
            effective.kelvin = shot.kelvin;
            effective.tint = (shot.tint + effective.tint).clamp(-100.0, 100.0);
        }
    }
    let p = &effective;
    portrait::pack(p)?;
    let frame = p
        .crop
        .frame(crate::crop::SourceSize {
            width: source.width,
            height: source.height,
        })
        .map_err(anyhow::Error::msg)?;
    let geometry = GeometryParams {
        full_size: [source.width, source.height],
        canvas_size: [out_width, out_height],
        crop_affine: (p.crop != crate::crop::CropSettings::default())
            .then(|| frame.halide_affine()),
        distortion: p.distortion,
        keystone_vertical: p.keystone_v,
        keystone_horizontal: p.keystone_h,
        long_legs: (p.long_legs + p.body_height * 0.65).clamp(-100.0, 100.0),
        portrait_blur: p.portrait_blur,
        color_dispersion: p.color_dispersion,
        chromatic_aberration: p.chromatic_aberration,
        radial_blur: p.radial_blur,
        ..Default::default()
    };
    let denoise = DenoiseParams {
        luminance_amount: p.noise_reduction,
        chroma_amount: p.color_noise,
        luminance_detail: p.noise_reduction_detail,
        luminance_contrast: p.noise_reduction_contrast,
        color_detail: p.color_noise_detail,
        color_smoothness: p.color_noise_smoothness,
        dehaze: p.dehaze,
        tone_high_ev: 0.0,
        input_origin: [pm_gpu_engine::passes::s2_denoise_dehaze::DENOISE_HALO; 2],
        padding: [0; 2],
    };
    let tone = pack_tone(p, source, output == pm_gpu_engine::export::ExportFormat::SdrRgba8);
    let color = color::pack(p, source, out_width, out_height);
    geometry.validate([out_width, out_height])?;
    denoise.validate()?;
    tone.validate()?;
    color.validate()?;
    Ok(RenderParams {
        geometry,
        denoise,
        tone,
        color,
    })
}

fn pack_tone(p: &AdjustParams, source: GpuSourceInfo, sdr: bool) -> ToneParams {
    let rendition = |v: f32| if p.hdr_enabled && sdr { v } else { 0.0 };
    let temp = if p.kelvin > 0.0 { 0.0 } else { p.temperature };
    let override_wb = temp.abs() > 1e-5 || p.tint.abs() > 1e-5;
    let wb = crate::native_wb_tables::native_wb_matrix(temp, p.tint);
    let (calibration, enabled) = crate::calibration_matrix(p);
    let mut tone = ToneParams {
        basic: [
            (p.exposure + rendition(p.sdr_brightness) / 100.0).clamp(-5.0, 5.0),
            (p.contrast + rendition(p.sdr_contrast)).clamp(-100.0, 100.0),
            (p.highlights + rendition(p.sdr_highlights)).clamp(-100.0, 100.0),
            (p.shadows + rendition(p.sdr_shadows)).clamp(-100.0, 100.0),
        ],
        endpoints: [
            (p.whites + rendition(p.sdr_whites)).clamp(-100.0, 100.0),
            p.blacks,
            p.brightness,
            0.0,
        ],
        white_balance: [
            p.kelvin,
            if override_wb && p.kelvin <= 0.0 {
                0.0
            } else {
                p.temperature
            },
            if override_wb { 0.0 } else { p.tint },
            u8::from(override_wb) as f32,
        ],
        detail: [
            p.texture,
            // Clamp only after adding the local field; preclamping changes opposing controls.
            p.clarity + rendition(p.sdr_clarity),
            p.sharpen,
            p.noise_reduction,
        ],
        sharpen: [p.sharpen_radius, p.sharpen_detail, p.sharpen_masking, 0.0],
        source: [
            u8::from(source.encoding == SourceEncoding::LinearSrgb) as f32,
            (-(0.7 - source.exposure_bias.clamp(-5.0, 5.0))).exp2(),
            0.0,
            0.0,
        ],
        ..Default::default()
    };
    for row in 0..3 {
        tone.wb_matrix[row][..3].copy_from_slice(&wb[row * 3..row * 3 + 3]);
        tone.calibration[row][..3].copy_from_slice(&calibration[row]);
    }
    tone.calibration[0][3] = enabled;
    tone
}
