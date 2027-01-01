//! Typed Phase-1 adapter. Source statistics and persistent sidecars are attached by RenderGraph.
use crate::{AdjustParams, AsShotWb, DecodedImage, SourceEncoding};
use anyhow::{ensure, Result};
use pm_gpu_engine::export::{ExportFormat, OutputContract};
use pm_gpu_engine::uniforms::{
    denoise::DenoiseParams,
    geometry::GeometryParams,
    local::LocalControlRecord,
    portrait::PortraitParams,
    relight::{RelightLightGpu, RelightParams},
    tone::ToneParams,
    RenderParams,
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

/// Dense records take priority over a single mask adjustment.
/// Mask uploads and field generation are owned by the renderer; hash these records
/// with the mask revisions, not only the four pointwise uniforms.
pub(crate) fn local_records(params: &AdjustParams) -> Result<Vec<LocalToneRecord>> {
    let records: Vec<_> = active_local_records(params)?.collect();
    check_local_capacity(records.len())?;
    Ok(records)
}

pub(super) fn gpu_local_records(params: &AdjustParams) -> Result<Vec<LocalControlRecord>> {
    Ok(local_records(params)?
        .into_iter()
        .map(|r| LocalControlRecord {
            mask: u32::from(r.mask),
            semantic: u32::from(r.semantic),
            values: r.values,
        })
        .collect())
}

fn check_local_capacity(count: usize) -> Result<()> {
    ensure!(
        count <= crate::LOCAL_ADJUSTMENT_RECORDS,
        "wgpu supports at most {} local adjustment records",
        crate::LOCAL_ADJUSTMENT_RECORDS
    );
    Ok(())
}

fn active_local_records(params: &AdjustParams) -> Result<impl Iterator<Item = LocalToneRecord> + '_> {
    use crate::render_params::local::{active_scalar_address, local_scalar_values, record_active};
    const N: usize = crate::LOCAL_ADJUSTMENT_VALUES;
    let legacy = local_scalar_values(params);
    let mut values = [0.0; N];
    values[..legacy.len()].copy_from_slice(&legacy);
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
    let dense = params.lt_adjustment_bank.chunks_exact(N).enumerate()
        .filter(move |&(slot, _)| record_active(params, slot))
        .map(|(slot, row)| {
            let (mask, semantic) = pm_render_contract::local_adjustment_address(slot)
                .expect("canonical local bank extent");
            LocalToneRecord {
                mask,
                semantic,
                values: row.try_into().expect("complete local control row"),
            }
        });

    let scalar = active_scalar_address(params, &legacy)
        .map(|(mask, semantic)| LocalToneRecord { mask, semantic, values });
    Ok(dense.chain(scalar))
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
    has_geometry: bool, output: ExportFormat,
) -> Result<RenderParams> {
    // Size queries do not create an output contract or collect local records.
    portrait::pack(params)?;
    validate_source_and_geometry(params, source, out_width, out_height, has_geometry)?;
    crate::render_params::RecipeValidator::validate_curve_and_detail(params)?;
    check_local_capacity(active_local_records(params)?.count())?;
    let rendition = if params.hdr_enabled && output == ExportFormat::SdrRgba8 {
        params.sdr_rendition()
    } else {
        [0.; 6]
    };
    pack_uniforms(params, source, out_width, out_height, rendition)
}

/// All draw paths use the same validated output, tone controls and portrait.
/// The caller collects local records once for the draw, including capacity checks.
pub(super) fn pack_frame(
    params: &AdjustParams,
    source: GpuSourceInfo,
    canvas: [u32; 2],
    has_geometry: bool,
    revision: u64,
    format: ExportFormat,
) -> Result<(OutputContract, RenderParams, PortraitParams)> {
    let output = crate::render_params::RecipeValidator::output(revision, params, format)?;
    let portrait = portrait::pack_validated(params)?;
    let [width, height] = canvas;
    validate_source_and_geometry(params, source, width, height, has_geometry)?;
    let packed = pack_uniforms(params, source, width, height, output.sdr_rendition())?;
    Ok((output, packed, portrait))
}

fn validate_source_and_geometry(
    params: &AdjustParams, source: GpuSourceInfo, out_width: u32, out_height: u32,
    has_geometry: bool,
) -> Result<()> {
    fields::validate_supported(params, has_geometry)?;
    ensure!(
        source.width > 0 && source.height > 0 && out_width > 0 && out_height > 0,
        "wgpu image dimensions must be nonzero"
    );
    source.validate()
}

fn pack_uniforms(
    params: &AdjustParams, source: GpuSourceInfo, out_width: u32, out_height: u32,
    rendition: [f32; 6],
) -> Result<RenderParams> {
    let _ = optical_controls(params)?;
    let mut effective = crate::profiles::effective(params);
    // Resolve the source default before temperature/tint matrix packing.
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
    let frame = p
        .crop
        .frame(crate::crop::SourceSize {
            width: source.width,
            height: source.height,
        })
        .map_err(anyhow::Error::msg)?;
    let (keystone_vertical, keystone_horizontal) = p.crop.source_keystone(p.keystone_v, p.keystone_h);
    let geometry = GeometryParams {
        full_size: [source.width, source.height],
        canvas_size: [out_width, out_height],
        crop_affine: (p.crop != crate::crop::CropSettings::default())
            .then(|| frame.sampling_affine()),
        distortion: p.distortion,
        keystone_vertical,
        keystone_horizontal,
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
        // padding[1] carries defringe_amount * 100 (0..=10000) for S2 axial defringe pre-filter.
        padding: [0, (p.defringe_amount.clamp(0.0, 100.0) * 100.0).round() as u32],
    };
    let tone = pack_tone(p, source, rendition);
    let color = color::pack(p, source, out_width, out_height);
    let relight = pack_relight(p, source.width, source.height);
    geometry.validate([out_width, out_height])?;
    denoise.validate()?;
    tone.validate()?;
    color.validate()?;
    relight.validate()?;
    Ok(RenderParams {
        geometry,
        denoise,
        tone,
        color,
        relight,
    })
}

#[inline]
fn ui_xy_to_source_xy(dx_ui: f32, dy_ui: f32, crop: &crate::crop::CropSettings) -> [f32; 2] {
    let mut du = dx_ui;
    let mut dv = -dy_ui;
    if crop.flip_h {
        du = -du;
    }
    if crop.flip_v {
        dv = -dv;
    }
    let (du, dv) = match crop.quarter_turns & 3 {
        1 => (dv, -du),
        2 => (-du, -dv),
        3 => (-dv, du),
        _ => (du, dv),
    };
    let (sin, cos) = (-crop.straighten.to_radians() as f32).sin_cos();
    let su = cos * du - sin * dv;
    let sv = sin * du + cos * dv;
    [su, -sv]
}

/// Host inputs resolved into auxiliary color resources before GPU submission.
/// A uniform-only comparison misses changes to these inputs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ColorSourceInputs {
    pub lut_space: u32,
    pub illuminant: crate::sony_sr2::CreativeLookIlluminant,
    pub match_stats: Option<crate::color_match::ColorMatchStats>,
    pub tone_scale: f32,
    pub color_scale: f32,
}

impl ColorSourceInputs {
    pub fn resolve(p: &AdjustParams) -> Self {
        let custom = p.global_lut_id.round() as u32 == crate::cube_lut::CUSTOM_GLOBAL_LUT_ID;
        Self {
            lut_space: if custom {
                crate::cube_lut::LutInputColorSpace::from_f32(p.global_lut_color_space).as_u32()
            } else { 0 },
            illuminant: crate::sony_sr2::CreativeLookIlluminant::from_f32(p.creative_look_illuminant),
            match_stats: p.color_match_stats.is_active().then_some(p.color_match_stats),
            tone_scale: (p.color_match_tone / 100.0).clamp(0.0, 2.0),
            color_scale: (p.color_match_color / 100.0).clamp(0.0, 2.0),
        }
    }
}


pub(crate) fn pack_relight(p: &AdjustParams, source_width: u32, source_height: u32) -> RelightParams {
    let master_amount = if p.is_relight_active() {
        (p.relight_amount / 100.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ambient_scale = (p.relight_ambient / 100.0).clamp(0.0, 2.0);
    let bg_dim = (p.relight_bg_dim / 100.0).clamp(0.0, 1.0);
    let delight = (p.relight_delight / 100.0).clamp(0.0, 1.0);
    let sss = (p.relight_sss / 100.0).clamp(0.0, 1.0);
    let normal_strength = (p.relight_normal_strength / 100.0).clamp(0.0, 2.0);
    let ao = (p.relight_ao / 100.0).clamp(0.0, 1.0);

    let aspect = (source_width.max(1) as f32) / (source_height.max(1) as f32);
    let tan_half_fov = 0.42_f32;
    let near_z = 0.6_f32;
    let far_z = 3.2_f32;
    let d_anchor = 0.85_f32;
    let z_anchor = 1.0 / ((1.0 - d_anchor) / far_z + d_anchor / near_z);

    let anchor = p.relight_anchor.unwrap_or(crate::DEFAULT_RELIGHT_ANCHOR);
    let cx = anchor[0].clamp(0.0, 1.0);
    let cy = anchor[1].clamp(0.0, 1.0);
    let face_h = anchor[2].clamp(0.08, 0.90);
    let ndc_x = cx * 2.0 - 1.0;
    let ndc_y = 1.0 - cy * 2.0;
    let anchor_pos = [
        ndc_x * aspect * tan_half_fov * z_anchor,
        ndc_y * tan_half_fov * z_anchor,
        -z_anchor,
    ];
    let face_scale = (face_h * 2.0 * tan_half_fov * z_anchor).max(0.20);

    let mut lights = [RelightLightGpu::default(); 4];
    for (dst, slot) in lights.iter_mut().zip(p.relight_lights.iter()) {
        if !slot.enabled || slot.kind == 0 || slot.intensity <= 1e-3 {
            continue;
        }
        let az = slot.azimuth.clamp(-180.0, 180.0).to_radians();
        let el = slot.elevation.clamp(-75.0, 85.0).to_radians();
        let dir_ui = [el.cos() * az.sin(), el.sin(), el.cos() * az.cos()];
        let [dx_src, dy_src] = ui_xy_to_source_xy(dir_ui[0], dir_ui[1], &p.crop);
        let dir = [dx_src, dy_src, dir_ui[2]];
        let radius = slot.distance.clamp(0.3, 3.0) * 1.45;
        let pos = [
            anchor_pos[0] + dir[0] * radius,
            anchor_pos[1] + dir[1] * radius,
            anchor_pos[2] + dir[2] * radius,
        ];
        let [tx_src, ty_src] =
            ui_xy_to_source_xy(slot.target_offset[0], -slot.target_offset[1], &p.crop);
        let target = [
            anchor_pos[0] + tx_src * face_scale,
            anchor_pos[1] + ty_src * face_scale,
            anchor_pos[2],
        ];
        let dx = target[0] - pos[0];
        let dy = target[1] - pos[1];
        let dz = target[2] - pos[2];
        let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
        let aim = [dx / len, dy / len, dz / len];

        let outer_rad = (slot.cone_angle.clamp(15.0, 120.0) * 0.65).to_radians();
        let soft = (slot.softness / 100.0).clamp(0.0, 1.0);
        let inner_rad = outer_rad * (1.0 - 0.85 * soft.max(0.35)).clamp(0.08, 0.90);
        let rgb = crate::relight_light_linear_rgb(slot.kelvin, slot.color_hue, slot.color_sat);
        let intensity = (slot.intensity / 100.0).clamp(0.0, 2.0) * 1.4;
        let kind_f = match slot.kind {
            1..=4 => slot.kind as f32,
            _ => 1.0,
        };

        *dst = RelightLightGpu {
            pos_type: [pos[0], pos[1], pos[2], kind_f],
            color_intensity: [rgb[0], rgb[1], rgb[2], intensity],
            dir_outer: [aim[0], aim[1], aim[2], outer_rad.cos()],
            cone_shadow: [
                inner_rad.cos(),
                soft,
                (slot.shadow / 100.0).clamp(0.0, 1.0),
                (slot.falloff / 100.0).clamp(0.0, 1.0),
            ],
        };
    }

    RelightParams {
        global_ctrl: [master_amount, ambient_scale, bg_dim, delight],
        surface_ctrl: [sss, 0.5, normal_strength, ao],
        region: [0.0, 0.0, 1.0, 1.0],
        camera: [aspect, tan_half_fov, near_z, far_z],
        lights,
    }
}

fn pack_tone(p: &AdjustParams, source: GpuSourceInfo, rendition: [f32; 6]) -> ToneParams {
    let [brightness, contrast, highlights, shadows, whites, clarity] = rendition;
    let temp = if p.kelvin > 0.0 { 0.0 } else { p.temperature };
    let override_wb = temp.abs() > 1e-5 || p.tint.abs() > 1e-5;
    let wb = crate::native_wb_tables::native_wb_matrix(temp, p.tint);
    let use_calib_v2 = p.calibration_version >= 1;
    let (calibration, enabled) = if use_calib_v2 {
        crate::calibration_matrix_v2(p)
    } else {
        crate::calibration_matrix(p)
    };
    let use_ohno_wb = p.wb_model_version >= 1;
    let ohno_xy = if use_ohno_wb {
        let raw = p.kelvin > 0.0;
        let k = if raw {
            p.kelvin.clamp(1667.0, 25000.0)
        } else {
            let rel_t = (p.temperature / 100.0).clamp(-1.0, 1.0);
            1_000_000.0 / (1_000_000.0 / 5250.0 - 80.0 * rel_t)
        };
        crate::wb_ohno::ohno_xy_for_shader(k, p.tint)
    } else {
        [0.0, 0.0]
    };
    let mut tone = ToneParams {
        basic: [
            (p.exposure + brightness / 100.0).clamp(-5.0, 5.0),
            (p.contrast + contrast).clamp(-100.0, 100.0),
            (p.highlights + highlights).clamp(-100.0, 100.0),
            (p.shadows + shadows).clamp(-100.0, 100.0),
        ],
        endpoints: [
            (p.whites + whites).clamp(-100.0, 100.0),
            p.blacks,
            p.brightness,
            p.tone_mapping_mode as f32,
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
            p.clarity + clarity,
            p.sharpen,
            p.noise_reduction,
        ],
        sharpen: [
            p.sharpen_radius,
            p.sharpen_detail,
            p.sharpen_masking,
            u8::from(use_ohno_wb) as f32,
        ],
        source: [
            u8::from(source.encoding == SourceEncoding::LinearSrgb) as f32,
            (-(0.7 - source.exposure_bias.clamp(-5.0, 5.0))).exp2(),
            0.0,
            u8::from(use_calib_v2) as f32,
        ],
        ..Default::default()
    };
    for row in 0..3 {
        tone.wb_matrix[row][..3].copy_from_slice(&wb[row * 3..row * 3 + 3]);
        tone.calibration[row][..3].copy_from_slice(&calibration[row]);
    }
    tone.calibration[0][3] = enabled;
    tone.calibration[1][3] = ohno_xy[0];
    tone.calibration[2][3] = ohno_xy[1];
    if use_ohno_wb && p.kelvin <= 0.0 {
        // Relative temperature zero is 5250 K on the same Planckian locus.
        // Keep the absolute camera reference and all three matrix rows intact.
        let [x, y] = crate::wb_ohno::ohno_xy_for_shader(5250.0, 0.0);
        tone.wb_matrix[0][3] = x;
        tone.wb_matrix[1][3] = y;
    }
    tone
}

#[cfg(test)]
mod relight_tests {
    use super::*;

    #[test]
    fn pack_relight_uses_source_aspect_and_inverse_crop_rotation_and_flip() {
        let mut p = AdjustParams::default();
        crate::apply_relight_preset(&mut p, 1);
        p.relight_anchor = Some([0.5, 0.5, 0.35, 0.0]);
        p.relight_lights[0].azimuth = 90.0; // Pure +X (right) in UI
        p.relight_lights[0].elevation = 0.0;
        p.relight_lights[0].target_offset = [0.25, 0.0]; // +X right in UI

        // Base uncropped 3:2 source -> camera.x = 1.5 even when output is cropped to 9:16
        p.crop = crate::crop::CropSettings {
            rect: crate::crop::CropRect {
                x: 0.25,
                y: 0.0,
                width: 0.375,
                height: 1.0,
            },
            quarter_turns: 0,
            straighten: 0.0,
            flip_h: true,
            flip_v: false,
            ..Default::default()
        };
        let packed_flip = pack_relight(&p, 3000, 2000);
        assert!((packed_flip.camera[0] - 1.5).abs() < 1e-5);
        // Under flip_h, UI +X light becomes -X in source space relative to anchor (0, 0, -z_anchor)
        let anchor_z = -1.0 / (0.15 / 3.2 + 0.85 / 0.6);
        assert!(packed_flip.lights[0].pos_type[0] < -0.5);
        assert!(packed_flip.lights[0].pos_type[1].abs() < 1e-4);
        assert!((packed_flip.lights[0].pos_type[2] - anchor_z).abs() < 1e-4);
        // Check target_offset under flip_h using front light (az = 0) so dx reflects offset sign cleanly
        let mut p_front = p;
        p_front.relight_lights[0].azimuth = 0.0;
        let packed_front = pack_relight(&p_front, 3000, 2000);
        assert!(packed_front.lights[0].dir_outer[0] < -0.02);

        let mut p_no_off = p_front;
        p_no_off.relight_lights[0].target_offset = [0.0, 0.0];
        let packed_no_off = pack_relight(&p_no_off, 3000, 2000);
        assert!(packed_no_off.lights[0].dir_outer[0].abs() < 1e-5);

        // 90° CW quarter_turns = 1: right edge of rotated output (+X_ui) is top of source (+Y_src)
        p.crop = crate::crop::CropSettings {
            quarter_turns: 1,
            ..Default::default()
        };
        let packed_rot = pack_relight(&p, 3000, 2000);
        assert!((packed_rot.camera[0] - 1.5).abs() < 1e-5);
        assert!(packed_rot.lights[0].pos_type[0].abs() < 1e-4);
        assert!(packed_rot.lights[0].pos_type[1] > 0.5);

        // 90° CCW quarter_turns = 3: right edge of rotated output (+X_ui) is bottom of source (-Y_src)
        p.crop.quarter_turns = 3;
        let packed_rot3 = pack_relight(&p, 3000, 2000);
        assert!(packed_rot3.lights[0].pos_type[0].abs() < 1e-4);
        assert!(packed_rot3.lights[0].pos_type[1] < -0.5);
    }
}
