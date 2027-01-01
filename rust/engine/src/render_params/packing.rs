use super::*;

impl HalideParameterSnapshot {
    /// Resolve RAW / linear source as-shot white balance defaults without double-adding
    /// `shot.tint` when an explicit absolute Kelvin or factory WB preset (`kelvin > 0`) is active.
    pub fn with_source_wb(
        mut self,
        as_shot_wb: Option<crate::AsShotWb>,
        encoding: crate::SourceEncoding,
    ) -> Self {
        let shot = as_shot_wb.or_else(|| {
            (encoding == crate::SourceEncoding::LinearSrgb).then_some(crate::AsShotWb {
                kelvin: 6500.0,
                tint: 0.0,
            })
        });
        if let Some(shot) = shot {
            if self.params.kelvin == 0.0 {
                self.params.kelvin = shot.kelvin;
                self.params.tint = (shot.tint + self.params.tint).clamp(-100.0, 100.0);
            }
        }
        self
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
            let wb_mat = crate::native_wb_tables::native_wb_matrix(wb_temp, wb_tint);
            for (offset, value) in wb_mat.into_iter().enumerate() {
                block.set(index::NATIVE_WB_MATRIX_BASE + offset, value);
            }
            block.set(index::NATIVE_WB_ENABLED, 1.0);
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
            .chunks_exact(crate::LOCAL_ADJUSTMENT_VALUES)
            .enumerate()
            .filter(|(slot, _)| record_active(params, *slot))
        {
            if record >= index::LOCAL_ADJUSTMENT_MAX_RECORDS {
                break;
            }
            pack_local_record(
                &mut block,
                record,
                slot,
                &values[..index::LOCAL_ADJUSTMENT_VALUE_COUNT],
            );
            record += 1;
        }
        if record < index::LOCAL_ADJUSTMENT_MAX_RECORDS {
            if let Some(slot) = local_scalar_slot(params) {
                let base = slot * crate::LOCAL_ADJUSTMENT_VALUES;
                if params.lt_adjustment_bank[base..base + crate::LOCAL_ADJUSTMENT_VALUES]
                    .iter()
                    .all(|value| value.abs() <= f32::EPSILON)
                {
                    let values = local_scalar_values(params);
                    if values.iter().any(|value| value.abs() > f32::EPSILON) {
                        pack_local_record(&mut block, record, slot, &values);
                        record += 1;
                    }
                }
            }
        }
        block.set(index::LOCAL_ADJUSTMENT_COUNT, record as f32);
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
    let base = slot * crate::LOCAL_ADJUSTMENT_VALUES;
    let hsl = slot * crate::PM_LOCAL_ADJUSTMENT_HSL_VALUES;
    params.lt_adjustment_bank[base..base + crate::LOCAL_ADJUSTMENT_VALUES]
        .iter()
        .any(|value| value.abs() > f32::EPSILON)
        || params.lt_hsl_bank[hsl..hsl + crate::PM_LOCAL_ADJUSTMENT_HSL_VALUES]
            .iter()
            .any(|value| value.abs() > f32::EPSILON)
        || params.lt_curve_active[slot] != 0
}

impl AdjustParams {
    /// Whether local edits read the semantic mask bank. Custom slots carry their
    /// own geometry and declare any semantic dependencies through their document.
    pub fn uses_ai_local_adjustments(
        &self,
        curves: &std::collections::HashMap<u8, crate::project::CurveBank>,
        grading: &crate::local_pro_grading::LocalProGradingBank,
    ) -> bool {
        use pm_render_contract::LOCAL_ADJUSTMENT_AI_RECORDS as AI;
        (0..AI).any(|slot| record_active(self, slot))
            || (local_scalar_slot(self).is_some()
                && local_scalar_values(self).iter().any(|v| v.abs() > f32::EPSILON))
            || curves.keys().any(|&id| usize::from(id) < AI)
            || grading.iter().any(|(&id, entry)| usize::from(id) < AI && !entry.is_neutral())
    }
}

pub(super) fn local_record_count(params: &AdjustParams) -> usize {
    let dense = (0..LOCAL_ADJUSTMENT_RECORDS)
        .filter(|&slot| record_active(params, slot))
        .count();
    let scalar = local_scalar_slot(params).is_some_and(|slot| {
        let base = slot * crate::LOCAL_ADJUSTMENT_VALUES;
        params.lt_adjustment_bank[base..base + crate::LOCAL_ADJUSTMENT_VALUES]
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
