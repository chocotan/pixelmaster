use super::*;

/// Set global skin texture controls. Pass NULL for legacy adjustments when rendering this document.
///
/// # Safety
/// `handle` must be live and exclusively accessed. `input` must point to at least a
/// readable u32 size and the indicated number of bytes, aligned for PmSkinTextureV1.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_skin_texture_v1(
    handle: *mut PmEngine,
    input: *const PmSkinTextureV1,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let boxed = engine_mut!(handle);
    let result = (|| -> anyhow::Result<()> {
        anyhow::ensure!(!input.is_null(), "missing PmSkinTextureV1");
        anyhow::ensure!((*input).size as usize == std::mem::size_of::<PmSkinTextureV1>(),
            "invalid PmSkinTextureV1 size");
        let input = &*input;
        anyhow::ensure!(input.version == 1, "invalid PmSkinTextureV1 version");
        let mut params = typed_params(&boxed.parameters)?;
        params.skin_glow = input.gloss;
        params.skin_texture = input.texture;
        params.skin_clarity = input.clarity;
        params.validate_skin_texture()?;
        merge_json(&mut boxed.parameters, serde_json::to_value(params)?);
        Ok(())
    })();
    match result {
        Ok(()) => {
            boxed.last_error = None;
            0
        }
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

pub(super) unsafe fn effective_params(
    document: &mut serde_json::Value,
    adjustments: *const PmAdjustments,
) -> anyhow::Result<AdjustParams> {
    // The explicit V2 setter commits as soon as the parameters are valid.
    with_overlay(document, adjustments, |params| Ok(*params))
}

unsafe fn with_overlay<T, const A: usize, const H: usize, const F: usize>(
    document: &mut serde_json::Value,
    adjustments: *const AdjustmentLayout<A, H, F>,
    run: impl FnOnce(&AdjustParams) -> anyhow::Result<T>,
) -> anyhow::Result<T> {
    let params = params_from_adjustments(adjustments, typed_params(document)?);
    crate::render_params::validate_finite_params(&params)?;
    // Stage the fallible serialization before rendering or writing a file.
    // Only merge known fields once the entire operation has succeeded.
    let overlay = (!adjustments.is_null())
        .then(|| serde_json::to_value(&params))
        .transpose()?;
    let result = run(&params)?;
    if let Some(overlay) = overlay {
        merge_json(document, overlay);
    }
    Ok(result)
}

impl EngineBox {
    /// The caller supplies NULL or a live value of the selected ABI layout.
    pub(super) unsafe fn with_adjustments<T, const A: usize, const H: usize, const F: usize>(
        &mut self,
        adjustments: *const AdjustmentLayout<A, H, F>,
        run: impl FnOnce(&WgpuBackend, &AdjustParams) -> anyhow::Result<T>,
    ) -> Option<T> {
        let backend = &self.engine;
        match with_overlay(&mut self.parameters, adjustments, |params| run(backend, params)) {
            Ok(result) => {
                self.last_error = None;
                Some(result)
            }
            Err(error) => {
                store_error(self, error);
                None
            }
        }
    }
}

// Caller guarantees a live, aligned value of the exact selected layout or NULL.
pub(super) unsafe fn params_from_adjustments<const A: usize, const H: usize, const F: usize>(
    adjustments: *const AdjustmentLayout<A, H, F>,
    mut params: AdjustParams,
) -> AdjustParams {
    const {
        assert!(A == 1320 && H == 2640 && F == 110
            || A == LOCAL_ADJUSTMENT_BANK_LEN && H == LOCAL_HSL_BANK_LEN && F == LOCAL_CURVE_ACTIVE_LEN);
    }
    if adjustments.is_null() {
        return params;
    }
    let adj = unsafe { &*adjustments };
    params.exposure = adj.exposure;
    params.contrast = adj.contrast;
    params.highlights = adj.highlights;
    params.shadows = adj.shadows;
    params.whites = adj.whites;
    params.blacks = adj.blacks;
    params.brightness = adj.brightness;
    params.kelvin = adj.kelvin;
    params.tint = adj.tint;
    params.saturation = adj.saturation;
    params.vibrance = adj.vibrance;
    params.texture = adj.texture;
    params.clarity = adj.clarity;
    params.dehaze = adj.dehaze;
    params.sharpen = adj.sharpen;
    params.sharpen_radius = adj.sharpen_radius;
    params.sharpen_detail = adj.sharpen_detail;
    for sector in 0..8 {
        for component in 0..3 {
            params.hsl[sector][component] = adj.hsl[sector * 3 + component];
        }
    }
    params.lt_mask = adj.lt_mask;
    params.lt_semantic = adj.lt_semantic;
    params.lt_exposure = adj.lt_exposure;
    params.lt_contrast = adj.lt_contrast;
    params.lt_brightness = adj.lt_brightness;
    params.lt_highlights = adj.lt_highlights;
    params.lt_shadows = adj.lt_shadows;
    params.lt_whites = adj.lt_whites;
    params.lt_blacks = adj.lt_blacks;
    params.lt_texture = adj.lt_texture;
    params.lt_clarity = adj.lt_clarity;
    params.lt_dehaze = adj.lt_dehaze;
    params.lt_vibrance = adj.lt_vibrance;
    params.lt_saturation = adj.lt_saturation;
    crate::render_types::overlay_local_values(
        &mut params.lt_adjustment_bank,
        &adj.lt_adjustment_bank,
        A / F,
    );
    params.lt_hsl_bank[..H].copy_from_slice(&adj.lt_hsl_bank);
    params.lt_curve_active[..F].copy_from_slice(&adj.lt_curve_active);
    params.skin_smooth = adj.skin_smooth;
    params.blemish = adj.blemish;
    params.keep_texture = adj.keep_texture;
    params.deoil = adj.deoil;
    params.skin_texture = adj.skin_texture;
    params.skin_glow = adj.skin_glow;
    params.skin_clarity = 0.;
    params.skin_whiten = adj.skin_whiten;
    params.skin_ruddy = adj.skin_ruddy;
    params.face_bright = adj.face_bright;
    params.face_skin_uniform = adj.face_skin_uniform;
    params.face_slim = adj.face_slim;
    params.face_small = adj.face_small;
    params.v_face = adj.v_face;
    params.chin_len = adj.chin_len;
    params.chin_sharp = adj.chin_sharp;
    params.eye_size = adj.eye_size;
    params.eye_dist = adj.eye_dist;
    params.nose_size = adj.nose_size;
    params.mouth_size = adj.mouth_size;
    params.mouth_width = adj.mouth_width;
    params.apply_curve = adj.apply_curve;
    params.neutral_gray_stereoscopic = adj.neutral_gray_stereoscopic;
    params.body_skin_uniform = adj.body_skin_uniform;
    params.dark_circle = adj.dark_circle;
    params.teeth_white = adj.teeth_white;
    params.eye_bright = adj.eye_bright;
    params.eye_red = adj.eye_red;
    params.teeth_brightness = adj.teeth_brightness;
    params.teeth_desaturation = adj.teeth_desaturation;
    params.skin_temperature = adj.skin_temperature;
    params.skin_tint = adj.skin_tint;
    if (adj.extended_flags & 1) != 0 {
        params.sharpen_masking = adj.sharpen_masking;
        params.noise_reduction = adj.noise_reduction;
        params.noise_reduction_detail = adj.noise_reduction_detail;
        params.noise_reduction_contrast = adj.noise_reduction_contrast;
        params.color_noise = adj.color_noise;
        params.color_noise_detail = adj.color_noise_detail;
        params.color_noise_smoothness = adj.color_noise_smoothness;
        params.ai_denoise_amount = adj.ai_denoise_amount;
        params.vignette = adj.vignette;
        params.vignette_mid = adj.vignette_mid;
        params.vignette_style = adj.vignette_style;
        params.vignette_feather = adj.vignette_feather;
        params.vignette_roundness = adj.vignette_roundness;
        params.vignette_highlights = adj.vignette_highlights;
        params.grain_amount = adj.grain_amount;
        params.grain_size = adj.grain_size;
        params.grain_roughness = adj.grain_roughness;
        params.calib_rh = adj.calib_rh;
        params.calib_rs = adj.calib_rs;
        params.calib_gh = adj.calib_gh;
        params.calib_gs = adj.calib_gs;
        params.calib_bh = adj.calib_bh;
        params.calib_bs = adj.calib_bs;
        params.bw_enabled = adj.bw_enabled;
        params.bw_mix = adj.bw_mix;
        for w in 0..4 {
            for c in 0..3 {
                params.color_grading[w][c] = adj.color_grading[w * 3 + c];
            }
        }
        params.grading_blending = adj.grading_blending;
        params.grading_balance = adj.grading_balance;
        params.parametric_regions = adj.parametric_regions;
        params.distortion = adj.distortion;
        params.chromatic_aberration = adj.chromatic_aberration;
        params.keystone_v = adj.keystone_v;
        params.keystone_h = adj.keystone_h;
        params.silkworm = adj.silkworm;
        params.body_slim = adj.body_slim;
        params.long_legs = adj.long_legs;
        params.fade = adj.fade;
        params.soft_glow = adj.soft_glow;
        params.portrait_blur = adj.portrait_blur;
        params.color_dispersion = adj.color_dispersion;
        params.radial_blur = adj.radial_blur;
        params.face_slim_left = adj.face_slim_left;
        params.face_slim_right = adj.face_slim_right;
        params.eye_sym = adj.eye_sym;
        params.eye_sym_hori = adj.eye_sym_hori;
        params.eye_sym_size = adj.eye_sym_size;
        params.eye_sym_ref = adj.eye_sym_ref;
    }
    params
}
