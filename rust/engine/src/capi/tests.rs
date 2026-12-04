    use super::*;

    #[test]
    fn json_is_authoritative_and_compatibility_preserves_extensions() {
        let mut document = normalized_params_json(br#"{
            "hdrEnabled":true,"hdrMaxEv":4,"noiseReduction":37,"bodySkinUniform":29,
            "crop":{"straighten":2,"futureCrop":{"version":3}},
            "futureTool":{"enabled":true,"payload":[1,"keep"]}
        }"#).unwrap();
        document["pointColors"][0]["futurePoint"] = serde_json::json!({"keep":true});
        let mut params = unsafe { effective_params(&mut document, std::ptr::null()) }.unwrap();
        assert!(params.hdr_enabled);
        assert_eq!(params.hdr_max_ev, 4.0);
        assert_eq!(params.noise_reduction, 37.0);
        assert_eq!(params.crop.straighten, 2.0);
        let mut native: PmAdjustments = unsafe { std::mem::zeroed() };
        native.exposure = 1.25;
        native.skin_smooth = 55.0;
        native.neutral_gray_stereoscopic = 67.0;
        native.body_skin_uniform = 41.0;
        params = unsafe { effective_params(&mut document, &native) }.unwrap();
        assert!(params.hdr_enabled);
        assert_eq!(params.noise_reduction, 37.0);
        assert_eq!(params.crop.straighten, 2.0);
        assert_eq!(params.skin_smooth, 55.0);
        assert_eq!(params.neutral_gray_stereoscopic, 67.0);
        assert_eq!(document["exposure"], 1.25);
        assert_eq!(document["bodySkinUniform"], 41.0);
        assert_eq!(document["futureTool"]["payload"][1], "keep");
        assert_eq!(document["crop"]["futureCrop"]["version"], 3);
        assert_eq!(document["pointColors"][0]["futurePoint"]["keep"], true);
        let saved = serde_json::to_vec(&document).unwrap();
        assert_eq!(normalized_params_json(&saved).unwrap(), document);
    }

    #[test]
    fn teeth_child_defaults_and_native_overlay_preserve_document() {
        let mut document = normalized_params_json(br#"{
            "teethWhite":0,"futureTeeth":{"keep":true},"neutralGraySmooth":12
        }"#).unwrap();
        let before = document.clone();
        let defaults = unsafe { effective_params(&mut document, std::ptr::null()) }.unwrap();
        assert_eq!(defaults.teeth_white, 0.0);
        assert_eq!(defaults.teeth_brightness, 70.0);
        assert_eq!(defaults.teeth_desaturation, 70.0);
        assert_eq!(document, before);
        let mut native: PmAdjustments = unsafe { std::mem::zeroed() };
        native.teeth_white = 48.0;
        native.teeth_brightness = 0.0;
        native.teeth_desaturation = 83.0;
        let params = unsafe { effective_params(&mut document, &native) }.unwrap();
        assert_eq!(params.teeth_white, 48.0);
        assert_eq!(params.teeth_brightness, 0.0);
        assert_eq!(params.teeth_desaturation, 83.0);
        assert_eq!(document["teethBrightness"], 0.0);
        assert_eq!(document["teethDesaturation"], 83.0);
        assert_eq!(document["futureTeeth"]["keep"], true);
        assert_eq!(document["neutralGraySmooth"], 12);
        let saved = serde_json::to_vec(&document).unwrap();
        let mut restored = normalized_params_json(&saved).unwrap();
        let snapshot = unsafe { effective_params(&mut restored, std::ptr::null()) }.unwrap();
        assert_eq!(snapshot.teeth_brightness, 0.0);
        assert_eq!(snapshot.teeth_desaturation, 83.0);
        assert_eq!(restored, document);
    }

    #[test]
    fn skin_temperature_tint_native_overlay_and_json_roundtrip() {
        let mut document = normalized_params_json(br#"{
            "futureSkin":{"keep":true},"teethBrightness":70,"teethDesaturation":70
        }"#).unwrap();
        let defaults = unsafe { effective_params(&mut document, std::ptr::null()) }.unwrap();
        assert_eq!((defaults.skin_temperature, defaults.skin_tint), (0.0, 0.0));
        let mut native: PmAdjustments = unsafe { std::mem::zeroed() };
        native.teeth_brightness = 70.0;
        native.teeth_desaturation = 70.0;
        for (temperature, tint) in [(-100.0, 100.0), (100.0, -100.0), (0.0, 0.0)] {
            native.skin_temperature = temperature;
            native.skin_tint = tint;
            let params = unsafe { effective_params(&mut document, &native) }.unwrap();
            assert_eq!((params.skin_temperature, params.skin_tint), (temperature, tint));
            assert_eq!(document["skinTemperature"], temperature);
            assert_eq!(document["skinTint"], tint);
            assert_eq!(document["futureSkin"]["keep"], true);
            let saved = serde_json::to_vec(&document).unwrap();
            let mut restored = normalized_params_json(&saved).unwrap();
            let snapshot = unsafe { effective_params(&mut restored, std::ptr::null()) }.unwrap();
            assert_eq!((snapshot.skin_temperature, snapshot.skin_tint), (temperature, tint));
            assert_eq!(restored, document);
        }
        let before = document.clone();
        for temperature in [true, false] {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                native.skin_temperature = if temperature { invalid } else { 0.0 };
                native.skin_tint = if temperature { 0.0 } else { invalid };
                assert!(unsafe { effective_params(&mut document, &native) }.is_err());
                assert_eq!(document, before);
            }
        }
    }

    #[test]
    fn invalid_parameters_and_null_boundaries_are_rejected() {
        for invalid in ["[]", "null", "{", r#"{"exposure":"bad"}"#, r#"{"exposure":1e300}"#,
            r#"{"profileId":99}"#, r#"{"hdrMaxEv":6}"#, r#"{"crop":{"straighten":90}}"#] {
            assert!(normalized_params_json(invalid.as_bytes()).is_err(), "{invalid}");
        }
        let mut document = normalized_params_json(b"{}").unwrap();
        let before = document.clone();
        let mut native: PmAdjustments = unsafe { std::mem::zeroed() };
        native.exposure = f32::NAN;
        assert!(unsafe { effective_params(&mut document, &native) }.is_err());
        assert_eq!(document, before);
        unsafe {
            assert_eq!(pm_engine_set_params_json(std::ptr::null_mut(), std::ptr::null()), -1);
            assert!(pm_engine_get_params_json(std::ptr::null_mut()).is_null());
            assert!(pm_engine_render(std::ptr::null_mut(), 1, 1, std::ptr::null()).is_null());
            pm_bytes_free(std::ptr::null_mut());
            pm_frame_free(std::ptr::null_mut());
        }
    }

    #[test]
    fn owned_bytes_roundtrip_does_not_assume_vec_capacity() {
        let mut bytes = Vec::with_capacity(1024);
        bytes.extend_from_slice(b"json snapshot");
        let handle = owned_bytes(bytes);
        unsafe {
            assert_eq!(std::slice::from_raw_parts((*handle).data, (*handle).len), b"json snapshot");
            pm_bytes_free(handle);
        }
    }

    #[test]
    fn native_adjustments_preserve_extended_controls() {
        let mut native: PmAdjustments = unsafe { std::mem::zeroed() };
        assert_eq!(
            std::mem::size_of_val(&native.lt_adjustment_bank),
            crate::LOCAL_ADJUSTMENT_BANK_LEN * std::mem::size_of::<f32>()
        );
        assert_eq!(
            std::mem::size_of_val(&native.lt_hsl_bank),
            crate::LOCAL_HSL_BANK_LEN * std::mem::size_of::<f32>()
        );
        assert_eq!(
            std::mem::size_of_val(&native.lt_curve_active),
            crate::LOCAL_CURVE_ACTIVE_LEN
        );
        assert_eq!(std::mem::size_of::<PmAdjustments>(), crate::PM_ADJUSTMENTS_SIZE);
        assert_eq!(
            std::mem::offset_of!(PmAdjustments, lt_adjustment_bank),
            crate::PM_ADJUSTMENTS_LT_ADJUSTMENT_BANK_OFFSET
        );
        assert_eq!(
            std::mem::offset_of!(PmAdjustments, lt_hsl_bank),
            crate::PM_ADJUSTMENTS_LT_HSL_BANK_OFFSET
        );
        assert_eq!(
            std::mem::offset_of!(PmAdjustments, lt_curve_active),
            crate::PM_ADJUSTMENTS_LT_CURVE_ACTIVE_OFFSET
        );
        native.hsl[0] = 12.0;
        native.hsl[11] = -34.0;
        native.hsl[23] = 56.0;
        native.lt_mask = 3.0;
        native.lt_exposure = -1.25;
        native.skin_smooth = 42.0;
        native.keep_texture = 63.0;
        native.neutral_gray_stereoscopic = 31.0;
        native.body_skin_uniform = 14.0;
        native.dark_circle = 25.0;
        native.teeth_white = 36.0;
        native.eye_bright = 47.0;
        native.eye_red = 58.0;
        native.teeth_brightness = 69.0;
        native.teeth_desaturation = 80.0;
        let params = unsafe { params_from_adjustments(&native, AdjustParams::default()) };
        assert_eq!(params.hsl[0][0], 12.0);
        assert_eq!(params.hsl[3][2], -34.0);
        assert_eq!(params.hsl[7][2], 56.0);
        assert_eq!(params.lt_mask, 3.0);
        assert_eq!(params.lt_exposure, -1.25);
        assert_eq!(params.skin_smooth, 42.0);
        assert_eq!(params.keep_texture, 63.0);
        assert_eq!(params.neutral_gray_stereoscopic, 31.0);
        assert_eq!(params.body_skin_uniform, 14.0);
        assert_eq!(params.dark_circle, 25.0);
        assert_eq!(params.teeth_white, 36.0);
        assert_eq!(params.eye_bright, 47.0);
        assert_eq!(params.eye_red, 58.0);
        assert_eq!(params.teeth_brightness, 69.0);
        assert_eq!(params.teeth_desaturation, 80.0);
    }
}

/// # Safety
/// `frame` must originate from `pm_engine_render` and not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn pm_frame_free(frame: *mut PmFrame) {
    if frame.is_null() {
        return;
    }
    let boxed = Box::from_raw(frame);
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
        boxed.rgba,
        (boxed.width as usize) * (boxed.height as usize) * 4,
    )));
