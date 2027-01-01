//! Declare the owner of each recipe field exactly once. The exhaustive
//! destructuring below turns a newly added, unclassified field into a
//! compiler error. The render loop compares native values without JSON.
use crate::AdjustParams;
#[cfg(feature = "wgpu-backend")]
use anyhow::{bail, Result};

#[cfg(all(test, feature = "wgpu-backend"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Disposition {
    Supported,
    LegacyNoOp(&'static str),
    DeferredPhase2or3,
    SidecarDriven,
}
macro_rules! ownership {
    (
        native { $($direct:ident => $name:literal,)* }
        metadata { $($meta:ident => $label:literal, $reason:literal;)* }
        $(sdk $reset:ident { $($external:ident => $external_key:literal,)+ })+
        geometry { $($geometry:ident => $geometry_key:literal,)* }
    ) => {
        #[cfg(all(test, feature = "wgpu-backend"))]
        pub(crate) const FIELDS: &[(&str, Disposition)] = &[
            ("activeFace", Disposition::Supported),
            $(($name, Disposition::Supported),)*
            $(($label, Disposition::LegacyNoOp($reason)),)*
            $($(($external_key, Disposition::DeferredPhase2or3),)+)+
            $(($geometry_key, Disposition::SidecarDriven),)*
        ];

        #[cfg(all(test, feature = "wgpu-backend"))]
        pub(crate) const GEOMETRY_FIELDS: &[&str] = &["activeFace", $($geometry_key,)*];

        // A default serialization omits optional fields. They still belong to
        // the editor and must never leak into a project's plugin metadata.
        pub(crate) fn is_parameter(key: &str) -> bool {
            matches!(key, "activeFace" $(| $name)* $(| $label)* $($(| $external_key)+)+ $(| $geometry_key)*)
        }

        // A stage hands its inputs back at different points in the pipeline.
        // Reset the fields it consumed using the same defaults as validation.
        impl AdjustParams {
            $(
                pub fn $reset(&mut self) {
                    let defaults = Self::defaults();
                    $(self.$external = defaults.$external;)+
                }
            )+
        }

        #[cfg(feature = "wgpu-backend")]
        pub(crate) fn check_ownership(p: &AdjustParams, has_geometry: bool) -> Result<()> {
            let AdjustParams {
                active_face: _,
                $($direct: _,)*
                $($meta: _,)*
                $($($external: _,)+)+
                $($geometry: _,)*
            } = p;
            let defaults = AdjustParams::defaults();
            $($(if p.$external != defaults.$external {
                bail!("wgpu field {} must be prepared by the SDK", $external_key);
            })+)+
            if !has_geometry {
                $(if p.$geometry != defaults.$geometry {
                    bail!("wgpu field {} requires an SDK-prepared geometry sidecar", $geometry_key);
                })*
            }
            Ok(())
        }
    };
}

ownership! {
    native {
        crop => "crop", exposure => "exposure",
        hdr_enabled => "hdrEnabled", hdr_max_ev => "hdrMaxEv", sdr_brightness => "sdrBrightness",
        sdr_contrast => "sdrContrast", sdr_highlights => "sdrHighlights", sdr_shadows => "sdrShadows",
        sdr_whites => "sdrWhites", sdr_clarity => "sdrClarity", contrast => "contrast",
        saturation => "saturation", vibrance => "vibrance", highlights => "highlights",
        shadows => "shadows", whites => "whites", blacks => "blacks", kelvin => "kelvin",
        temperature => "temperature", tint => "tint", brightness => "brightness", texture => "texture",
        clarity => "clarity", dehaze => "dehaze", calib_rh => "calibRh", calib_rs => "calibRs",
        calib_gh => "calibGh", calib_gs => "calibGs", calib_bh => "calibBh", calib_bs => "calibBs",
        lt_mask => "ltMask", lt_semantic => "ltSemantic", lt_exposure => "ltExposure",
        lt_contrast => "ltContrast", lt_brightness => "ltBrightness", lt_highlights => "ltHighlights",
        lt_shadows => "ltShadows", lt_whites => "ltWhites", lt_blacks => "ltBlacks",
        lt_texture => "ltTexture", lt_clarity => "ltClarity", lt_dehaze => "ltDehaze",
        lt_vibrance => "ltVibrance", lt_saturation => "ltSaturation",
        lt_adjustment_bank => "ltAdjustmentBank", lt_hsl_bank => "ltHslBank",
        lt_curve_active => "ltCurveActive", sharpen => "sharpen", noise_reduction => "noiseReduction",
        sharpen_radius => "sharpenRadius", sharpen_detail => "sharpenDetail",
        color_noise => "colorNoise", grain_amount => "grainAmount", grain_size => "grainSize",
        vignette => "vignette", vignette_mid => "vignetteMid", distortion => "distortion",
        chromatic_aberration => "chromaticAberration", keystone_v => "keystoneV",
        keystone_h => "keystoneH", lens_profile_mode => "lensProfileMode",
        lens_distortion_amount => "lensDistortionAmount", lens_tca_amount => "lensTcaAmount",
        lens_vignette_amount => "lensVignetteAmount", lens_auto_crop => "lensAutoCrop",
        apply_curve => "applyCurve", skin_smooth => "skinSmooth",
        role_beauty_enabled => "roleBeautyEnabled", active_role_filter => "activeRoleFilter",
        face_role_overrides => "faceRoleOverrides", blemish => "blemish", keep_texture => "keepTexture",
        neutral_gray_stereoscopic => "neutralGrayStereoscopic", deoil => "deoil",
        skin_texture => "skinTexture", skin_texture_overrides => "skinTextureOverrides",
        skin_glow => "skinGlow", retouch_body_hlsmooth => "retouchBodyHLSmooth",
        skin_whiten => "skinWhiten", skin_ruddy => "skinRuddy", skin_temperature => "skinTemperature",
        skin_tint => "skinTint", face_bright => "faceBright", face_skin_uniform => "faceSkinUniform",
        body_skin_uniform => "bodySkinUniform", dark_circle => "darkCircle",
        teeth_white => "teethWhite", teeth_brightness => "teethBrightness",
        teeth_desaturation => "teethDesaturation", eye_bright => "eyeBright", eye_red => "eyeRed",
        reshape_sides_version => "reshapeSidesVersion", body_height => "bodyHeight", hsl => "hsl",
        bw_enabled => "bwEnabled", bw_mix => "bwMix", color_grading => "colorGrading",
        grading_blending => "gradingBlending", grading_balance => "gradingBalance",
        profile_id => "profileId", profile_amount => "profileAmount", global_lut_id => "globalLutId",
        global_lut_strength => "globalLutStrength", global_lut_color_space => "globalLutColorSpace",
        color_match_stats => "colorMatchStats", color_match_strength => "colorMatchStrength",
        color_match_tone => "colorMatchTone", color_match_color => "colorMatchColor",
        color_match_skin_protect => "colorMatchSkinProtect", point_count => "pointCount",
        point_colors => "pointColors", vignette_style => "vignetteStyle",
        vignette_feather => "vignetteFeather", vignette_roundness => "vignetteRoundness",
        vignette_highlights => "vignetteHighlights", grain_roughness => "grainRoughness",
        parametric_regions => "parametricRegions", parametric_splits => "parametricSplits",
        noise_reduction_detail => "noiseReductionDetail",
        noise_reduction_contrast => "noiseReductionContrast", color_noise_detail => "colorNoiseDetail",
        color_noise_smoothness => "colorNoiseSmoothness", sharpen_masking => "sharpenMasking",
        silkworm => "silkworm", long_legs => "longLegs", fade => "fade", soft_glow => "softGlow",
        portrait_blur => "portraitBlur", color_dispersion => "colorDispersion",
        radial_blur => "radialBlur", skin_clarity => "skinClarity",
        skin_translucency => "skinTranslucency", skin_tone_preset => "skinTonePreset",
        skin_tone_preset_amount => "skinTonePresetAmount", face_hl_smooth => "faceHlSmooth",
        face_hl_high => "faceHlHigh", face_hl_low => "faceHlLow", face_moisturize => "faceMoisturize",
        body_moisturize => "bodyMoisturize", stereo_highlight => "stereoHighlight",
        stereo_shadow => "stereoShadow", brow_enhance => "browEnhance",
        eye_makeup_enhance => "eyeMakeupEnhance", eye_makeup_sat => "eyeMakeupSat",
        eye_makeup_luma => "eyeMakeupLuma", eye_makeup_stereo => "eyeMakeupStereo",
        lip_enhance => "lipEnhance", lip_sat => "lipSat", lip_luma => "lipLuma",
        lip_stereo => "lipStereo", eye_bright_white => "eyeBrightWhite",
        eye_bright_highlight => "eyeBrightHighlight", eye_bright_pupil => "eyeBrightPupil",
        body_hl_high => "bodyHlHigh", body_hl_low => "bodyHlLow", eyelight_preset => "eyelightPreset",
        eyelight_amount => "eyelightAmount", eyelight_left => "eyelightLeft",
        eyelight_right => "eyelightRight", eyelight_rotation => "eyelightRotation",
        eyelight_offset_x => "eyelightOffsetX", eyelight_offset_y => "eyelightOffsetY",
        eyelight_flip => "eyelightFlip", eyelight_rotation_sides => "eyelightRotationSides",
        eyelight_offset_x_sides => "eyelightOffsetXSides", eyelight_offset_y_sides => "eyelightOffsetYSides",
        eyelight_flip_sides => "eyelightFlipSides", creative_look_id => "creativeLookId",
        creative_look_strength => "creativeLookStrength",
        creative_look_illuminant => "creativeLookIlluminant", tone_mapping_mode => "toneMappingMode",
        wb_model_version => "wbModelVersion", calibration_version => "calibrationVersion",
        grain_version => "grainVersion", defringe_amount => "defringeAmount",
        relight_enabled => "relightEnabled", relight_amount => "relightAmount",
        relight_ambient => "relightAmbient", relight_bg_dim => "relightBgDim",
        relight_delight => "relightDelight", relight_sss => "relightSss",
        relight_normal_strength => "relightNormalStrength", relight_ao => "relightAo",
        relight_lights => "relightLights", relight_anchor => "relightAnchor",
    }
    metadata {
        levels_in_black => "levelsInBlack", "historical levels slots have no consumer";
        levels_in_white => "levelsInWhite", "historical levels slots have no consumer";
        levels_gamma => "levelsGamma", "historical levels slots have no consumer";
        levels_out_black => "levelsOutBlack", "historical levels slots have no consumer";
        levels_out_white => "levelsOutWhite", "historical levels slots have no consumer";
        rotate => "rotate", "crop owns the image transform";
        zoom => "zoom", "crop owns the image transform";
        pan_x => "panX", "crop owns the image transform";
        pan_y => "panY", "crop owns the image transform";
        relight_preset => "relightPreset", "the preset picker writes the actual light controls";
        relight_active_slot => "relightActiveSlot", "selecting a light for editing does not alter lighting";
    }
    sdk reset_sdk_retouch {
        retouch_textured_smooth => "retouchTexturedSmooth",
        retouch_neutral_gray => "retouchNeutralGray", retouch_blemish => "retouchBlemish",
        retouch_acne => "retouchAcne", retouch_spot => "retouchSpot",
        retouch_nasolabial_folds => "retouchNasolabialFolds",
        retouch_face_skin_unify => "retouchFaceSkinUnify",
        retouch_body_neutral_gray => "retouchBodyNeutralGray",
        retouch_eye_redness => "retouchEyeRedness", retouch_body_blemish => "retouchBodyBlemish",
        retouch_body_blemish_deep => "retouchBodyBlemishDeep", retouch_mole => "retouchMole",
        makeup_protect => "makeupProtect", retouch_forehead_wrinkles => "retouchForeheadWrinkles",
        retouch_crow_feet => "retouchCrowFeet", retouch_eye_bag => "retouchEyeBag",
        retouch_aegyosal_keep => "retouchAegyosalKeep",
        retouch_lip_wrinkles => "retouchLipWrinkles",
        retouch_neck_wrinkles => "retouchNeckWrinkles", retouch_double_chin => "retouchDoubleChin",
        retouch_double_chin_fold => "retouchDoubleChinFold",
        retouch_double_chin_shadow => "retouchDoubleChinShadow", retouch_beard => "retouchBeard",
        retouch_beard_shadow => "retouchBeardShadow",
        retouch_beard_stubble => "retouchBeardStubble",
        retouch_marionette_lines => "retouchMarionetteLines",
        retouch_frown_wrinkles => "retouchFrownWrinkles",
        retouch_armpit_fold => "retouchArmpitFold",
        retouch_feature_lighting => "retouchFeatureLighting",
        retouch_contour_lighting => "retouchContourLighting",
        retouch_teeth_blemish => "retouchTeethBlemish", retouch_teeth_edge => "retouchTeethEdge",
        retouch_hair_remove => "retouchHairRemove", retouch_hair_remove_bg => "retouchHairRemoveBg",
        retouch_hair_remove_person => "retouchHairRemovePerson",
        retouch_hair_flyaway => "retouchHairFlyaway", retouch_hair_smooth => "retouchHairSmooth",
        retouch_hair_remove_frizzy => "retouchHairRemoveFrizzy",
        retouch_hair_gloss => "retouchHairGloss", retouch_hair_gray => "retouchHairGray",
        retouch_hair_part => "retouchHairPart", retouch_hair_strand => "retouchHairStrand",
        retouch_hair_color_unify => "retouchHairColorUnify",
        retouch_clothes_detail => "retouchClothesDetail",
        retouch_clothes_coarse => "retouchClothesCoarse", retouch_hand_veins => "retouchHandVeins",
        retouch_hand_neutral => "retouchHandNeutral",
        retouch_nasal_wrinkles => "retouchNasalWrinkles",
        retouch_cheek_wrinkles => "retouchCheekWrinkles",
        retouch_perioral_wrinkles => "retouchPerioralWrinkles",
        retouch_glasses_glare => "retouchGlassesGlare", retouch_eyelid_tape => "retouchEyelidTape",
        retouch_nasolabial_folds_left => "retouchNasolabialFoldsLeft",
        retouch_nasolabial_folds_right => "retouchNasolabialFoldsRight",
        retouch_eyelid_tape_left => "retouchEyelidTapeLeft",
        retouch_eyelid_tape_right => "retouchEyelidTapeRight",
        retouch_beard_protect => "retouchBeardProtect",
        retouch_clothes_top_coarse => "retouchClothesTopCoarse",
        retouch_clothes_top_detail => "retouchClothesTopDetail",
        retouch_clothes_bottom_coarse => "retouchClothesBottomCoarse",
        retouch_clothes_bottom_detail => "retouchClothesBottomDetail",
        retouch_clothes_v2 => "retouchClothesV2", retouch_foot_veins => "retouchFootVeins",
        retouch_stretch_marks => "retouchStretchMarks",
        retouch_teeth_repair => "retouchTeethRepair", retouch_eyelid => "retouchEyelid",
        retouch_eyelid_style => "retouchEyelidStyle", retouch_eyelid_width => "retouchEyelidWidth",
        retouch_eyelid_length => "retouchEyelidLength",
        retouch_eyelid_medial_height => "retouchEyelidMedialHeight",
        retouch_eyelid_lateral_height => "retouchEyelidLateralHeight",
        retouch_eyelid_medial_length => "retouchEyelidMedialLength",
        retouch_eyelid_lateral_length => "retouchEyelidLateralLength",
        retouch_makeup_removal => "retouchMakeupRemoval", retouch_clavicle => "retouchClavicle",
        retouch_plump => "retouchPlump", retouch_jawline => "retouchJawline",
        retouch_tattoo_remove => "retouchTattooRemove",
    }
    sdk reset_sdk_overlays {
        hair_color_catalog => "hairColorCatalog", hair_color_preset => "hairColorPreset",
        hair_color_amount => "hairColorAmount", skin_picker_amount => "skinPickerAmount",
        skin_picker_r => "skinPickerR", skin_picker_g => "skinPickerG",
        skin_picker_b => "skinPickerB", makeup_presets => "makeupPresets",
        makeup_lip_color => "makeupLipColor", makeup_lip_amount => "makeupLipAmount",
        makeup_blush_color => "makeupBlushColor", makeup_blush_amount => "makeupBlushAmount",
        makeup_contact_preset => "makeupContactPreset",
        makeup_contact_amount => "makeupContactAmount", makeup_theme => "makeupTheme",
        makeup_theme_amount => "makeupThemeAmount",
    }
    sdk reset_lens_blur {
        lens_blur_amount => "lensBlurAmount", lens_blur_focus => "lensBlurFocus",
        lens_blur_range => "lensBlurRange", lens_blur_catseye => "lensBlurCatseye",
    }
    sdk reset_raw_denoise {
        ai_denoise_amount => "aiDenoiseAmount",
    }
    geometry {
        face_slim => "faceSlim", face_slim_left => "faceSlimLeft", face_slim_right => "faceSlimRight",
        face_fluency => "faceFluency", face_small => "faceSmall", v_face => "vFace",
        chin_len => "chinLen", chin_sharp => "chinSharp", eye_size => "eyeSize", eye_dist => "eyeDist",
        eye_dist_left => "eyeDistLeft", eye_dist_right => "eyeDistRight", nose_size => "noseSize",
        mouth_size => "mouthSize", mouth_width => "mouthWidth", body_slim => "bodySlim",
        quangu => "quangu", hegu => "hegu", face_width => "faceWidth", temple => "temple",
        dianxiaba => "dianxiaba", shouxiaba => "shouxiaba", sym_liquify => "symLiquify",
        eye_width => "eyeWidth", eye_height => "eyeHeight", eye_tilt => "eyeTilt",
        eye_corner_in => "eyeCornerIn", eye_corner_out => "eyeCornerOut", eye_lid_down => "eyeLidDown",
        nose_len => "noseLen", nose_tip => "noseTip", nose_wing => "noseWing",
        nose_bridge => "noseBridge", nose_root => "noseRoot", mouth_pos => "mouthPos",
        upper_lip => "upperLip", lower_lip => "lowerLip", smile => "smile", brow_height => "browHeight",
        brow_thick => "browThick", brow_len => "browLen", brow_tilt => "browTilt",
        brow_tail => "browTail", hairline => "hairline", hair_crown => "hairCrown",
        hair_crown_top => "hairCrownTop", hair_volume => "hairVolume",
        hair_volume_left => "hairVolumeLeft", hair_volume_right => "hairVolumeRight",
        body_slim_inc => "bodySlimInc", little_head => "littleHead", neck_len => "neckLen",
        slim_neck => "slimNeck", swan_neck => "swanNeck", right_shoulder => "rightShoulder",
        right_shoulder_left => "rightShoulderLeft", right_shoulder_right => "rightShoulderRight",
        slim_arm => "slimArm", slim_waist => "slimWaist", hips => "hips", thigh => "thigh",
        calf => "calf", pregnant_protect => "pregnantProtect", body_bg_protect => "bodyBgProtect",
        v_face_left => "vFaceLeft", v_face_right => "vFaceRight", temple_left => "templeLeft",
        temple_right => "templeRight", face_width_left => "faceWidthLeft",
        face_width_right => "faceWidthRight", quangu_left => "quanguLeft",
        quangu_right => "quanguRight", hegu_left => "heguLeft", hegu_right => "heguRight",
        chin_sharp_left => "chinSharpLeft", chin_sharp_right => "chinSharpRight",
        short_face => "shortFace", chin_tuck => "chinTuck", philtrum => "philtrum",
        mid_face => "midFace", lower_face => "lowerFace", forehead_width => "foreheadWidth",
        forehead_width_left => "foreheadWidthLeft", forehead_width_right => "foreheadWidthRight",
        forehead_height => "foreheadHeight", forehead_height_left => "foreheadHeightLeft",
        forehead_height_right => "foreheadHeightRight", pupil_size => "pupilSize", eye_pos => "eyePos",
        nose_shift => "noseShift", mouth_shift => "mouthShift", mouth_m => "mouthM",
        mouth_tilt => "mouthTilt", brow_dist => "browDist", brow_dist_left => "browDistLeft",
        brow_dist_right => "browDistRight", brow_shape => "browShape", body_fluency => "bodyFluency",
        chest_enlarge => "chestEnlarge", chest_lift => "chestLift", shoulder_width => "shoulderWidth",
        shoulder_width_left => "shoulderWidthLeft", shoulder_width_right => "shoulderWidthRight",
        waist_len => "waistLen", upper_body_len => "upperBodyLen", long_legs_thigh => "longLegsThigh",
        long_legs_calf => "longLegsCalf", eye_size_left => "eyeSizeLeft",
        eye_size_right => "eyeSizeRight", pupil_size_left => "pupilSizeLeft",
        pupil_size_right => "pupilSizeRight", eye_height_left => "eyeHeightLeft",
        eye_height_right => "eyeHeightRight", eye_width_left => "eyeWidthLeft",
        eye_width_right => "eyeWidthRight", eye_pos_left => "eyePosLeft",
        eye_pos_right => "eyePosRight", eye_corner_in_left => "eyeCornerInLeft",
        eye_corner_in_right => "eyeCornerInRight", eye_corner_out_left => "eyeCornerOutLeft",
        eye_corner_out_right => "eyeCornerOutRight", eye_lid_down_left => "eyeLidDownLeft",
        eye_lid_down_right => "eyeLidDownRight", eye_tilt_left => "eyeTiltLeft",
        eye_tilt_right => "eyeTiltRight", brow_thick_left => "browThickLeft",
        brow_thick_right => "browThickRight", brow_tilt_left => "browTiltLeft",
        brow_tilt_right => "browTiltRight", brow_height_left => "browHeightLeft",
        brow_height_right => "browHeightRight", brow_shape_left => "browShapeLeft",
        brow_shape_right => "browShapeRight", brow_len_left => "browLenLeft",
        brow_len_right => "browLenRight", brow_tail_left => "browTailLeft",
        brow_tail_right => "browTailRight", gum_reduce => "gumReduce",
        gum_reduce_left => "gumReduceLeft", gum_reduce_right => "gumReduceRight", eye_sym => "eyeSym",
        eye_sym_hori => "eyeSymHori", eye_sym_size => "eyeSymSize", eye_sym_ref => "eyeSymRef",
        face3d_pitch => "face3dPitch", face3d_yaw => "face3dYaw", face3d_roll => "face3dRoll",
        smile_3d => "smile3d",
    }
}
