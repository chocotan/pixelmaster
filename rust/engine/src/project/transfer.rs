//! Photo-to-photo portrait transfers. Counting and copying share scalar membership.
//! Selection, per-person overrides and tool state belong to the destination.
use crate::AdjustParams;

macro_rules! scalar_family {
    ($count:ident, $copy:ident, [$($field:ident),+ $(,)?]) => {
        fn $count(source: &AdjustParams, baseline: &AdjustParams) -> usize {
            const SLIDER_EPSILON: f32 = 0.001;
            let mut changed = 0;
            $(changed += usize::from((source.$field - baseline.$field).abs() > SLIDER_EPSILON);)+
            changed
        }
        fn $copy(dst: &mut AdjustParams, src: &AdjustParams) {
            $(dst.$field = src.$field;)+
        }
    };
}

// Linked clothing values have two encodings and are transferred by copy_clothes_from.
scalar_family!(
    skin_changes,
    copy_skin_scalars,
    [
        retouch_blemish,
        retouch_acne,
        retouch_spot,
        retouch_mole,
        deoil,
        dark_circle,
        retouch_eye_bag,
        retouch_aegyosal_keep,
        retouch_lip_wrinkles,
        retouch_double_chin,
        retouch_double_chin_fold,
        retouch_double_chin_shadow,
        retouch_jawline,
        retouch_beard,
        retouch_beard_shadow,
        retouch_beard_stubble,
        retouch_beard_protect,
        retouch_neck_wrinkles,
        makeup_protect,
        retouch_forehead_wrinkles,
        retouch_frown_wrinkles,
        retouch_crow_feet,
        retouch_nasal_wrinkles,
        retouch_nasolabial_folds,
        retouch_nasolabial_folds_left,
        retouch_nasolabial_folds_right,
        retouch_cheek_wrinkles,
        retouch_marionette_lines,
        retouch_perioral_wrinkles,
        retouch_body_blemish,
        retouch_armpit_fold,
        retouch_stretch_marks,
        retouch_tattoo_remove,
        retouch_neutral_gray,
        retouch_body_neutral_gray,
        retouch_textured_smooth,
        face_hl_smooth,
        face_hl_high,
        face_hl_low,
        retouch_body_hlsmooth,
        body_hl_high,
        body_hl_low,
        face_moisturize,
        body_moisturize,
        retouch_clavicle,
        skin_smooth,
        neutral_gray_stereoscopic,
        retouch_feature_lighting,
        retouch_contour_lighting,
        retouch_plump,
        skin_glow,
        skin_texture,
        skin_clarity,
        skin_translucency,
        skin_whiten,
        skin_ruddy,
        retouch_face_skin_unify,
        body_skin_uniform,
        skin_tone_preset,
        skin_tone_preset_amount,
        skin_temperature,
        skin_tint,
        face_bright,
        skin_picker_amount,
        retouch_teeth_blemish,
        retouch_teeth_edge,
        teeth_white,
        teeth_brightness,
        teeth_desaturation,
        eye_bright,
        eye_bright_white,
        eye_bright_highlight,
        eye_bright_pupil,
        retouch_eye_redness,
        eye_red,
        retouch_glasses_glare,
        retouch_eyelid,
        retouch_eyelid_style,
        retouch_eyelid_width,
        retouch_eyelid_length,
        retouch_eyelid_medial_height,
        retouch_eyelid_lateral_height,
        retouch_eyelid_medial_length,
        retouch_eyelid_lateral_length,
        retouch_hand_veins,
        retouch_hand_neutral,
        retouch_foot_veins,
        retouch_hair_part,
        retouch_hair_remove,
        retouch_hair_remove_bg,
        retouch_hair_remove_person,
        retouch_hair_strand,
        retouch_hair_flyaway,
        retouch_hair_smooth,
        retouch_hair_remove_frizzy,
        retouch_hair_gloss,
        retouch_hair_gray,
        retouch_hair_color_unify,
    ]
);

scalar_family!(
    relight_changes,
    copy_relight_scalars,
    [
        relight_amount,
        relight_ambient,
        relight_bg_dim,
        relight_delight,
        relight_sss,
        relight_normal_strength,
        relight_ao,
    ]
);

pub fn count_beauty_skin_diffs(src: &AdjustParams, base: &AdjustParams) -> usize {
    let changed = skin_changes(src, base);
    if !src.is_relight_active() && !base.is_relight_active() {
        return changed;
    }
    changed
        + relight_changes(src, base)
        + usize::from(src.relight_enabled != base.relight_enabled)
        + usize::from(src.relight_preset != base.relight_preset)
        + usize::from(src.relight_lights != base.relight_lights)
}

/// Copy color samples with their controlling amount. The destination supplies its face anchor.
pub fn copy_beauty_skin(dst: &mut AdjustParams, src: &AdjustParams) {
    copy_skin_scalars(dst, src);
    (dst.skin_picker_r, dst.skin_picker_g, dst.skin_picker_b) =
        (src.skin_picker_r, src.skin_picker_g, src.skin_picker_b);
    copy_relight_scalars(dst, src);
    dst.relight_enabled = src.relight_enabled;
    dst.relight_preset = src.relight_preset;
    dst.relight_active_slot = src.relight_active_slot;
    dst.relight_lights = src.relight_lights;
}

scalar_family!(
    makeup_changes,
    copy_cosmetics,
    [
        stereo_highlight,
        stereo_shadow,
        brow_enhance,
        eye_makeup_enhance,
        eye_makeup_sat,
        eye_makeup_luma,
        eye_makeup_stereo,
        lip_enhance,
        lip_sat,
        lip_luma,
        lip_stereo,
        silkworm,
        retouch_makeup_removal,
        eyelight_preset,
        eyelight_amount,
        eyelight_left,
        eyelight_right,
        eyelight_rotation,
        eyelight_offset_x,
        eyelight_offset_y,
        eyelight_flip,
        hair_color_preset,
        hair_color_amount,
    ]
);

scalar_family!(
    legacy_makeup_changes,
    copy_legacy_makeup,
    [
        makeup_theme,
        makeup_theme_amount,
        makeup_lip_color,
        makeup_lip_amount,
        makeup_blush_color,
        makeup_blush_amount,
        makeup_contact_preset,
        makeup_contact_amount,
    ]
);

pub fn count_beauty_makeup_diffs(src: &AdjustParams, base: &AdjustParams) -> usize {
    makeup_changes(src, base)
        + legacy_makeup_changes(src, base)
        + usize::from(src.eyelight_rotation_sides != base.eyelight_rotation_sides)
        + usize::from(src.eyelight_offset_x_sides != base.eyelight_offset_x_sides)
        + usize::from(src.eyelight_offset_y_sides != base.eyelight_offset_y_sides)
        + usize::from(src.eyelight_flip_sides != base.eyelight_flip_sides)
        + usize::from(src.makeup_presets != base.makeup_presets)
        + usize::from(src.hair_color_catalog != base.hair_color_catalog)
}

pub fn copy_beauty_makeup(dst: &mut AdjustParams, src: &AdjustParams) {
    copy_cosmetics(dst, src);
    dst.eyelight_rotation_sides = src.eyelight_rotation_sides;
    dst.eyelight_offset_x_sides = src.eyelight_offset_x_sides;
    dst.eyelight_offset_y_sides = src.eyelight_offset_y_sides;
    dst.eyelight_flip_sides = src.eyelight_flip_sides;
    dst.hair_color_catalog = src.hair_color_catalog;
    dst.makeup_presets = src.makeup_presets;
    if src.makeup_presets.is_some() {
        copy_legacy_makeup(dst, &AdjustParams::default());
    } else {
        copy_legacy_makeup(dst, src);
    }
}

scalar_family!(
    reshape_changes,
    copy_reshape_scalars,
    [
        face_slim,
        face_slim_left,
        face_slim_right,
        face_fluency,
        face_small,
        v_face,
        v_face_left,
        v_face_right,
        temple,
        temple_left,
        temple_right,
        face_width,
        face_width_left,
        face_width_right,
        quangu,
        quangu_left,
        quangu_right,
        hegu,
        hegu_left,
        hegu_right,
        chin_len,
        chin_sharp,
        chin_sharp_left,
        chin_sharp_right,
        chin_tuck,
        dianxiaba,
        shouxiaba,
        philtrum,
        mid_face,
        lower_face,
        short_face,
        hairline,
        forehead_width,
        forehead_height,
        face3d_pitch,
        face3d_yaw,
        face3d_roll,
        eye_size,
        eye_size_left,
        eye_size_right,
        pupil_size,
        pupil_size_left,
        pupil_size_right,
        eye_height,
        eye_height_left,
        eye_height_right,
        eye_width,
        eye_width_left,
        eye_width_right,
        eye_dist,
        eye_pos,
        eye_pos_left,
        eye_pos_right,
        eye_corner_in,
        eye_corner_in_left,
        eye_corner_in_right,
        eye_corner_out,
        eye_corner_out_left,
        eye_corner_out_right,
        eye_lid_down,
        eye_lid_down_left,
        eye_lid_down_right,
        eye_tilt,
        eye_tilt_left,
        eye_tilt_right,
        eye_sym,
        eye_sym_hori,
        eye_sym_size,
        eye_sym_ref,
        brow_thick,
        brow_thick_left,
        brow_thick_right,
        brow_tilt,
        brow_tilt_left,
        brow_tilt_right,
        brow_height,
        brow_height_left,
        brow_height_right,
        brow_dist,
        brow_shape,
        brow_shape_left,
        brow_shape_right,
        brow_len,
        brow_len_left,
        brow_len_right,
        brow_tail,
        brow_tail_left,
        brow_tail_right,
        nose_size,
        nose_len,
        nose_bridge,
        nose_root,
        nose_wing,
        nose_tip,
        nose_shift,
        mouth_size,
        mouth_width,
        mouth_pos,
        mouth_shift,
        mouth_m,
        mouth_tilt,
        upper_lip,
        lower_lip,
        sym_liquify,
        smile,
        smile_3d,
        gum_reduce,
        gum_reduce_left,
        gum_reduce_right,
        hair_crown,
        hair_crown_top,
        hair_volume,
        hair_volume_left,
        hair_volume_right,
        body_slim,
        body_slim_inc,
        body_fluency,
        body_height,
        upper_body_len,
        waist_len,
        long_legs,
        long_legs_thigh,
        long_legs_calf,
        thigh,
        calf,
        little_head,
        neck_len,
        slim_neck,
        swan_neck,
        right_shoulder,
        right_shoulder_left,
        right_shoulder_right,
        shoulder_width,
        shoulder_width_left,
        shoulder_width_right,
        slim_arm,
        chest_enlarge,
        chest_lift,
        slim_waist,
        hips,
        pregnant_protect,
        body_bg_protect,
    ]
);

// Missing side overrides are distinct from explicit zero in the editable document.
macro_rules! reshape_overrides {
    ($($field:ident),+ $(,)?) => {
        pub fn count_beauty_reshape_diffs(src: &AdjustParams, base: &AdjustParams) -> usize {
            reshape_changes(src, base) + usize::from($(src.$field != base.$field)||+)
        }
        pub fn copy_beauty_reshape(dst: &mut AdjustParams, src: &AdjustParams) {
            copy_reshape_scalars(dst, src);
            $(dst.$field = src.$field;)+
        }
    };
}

reshape_overrides!(
    reshape_sides_version,
    eye_dist_left,
    eye_dist_right,
    brow_dist_left,
    brow_dist_right,
    forehead_width_left,
    forehead_width_right,
    forehead_height_left,
    forehead_height_right,
);
