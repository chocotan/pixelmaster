use super::{
    workspace::{BatchUndo, CopiedSettings, SyncGroups},
    *,
};
use crate::style::{shortcut_label, COMMAND_KEY};
use crate::{filmstrip::BatchScope, library::widgets::Palette};
use anyhow::Context;
use pm_engine::{
    presets::EditPreset,
    project::{sync_local_masks, LocalMaskSyncReport, MaskSyncMode},
    AdjustParams,
};

/// Per-group modified parameter counts on a source photo, compared against its file-type baseline.
#[derive(Clone, Default)]
struct GroupCounts {
    white_balance: usize,
    color: usize,
    tone: usize,
    curves: usize,
    global: usize,
    local_masks: usize,
    local_masks_syncable: usize,
    local_masks_skipped: usize,
    local_masks_person_skipped: usize,
    local_masks_skipped_names: Vec<String>,
    beauty_skin: usize,
    beauty_makeup: usize,
    beauty_reshape: usize,
}

impl GroupCounts {
    fn default_safe_selection(&self) -> SyncGroups {
        let mut g = SyncGroups {
            white_balance: self.white_balance > 0,
            color: self.color > 0,
            tone: self.tone > 0,
            curves: self.curves > 0,
            global: self.global > 0,
            local_masks: self.local_masks_syncable > 0,
            beauty_skin: self.beauty_skin > 0,
            beauty_makeup: self.beauty_makeup > 0,
            // Reshape/body warps stay opt-in by default so different faces/angles are never blindly distorted.
            beauty_reshape: false,
        };
        if !g.any() && self.beauty_reshape == 0 && self.local_masks == 0 {
            // Source has no edits at all: allow quick reset-sync across global adjust groups.
            g.white_balance = true;
            g.color = true;
            g.tone = true;
            g.curves = true;
            g.global = true;
        }
        g
    }

    fn has_unmodified_checked(&self, selected: SyncGroups) -> bool {
        (selected.white_balance && self.white_balance == 0)
            || (selected.color && self.color == 0)
            || (selected.tone && self.tone == 0)
            || (selected.curves && self.curves == 0)
            || (selected.global && self.global == 0)
            || (selected.local_masks && self.local_masks == 0)
            || (selected.beauty_skin && self.beauty_skin == 0)
            || (selected.beauty_makeup && self.beauty_makeup == 0)
            || (selected.beauty_reshape && self.beauty_reshape == 0)
    }
}

fn is_raw_path(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "arw"
                    | "cr2"
                    | "cr3"
                    | "nef"
                    | "nrw"
                    | "dng"
                    | "orf"
                    | "raf"
                    | "rw2"
                    | "pef"
                    | "srw"
                    | "x3f"
                    | "erf"
                    | "kdc"
                    | "mrw"
                    | "raw"
                    | "rwl"
                    | "iiq"
            )
        })
}

fn f32_diff(a: f32, b: f32) -> bool {
    (a - b).abs() > 0.001
}

macro_rules! count_diffs {
    ($src:expr, $base:expr, [$($field:ident),* $(,)?]) => {{
        let mut n = 0usize;
        $(if f32_diff($src.$field, $base.$field) { n += 1; })*
        n
    }};
}

macro_rules! copy_fields {
    ($dst:expr, $src:expr, [$($field:ident),* $(,)?]) => {{
        $($dst.$field = $src.$field;)*
    }};
}

fn count_beauty_skin_diffs(s: &AdjustParams, b: &AdjustParams) -> usize {
    count_diffs!(
        s,
        b,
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
            retouch_hair_gloss,
            retouch_hair_gray,
            retouch_hair_color_unify,
            retouch_clothes_coarse,
            retouch_clothes_top_coarse,
            retouch_clothes_bottom_coarse,
            retouch_clothes_detail,
            retouch_clothes_top_detail,
            retouch_clothes_bottom_detail,
        ]
    )
}

fn copy_beauty_skin(dst: &mut AdjustParams, src: &AdjustParams) {
    // Deliberately excludes `active_face`, `skin_texture_overrides` (face-ID bound),
    // retired `retouch_eyelid_tape*`, and legacy fields.
    copy_fields!(
        dst,
        src,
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
            skin_picker_r,
            skin_picker_g,
            skin_picker_b,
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
            retouch_hair_gloss,
            retouch_hair_gray,
            retouch_hair_color_unify,
            retouch_clothes_coarse,
            retouch_clothes_top_coarse,
            retouch_clothes_bottom_coarse,
            retouch_clothes_detail,
            retouch_clothes_top_detail,
            retouch_clothes_bottom_detail,
        ]
    );
}

fn count_beauty_makeup_diffs(s: &AdjustParams, b: &AdjustParams) -> usize {
    let mut n = count_diffs!(
        s,
        b,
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
    if s.makeup_presets != b.makeup_presets {
        n += 1;
    }
    n
}

fn copy_beauty_makeup(dst: &mut AdjustParams, src: &AdjustParams) {
    copy_fields!(
        dst,
        src,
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
            hair_color_catalog,
            hair_color_preset,
            hair_color_amount,
        ]
    );
    // Preserve MakeupPresetsV2 vs legacy makeup mutual exclusion so SDK never fails validation.
    if let Some(v2) = src.makeup_presets {
        dst.makeup_presets = Some(v2);
        dst.makeup_theme = 0.;
        dst.makeup_theme_amount = 0.;
        dst.makeup_lip_color = 0.;
        dst.makeup_lip_amount = 0.;
        dst.makeup_blush_color = 0.;
        dst.makeup_blush_amount = 0.;
        dst.makeup_contact_preset = 0.;
        dst.makeup_contact_amount = 0.;
    } else {
        dst.makeup_presets = None;
        copy_fields!(
            dst,
            src,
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
    }
}

fn count_beauty_reshape_diffs(s: &AdjustParams, b: &AdjustParams) -> usize {
    let mut n = count_diffs!(
        s,
        b,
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
            shoulder_width,
            slim_arm,
            chest_enlarge,
            chest_lift,
            slim_waist,
            hips,
            pregnant_protect,
            body_bg_protect,
        ]
    );
    if s.has_reshape_sides() != b.has_reshape_sides()
        || s.eye_dist_left != b.eye_dist_left
        || s.eye_dist_right != b.eye_dist_right
        || s.brow_dist_left != b.brow_dist_left
        || s.brow_dist_right != b.brow_dist_right
        || s.forehead_width_left != b.forehead_width_left
        || s.forehead_width_right != b.forehead_width_right
        || s.forehead_height_left != b.forehead_height_left
        || s.forehead_height_right != b.forehead_height_right
    {
        n += 1;
    }
    n
}

fn copy_beauty_reshape(dst: &mut AdjustParams, src: &AdjustParams) {
    copy_fields!(
        dst,
        src,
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
            reshape_sides_version,
            eye_dist_left,
            eye_dist_right,
            brow_dist_left,
            brow_dist_right,
            forehead_width_left,
            forehead_width_right,
            forehead_height_left,
            forehead_height_right,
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
            shoulder_width,
            slim_arm,
            chest_enlarge,
            chest_lift,
            slim_waist,
            hips,
            pregnant_protect,
            body_bg_protect,
        ]
    );
}

fn classify_edit_key(key: &str) -> u8 {
    match key {
        "kelvin" | "temperature" | "tint" => 4, // white_balance
        "vibrance" | "saturation" | "hsl" | "bwEnabled"
        | "bwMix" | "colorGrading" | "gradingBlending" | "gradingBalance" | "pointCount"
        | "pointColors" | "calibRh" | "calibRs" | "calibGh" | "calibGs" | "calibBh"
        | "calibBs" | "profileId" | "profileAmount"
        | "creativeLookId" | "creativeLookStrength" | "creativeLookIlluminant"
        | "globalLutId" | "globalLutStrength" | "globalLutColorSpace"
        | "colorMatchStrength" | "colorMatchTone" | "colorMatchColor" | "colorMatchSkinProtect" => 0, // color
        "exposure" | "contrast" | "brightness" | "highlights" | "shadows" | "whites"
        | "blacks" | "clarity" | "dehaze" | "levelsInBlack" | "levelsInWhite"
        | "levelsGamma" | "levelsOutBlack" | "levelsOutWhite" => 1, // tone
        k if k.starts_with("hdr") || k.starts_with("sdr") => 1, // tone
        k if k == "applyCurve" || k.starts_with("parametric") => 2, // curves
        // Never blindly shift target geometry via lens auto-crop/profile or hidden portraitBlur.
        "distortion" | "lensProfileMode" | "lensDistortionAmount" | "lensTcaAmount"
        | "lensVignetteAmount" | "lensAutoCrop" | "portraitBlur" => 255,
        _ => 3, // global detail & effects
    }
}

fn measure_source_groups(source: &PhotoEntry) -> GroupCounts {
    let base = PhotoEntry::new(source.path.clone());
    let mut counts = GroupCounts {
        beauty_skin: count_beauty_skin_diffs(&source.params, &base.params),
        beauty_makeup: count_beauty_makeup_diffs(&source.params, &base.params),
        beauty_reshape: count_beauty_reshape_diffs(&source.params, &base.params),
        ..Default::default()
    };
    if let (Ok(src_preset), Ok(base_preset)) = (
        EditPreset::capture("s".into(), source.params, source.curves.clone()),
        EditPreset::capture("b".into(), base.params, base.curves.clone()),
    ) {
        for (key, val) in &src_preset.adjustments {
            if base_preset.adjustments.get(key) != Some(val) {
                match classify_edit_key(key) {
                    0 => counts.color += 1,
                    1 => counts.tone += 1,
                    2 => counts.curves += 1,
                    3 => counts.global += 1,
                    4 => counts.white_balance += 1,
                    _ => {}
                }
            }
        }
    }
    if source.global_lut_path().is_some()
        || source.color_match_ref_path().is_some()
        || source.params.color_match_stats.is_active()
    {
        counts.color += 1;
    }
    if source.curves != base.curves {
        counts.curves += 1;
    }
    counts.local_masks = crate::masks::Masks::layer_count(source);
    if counts.local_masks > 0 {
        let mut probe = PhotoEntry::new(source.path.clone());
        let report = sync_local_masks(source, &mut probe, MaskSyncMode::Replace);
        counts.local_masks_syncable = report.synced_ai_records + report.synced_custom_slots;
        counts.local_masks_skipped = report.skipped_brushed_slots;
        counts.local_masks_person_skipped = report.skipped_person_specific;
        counts.local_masks_skipped_names = report.skipped_names;
    }
    counts
}

fn build_filtered_preset(
    name: &str,
    params: AdjustParams,
    curves: pm_engine::project::CurveBank,
    groups: SyncGroups,
) -> Result<Option<EditPreset>> {
    if !(groups.white_balance || groups.color || groups.tone || groups.curves || groups.global) {
        return Ok(None);
    }
    let mut preset = EditPreset::capture(name.into(), params, curves)?;
    preset.adjustments.retain(|key, _| match classify_edit_key(key) {
        0 => groups.color,
        1 => groups.tone,
        2 => groups.curves,
        3 => groups.global,
        4 => groups.white_balance,
        _ => false,
    });
    Ok(Some(preset))
}

fn apply_sync_to_photo(
    photo: &mut PhotoEntry,
    preset: Option<&EditPreset>,
    src: &PhotoEntry,
    src_is_raw: bool,
    groups: SyncGroups,
    mask_mode: MaskSyncMode,
) -> Result<Option<LocalMaskSyncReport>> {
    let src_params = &src.params;
    let dst_is_raw = is_raw_path(&photo.path);
    let orig_kelvin = photo.params.kelvin;
    let orig_color_noise = photo.params.color_noise;
    if let Some(preset) = preset {
        let (params, curves) = preset
            .apply(photo.params)
            .with_context(|| photo.path.display().to_string())?;
        photo.params = params;
        if groups.white_balance && src_is_raw != dst_is_raw {
            // Prevent RAW<->JPEG Kelvin mismatch when batch syncing across mixed formats.
            photo.params.kelvin = orig_kelvin;
        }
        if groups.color {
            // Keep the destination's RAW profile.
            if photo.dcp_profile_path().is_some() {
                photo.params.profile_id = 0.;
            }
            photo.set_global_lut_path(src.global_lut_path());
            photo.set_color_match_ref_path(src.color_match_ref_path());
            photo.params.color_match_stats = src_params.color_match_stats;
        }
        if groups.global && !src_is_raw && dst_is_raw && src_params.color_noise == 0. {
            // Do not let a JPEG source's default 0.0 wipe a RAW destination's chroma denoise.
            photo.params.color_noise = orig_color_noise;
        }
        if groups.curves {
            photo.curves = curves;
        }
    }
    let mask_report = if groups.local_masks {
        Some(sync_local_masks(src, photo, mask_mode))
    } else {
        None
    };
    if groups.beauty_skin {
        copy_beauty_skin(&mut photo.params, src_params);
    }
    if groups.beauty_makeup {
        copy_beauty_makeup(&mut photo.params, src_params);
    }
    if groups.beauty_reshape {
        copy_beauty_reshape(&mut photo.params, src_params);
    }
    Ok(mask_report)
}

impl Desktop {
    pub(super) fn reset_global(&mut self) {
        let Some(photo) = self.photo() else { return };
        let base = PhotoEntry::new(photo.path.clone());
        match EditPreset::capture("重置全局调整".into(), base.params, base.curves) {
            Ok(p) => self.apply_preset(&p, true),
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    pub(super) fn reset_beauty(&mut self) {
        if self.editor.is_modal_busy()
            || self.photo().is_none()
            || self.editor.activity.is_composing()
        {
            return;
        }
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
        if !crate::beauty::Panel::reset_all(&mut photo.params) {
            return;
        }
        self.editor.edit += 1;
        self.editor.gesture = true;
        self.commit(Some("重置人像美颜"));
        if self.error.is_none() {
            self.notify(shortcut_label("已重置人像美颜 · Ctrl+Z 可撤销"));
        }
    }

    pub(super) fn apply_preset(&mut self, preset: &EditPreset, reset: bool) {
        if self.editor.is_modal_busy()
            || self.photo().is_none()
            || self.editor.activity.is_composing()
        {
            return;
        }
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let photo = &mut self.doc.as_mut().unwrap().project.photos[self.editor.index];
        match preset.apply(photo.params) {
            Ok((params, curves)) => {
                photo.params = params;
                photo.curves = curves;
                if reset {
                    photo.set_dcp_profile_path(None);
                    photo.set_lens_profile_override(None);
                    photo.params.keystone_v = 0.;
                    photo.params.keystone_h = 0.;
                    photo.params.ai_denoise_amount = 0.;
                } else if photo.dcp_profile_path().is_some() {
                    photo.params.profile_id = 0.;
                }
                self.editor.edit += 1;
                self.editor.gesture = true;
                self.commit(Some(&preset.name));
                if self.error.is_none() {
                    self.notify(if reset {
                        shortcut_label("已重置全局调整 · Ctrl+Z 可撤销")
                    } else {
                        crate::i18n::tr("预设已应用").to_owned()
                    });
                }
            }
            Err(e) => {
                self.error = Some(if crate::i18n::is_en() {
                    format!("Failed to apply preset · {e:#}")
                } else {
                    format!("应用预设失败 · {e:#}")
                });
            }
        }
    }

    pub(super) fn copy_settings(&mut self) {
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let Some(source) = self.photo() else { return };
        let counts = measure_source_groups(source);
        let mut groups = counts.default_safe_selection();
        if !groups.any() && counts.beauty_reshape > 0 {
            groups.beauty_reshape = true;
        }
        if counts.white_balance == 0
            && counts.color == 0
            && counts.tone == 0
            && counts.curves == 0
            && counts.global == 0
            && counts.local_masks == 0
            && counts.beauty_skin == 0
            && counts.beauty_makeup == 0
            && counts.beauty_reshape == 0
        {
            self.notify(crate::i18n::tr("当前照片暂无已修改参数可复制"));
            return;
        }
        let labels = groups.summary_labels();
        let summary = labels.join(" · ");
        self.workspace.copied = Some(CopiedSettings {
            source_is_raw: is_raw_path(&source.path),
            params: source.params,
            curves: source.curves.clone(),
            local_curves: source.local_curves.clone(),
            local_pro_grading: source.local_pro_grading(),
            global_lut_path: source.global_lut_path().map(str::to_owned),
            color_match_ref_path: source.color_match_ref_path().map(str::to_owned),
            local_masks: source.local_masks.clone(),
            mask_mode: self.workspace.sync_mask_mode,
            groups,
            summary: summary.clone(),
        });
        self.notify(if crate::i18n::is_en() {
            format!("Copied settings ({summary}) · {COMMAND_KEY}+Shift+V to paste")
        } else {
            format!("已复制参数（{summary}）· {COMMAND_KEY}+Shift+V 粘贴")
        });
    }

    pub(super) fn paste_settings(&mut self) {
        if self.editor.is_modal_busy() || self.editor.activity.is_composing() {
            self.notify(crate::i18n::tr("请先完成当前工具操作再粘贴参数"));
            return;
        }
        let Some(copied) = self.workspace.copied.clone() else {
            self.notify(shortcut_label("剪贴板暂无参数，请先按 Ctrl+Shift+C 复制"));
            return;
        };
        let Some(total) = self.doc.as_ref().map(|d| d.project.photos.len()) else {
            return;
        };
        let targets = self.strip.action_targets(self.editor.index, total);
        if targets.is_empty() {
            return;
        }
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let toast_prefix = if crate::i18n::is_en() {
            format!("Pasted settings ({})", copied.summary)
        } else {
            format!("已粘贴参数（{}）", copied.summary)
        };
        let mut src_photo = PhotoEntry::new(std::path::PathBuf::new());
        src_photo.params = copied.params;
        src_photo.curves = copied.curves;
        src_photo.local_curves = copied.local_curves;
        src_photo.set_local_pro_grading(copied.local_pro_grading);
        src_photo.set_global_lut_path(copied.global_lut_path.as_deref());
        src_photo.set_color_match_ref_path(copied.color_match_ref_path.as_deref());
        src_photo.local_masks = copied.local_masks;
        if let Err(err) = self.apply_batch_params(
            &targets,
            "粘贴参数",
            &src_photo,
            copied.source_is_raw,
            copied.groups,
            copied.mask_mode,
            &toast_prefix,
        ) {
            self.error = Some(if crate::i18n::is_en() {
                format!("Failed to paste settings · {err:#}")
            } else {
                format!("粘贴参数失败 · {err:#}")
            });
        }
    }

    pub(super) fn undo_last_batch_sync(&mut self) {
        if self.tool_in_progress() || self.editor.masks.dragging() {
            self.notify(crate::i18n::tr("请先完成当前工具操作再撤销"));
            return;
        }
        let Some(undo) = self.workspace.last_batch_undo.take() else {
            return;
        };
        let Some(doc) = self.doc.as_mut() else { return };
        let mut undone = 0usize;
        let mut active_changed = false;
        for (idx, expected_cursor) in undo.entries {
            let Some(photo) = doc.project.photos.get_mut(idx) else {
                continue;
            };
            if photo.history.cursor() == expected_cursor && photo.history.can_undo() {
                if let Some(snapshot) = photo.apply_history(HistoryAction::Undo) {
                    undone += 1;
                    if idx == self.editor.index {
                        self.editor.committed = Some(snapshot);
                        active_changed = true;
                    }
                }
            }
        }
        if active_changed {
            self.editor.edit += 1;
            self.editor.restore_tools = true;
            self.editor.sync_tools = true;
            self.editor.canvas.original = false;
            self.error = None;
        }
        if undone > 0 {
            self.modified += undone as u64;
            let detail = if crate::i18n::is_en() {
                format!("Undid {} · restored {undone} photo(s)", crate::i18n::tr_str(&undo.label))
            } else {
                format!("已撤销{} · 恢复 {undone} 张", undo.label)
            };
            self.workspace.tasks.mark_sync_undone(undo.id, detail.clone());
            self.notify(detail);
        } else {
            self.workspace.tasks.mark_sync_undone(
                undo.id,
                crate::i18n::tr("目标照片已有后续编辑，无法撤销").into(),
            );
            self.notify(crate::i18n::tr("目标照片已有后续编辑，无法自动批量撤销"));
        }
    }

    pub(super) fn dialogs(&mut self, ctx: &egui::Context) {
        let p = Palette::get(ctx);
        if !self.dialog_open()
            && !crate::widgets::editing_text(ctx)
            && self.workspace.details
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
        {
            self.workspace.details = false;
        }
        self.details(ctx);
        self.task_center_popover(ctx);
        self.shortcuts_dialog(ctx, p);
        self.workspace.diagnostics.show(ctx, p);
        self.remove_photo(ctx, p);
        self.sync_dialog(ctx, p);
        self.save_preset(ctx, p);
        self.preset_picker(ctx);
    }

    fn shortcuts_dialog(&mut self, ctx: &egui::Context, p: Palette) {
        if !self.workspace.shortcuts_help {
            return;
        }
        let close_key = ctx.input_mut(|i| {
            i.consume_key(egui::Modifiers::NONE, egui::Key::Questionmark)
                || i.consume_key(egui::Modifiers::SHIFT, egui::Key::Questionmark)
                || i.consume_key(egui::Modifiers::SHIFT, egui::Key::Slash)
                || i.consume_key(egui::Modifiers::NONE, egui::Key::F1)
        });
        let mut close_clicked = false;
        let modal = p.dialog(egui::Id::new("shortcuts-help")).show(ctx, |ui| {
            ui.set_width(if crate::i18n::is_en() { 640. } else { 560. });
            ui.spacing_mut().item_spacing = egui::vec2(12., 8.);
            ui.heading(crate::i18n::tr("快捷键"));
            ui.separator();
            let groups: [(&str, &[(&str, &str)]); 4] = [
                (
                    "对比与画布",
                    &[
                        ("\\", "按住对比原图"),
                        ("Y", "切换分屏对比"),
                        ("双击画布", "指针处切换 100% / 适应窗口"),
                        ("滚轮 / 空格+拖动", "光标缩放 / 平移画布"),
                        ("Ctrl + 0 / 1 / 2", "适应窗口 / 100% / 200%"),
                        ("Ctrl + + / -", "逐步放大 / 缩小"),
                    ],
                ),
                (
                    "选片与滑块",
                    &[
                        ("1 – 5 / 0", "评星 1–5 星 / 清除星级"),
                        ("P / X / U", "入选 / 淘汰 / 待定"),
                        ("← / → (图库 ↑/↓)", "切换照片（图库 Enter 精修）"),
                        ("Ctrl + A / Esc", "全选可见照片 / 取消多选"),
                        ("双击滑块 / Shift+拖", "归零复位 / 0.1× 精细微调"),
                        ("Tab", "收起 / 展开右侧属性栏"),
                    ],
                ),
                (
                    "工具与蒙版",
                    &[
                        ("C", "进入 / 退出构图裁剪"),
                        ("O", "局部蒙版红膜开关"),
                        ("[ / ]", "缩小 / 放大画笔尺寸"),
                        ("Shift + [ / ]", "调整液化压力 / 羽化"),
                        ("Alt + 点击 / 拖动", "图章取样 / 液化反向"),
                        ("Enter / Esc", "应用 / 取消当前工具"),
                    ],
                ),
                (
                    "同步、历史与导出",
                    &[
                        ("Ctrl + Z / Shift+Z", "撤销 / 重做"),
                        ("Ctrl + Shift + C / V", "复制 / 粘贴参数到已选"),
                        ("Ctrl + Shift + S", "批量同步配置（含人像美颜）"),
                        ("Ctrl + E", "导出弹窗（Enter 立即导出）"),
                        ("Ctrl + Shift + E", "沿用上次设置一键快速导出"),
                        ("Ctrl + S / Ctrl + O", "保存项目 / 导入照片"),
                    ],
                ),
            ];
            let col_w = if crate::i18n::is_en() { 308. } else { 268. };
            let key_w = if crate::i18n::is_en() { 138. } else { 124. };
            for pair in groups.chunks(2) {
                ui.horizontal_top(|ui| {
                    for &(title, rows) in pair {
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            ui.colored_label(p.accent, crate::i18n::tr(title));
                            ui.add_space(2.);
                            for &(keys, desc) in rows {
                                ui.horizontal(|ui| {
                                    ui.add_sized(
                                        [key_w, 20.],
                                        egui::Label::new(
                                            egui::RichText::new(shortcut_label(keys))
                                                .monospace()
                                                .size(11.)
                                                .color(p.text),
                                        ),
                                    );
                                    ui.colored_label(p.secondary, crate::i18n::tr(desc));
                                });
                            }
                        });
                    }
                });
                ui.add_space(4.);
            }
            ui.separator();
            let (bar, _) = ui.allocate_exact_size(
                egui::vec2(ui.available_width(), 32.),
                egui::Sense::hover(),
            );
            let btn = bar.with_min_x(bar.right() - 88.);
            if p.button(ui, btn, "关闭", true, 6, true).clicked() {
                close_clicked = true;
            }
        });
        if close_key || close_clicked || modal.should_close() {
            self.workspace.shortcuts_help = false;
        }
    }

    fn sync_to(&mut self, targets: &[usize]) -> Result<()> {
        self.workspace.deferred_commit_at = None;
        self.commit(None);
        let src_photo = self
            .photo()
            .ok_or_else(|| anyhow::anyhow!(crate::i18n::tr("没有选中照片")))?
            .clone();
        let src_is_raw = is_raw_path(&src_photo.path);
        let groups = self.workspace.sync_groups;
        let mask_mode = self.workspace.sync_mask_mode;
        anyhow::ensure!(
            !targets.is_empty() && groups.any(),
            "{}",
            crate::i18n::tr("请先选择同步目标和调整项")
        );
        for &i in targets {
            anyhow::ensure!(
                i != self.editor.index,
                "{}",
                crate::i18n::tr("同步目标包含源片")
            );
        }
        let summary = groups.summary_labels().join(" · ");
        let toast_prefix = if crate::i18n::is_en() {
            format!("Batch Sync · {summary}")
        } else {
            format!("批量同步 · {summary}")
        };
        self.apply_batch_params(
            targets,
            "同步调整",
            &src_photo,
            src_is_raw,
            groups,
            mask_mode,
            &toast_prefix,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_batch_params(
        &mut self,
        targets: &[usize],
        history_label: &str,
        src: &PhotoEntry,
        src_is_raw: bool,
        groups: SyncGroups,
        mask_mode: MaskSyncMode,
        toast_prefix: &str,
    ) -> Result<()> {
        let preset = build_filtered_preset(history_label, src.params, src.curves.clone(), groups)?;
        let photos = &mut self
            .doc
            .as_mut()
            .context(crate::i18n::tr("工程已关闭"))?
            .project
            .photos;
        // Stage the complete edit before publishing any of it.
        let mut changes = Vec::new();
        let mut sample_report: Option<LocalMaskSyncReport> = None;
        let mut total_dropped_cap = 0usize;
        for &i in targets {
            let mut photo = photos
                .get(i)
                .context(crate::i18n::tr("目标照片已移除"))?
                .clone();
            let before = photo.editor_snapshot();
            if let Some(report) =
                apply_sync_to_photo(&mut photo, preset.as_ref(), src, src_is_raw, groups, mask_mode)?
            {
                total_dropped_cap += report.dropped_capacity_slots;
                if sample_report.is_none() {
                    sample_report = Some(report);
                }
            }
            let after = photo.editor_snapshot();
            if photo
                .history
                .record(before, after, Some(history_label))
                .with_context(|| photo.path.display().to_string())?
            {
                let cursor = photo.history.cursor();
                changes.push((i, cursor, photo));
            }
        }
        let changed = changes.len();
        let mut undo_entries = Vec::with_capacity(changed);
        let mut active_updated = false;
        for (i, cursor, photo) in changes {
            if i == self.editor.index {
                self.editor.committed = Some(photo.editor_snapshot());
                active_updated = true;
            }
            photos[i] = photo;
            undo_entries.push((i, cursor));
        }
        if active_updated {
            self.editor.edit += 1;
            self.editor.restore_tools = true;
            self.editor.sync_tools = true;
            self.editor.canvas.original = false;
            self.error = None;
        }
        self.modified += changed as u64;
        let mask_note = sample_report.as_ref().and_then(|r| {
            let skipped = r.skipped_brushed_slots + r.skipped_person_specific;
            let synced = r.synced_ai_records + r.synced_custom_slots;
            let hybrid = r.stripped_hybrid_slots;
            if hybrid > 0 {
                Some(if crate::i18n::is_en() {
                    format!(" · {synced} dynamic AI mask(s) synced; {hybrid} hybrid mask(s) stripped hand brushes & recomputed AI base")
                } else {
                    format!(" · 已动态同步 {synced} 个蒙版，其中 {hybrid} 个混合蒙版已剥离手绘笔触并保留/重算 AI 基础")
                })
            } else if skipped > 0 && synced > 0 {
                Some(if crate::i18n::is_en() {
                    format!(" · {synced} AI/range mask(s) synced dynamically, {skipped} hand-brushed/photo-bound skipped")
                } else {
                    format!(" · 已动态同步 {synced} 个语义/范围蒙版，跳过 {skipped} 个手绘/单人蒙版")
                })
            } else if skipped > 0 {
                Some(if crate::i18n::is_en() {
                    format!(" · Skipped {skipped} hand-brushed/photo-bound mask(s)")
                } else {
                    format!(" · 已跳过 {skipped} 个手绘/单人蒙版")
                })
            } else if total_dropped_cap > 0 {
                Some(if crate::i18n::is_en() {
                    format!(" · {total_dropped_cap} mask(s) skipped (32-slot limit reached)")
                } else {
                    format!(" · {total_dropped_cap} 个蒙版因目标已达 32 槽上限未追加")
                })
            } else {
                None
            }
        });
        let suffix = mask_note.as_deref().unwrap_or("");
        if changed > 0 && (targets.len() > 1 || !active_updated) {
            let undo_id = self.workspace.tasks.next_undo_id();
            self.workspace.last_batch_undo = Some(BatchUndo {
                id: undo_id,
                label: history_label.to_owned(),
                entries: undo_entries,
            });
            let detail = if crate::i18n::is_en() {
                format!("Updated {changed}/{}{suffix}", targets.len())
            } else {
                format!("已完成 {changed}/{} 张{suffix}", targets.len())
            };
            if mask_note.is_some() {
                self.notify(detail.clone());
            }
            self.workspace
                .tasks
                .push_sync(toast_prefix.to_owned(), detail, Some(undo_id));
        } else if changed > 0 {
            let detail = if crate::i18n::is_en() {
                format!("Updated {changed} photo(s){suffix}")
            } else {
                format!("已完成 {changed} 张{suffix}")
            };
            if mask_note.is_some() {
                self.notify(detail.clone());
            }
            self.workspace
                .tasks
                .push_sync(toast_prefix.to_owned(), detail, None);
        } else {
            let detail = if crate::i18n::is_en() {
                format!("All {} target(s) already match — no changes{suffix}", targets.len())
            } else {
                format!("目标 {} 张参数一致，无需更改{suffix}", targets.len())
            };
            if mask_note.is_some() {
                self.notify(detail.clone());
            }
            self.workspace
                .tasks
                .push_sync(toast_prefix.to_owned(), detail, None);
        }
        Ok(())
    }

    fn details(&mut self, ctx: &egui::Context) {
        if self.workspace.details {
            egui::Window::new(crate::i18n::tr("照片和处理信息"))
                .open(&mut self.workspace.details)
                .collapsible(false)
                .show(ctx, |ui| {
                    if let Some(info) = &self.editor.info {
                        ui.label(&info.path);
                        ui.label(format!(
                            "{} × {}     {}    {}    {}",
                            info.width, info.height, info.format, info.camera, info.lens
                        ));
                    }
                    ui.label(if crate::i18n::is_en() {
                        format!(
                            "Source #{}    Edit #{}    Last viewport {:.2} ms",
                            self.editor.source, self.editor.edit, self.editor.sdk_ms
                        )
                    } else {
                        format!(
                            "照片代次 {}    编辑版本 {}    最近一次视口 {:.2} ms",
                            self.editor.source, self.editor.edit, self.editor.sdk_ms
                        )
                    });
                });
        }
    }

    fn remove_photo(&mut self, ctx: &egui::Context, p: Palette) {
        if let Some(i) = self.workspace.remove {
            if self.export.busy()
                && self
                    .doc
                    .as_ref()
                    .is_some_and(|d| d.project.photos.len() == 1)
            {
                self.workspace.remove = None;
                self.export.open = true;
                self.error = Some(
                    crate::i18n::tr("导出期间不能移除最后一张照片，请等待完成或取消导出").into(),
                );
                return;
            }
            let filename = self
                .doc
                .as_ref()
                .and_then(|d| d.project.photos.get(i))
                .and_then(|p| p.path.file_name())
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let mut confirmed = false;
            let modal = p.dialog(egui::Id::new("remove")).show(ctx, |ui| {
                ui.set_width(340.);
                ui.heading(if filename.is_empty() {
                    crate::i18n::tr("从项目移除照片？").into()
                } else if crate::i18n::is_en() {
                    format!("Remove \"{filename}\" from project?")
                } else {
                    format!("从项目移除「{filename}」？")
                });
                ui.label(crate::i18n::tr("只移除项目中的照片及编辑记录，磁盘上的原始文件始终保留。"));
                ui.add_space(6.);
                ui.horizontal(|ui| {
                    if ui.button(crate::i18n::tr("取消")).clicked() {
                        self.workspace.remove = None;
                    }
                    if ui
                        .add_enabled(
                            !self.editor.is_modal_busy(),
                            egui::Button::new(
                                egui::RichText::new(crate::i18n::tr("确认移除")).color(p.danger),
                            ),
                        )
                        .clicked()
                    {
                        confirmed = true;
                    }
                });
                if !self.editor.is_modal_busy()
                    && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter))
                {
                    confirmed = true;
                }
            });
            if confirmed && self.finish_exclusive_activity(true) {
                self.commit(None);
                let doc = self.doc.as_mut().unwrap();
                if i < doc.project.photos.len() {
                    let path = doc.project.photos.remove(i).path;
                    self.workspace.preparation = Default::default();
                    if let Some(key) = path.to_str() {
                        doc.project.meta.remove(key);
                    }
                    let index = self
                        .editor
                        .index
                        .saturating_sub(usize::from(i < self.editor.index))
                        .min(doc.project.photos.len().saturating_sub(1));
                    self.modified += 1;
                    self.strip.removed(i, index, doc.project.photos.len());
                    self.select(index);
                }
                self.workspace.remove = None;
            }
            if modal.should_close() {
                self.workspace.remove = None;
            }
        }
    }

    fn sync_dialog(&mut self, ctx: &egui::Context, p: Palette) {
        if self.workspace.sync {
            let active = self.editor.index;
            let Some((doc, source)) = self
                .doc
                .as_ref()
                .and_then(|doc| doc.project.photos.get(active).map(|source| (doc, source)))
            else {
                self.workspace.sync = false;
                self.workspace.sync_initialized = false;
                self.workspace.sync_hidden = false;
                self.workspace.sync_scope = Default::default();
                self.error =
                    Some(crate::i18n::tr("无法同步 · 当前源片不可用，请重新选择照片").into());
                return;
            };
            let source_name = source
                .path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned();
            let source_path_str = source.path.display().to_string();
            let cur_edit = self.editor.edit;
            let counts_id = egui::Id::new("pm-sync-counts-cache");
            let counts = ctx
                .data(|d| d.get_temp::<(usize, u64, GroupCounts)>(counts_id))
                .filter(|(idx, ed, _)| *idx == active && *ed == cur_edit)
                .map(|(_, _, c)| c)
                .unwrap_or_else(|| {
                    let c = measure_source_groups(source);
                    ctx.data_mut(|d| d.insert_temp(counts_id, (active, cur_edit, c.clone())));
                    c
                });
            let thumbnail = self.strip.cached_thumbnail(&source.path);
            let batch = self.strip.batch(doc, active).excluding_source();
            if !self.workspace.sync_initialized {
                let (scope, include_hidden) = batch.smart_sync_scope();
                self.workspace.sync_scope = scope;
                self.workspace.sync_hidden = include_hidden;
                self.workspace.sync_groups = counts.default_safe_selection();
                self.workspace.sync_initialized = true;
            }
            let mut submit = None;
            let modal = p.dialog(egui::Id::new("sync")).show(ctx, |ui| {
                ui.set_width(496.);
                ui.spacing_mut().item_spacing = egui::vec2(10., 8.);
                ui.heading(crate::i18n::tr("批量同步配置"));
                ui.horizontal(|ui| {
                    if let Some(texture) = thumbnail {
                        let (frame, _) =
                            ui.allocate_exact_size(egui::vec2(72., 48.), egui::Sense::hover());
                        ui.painter().rect_filled(frame, 5, p.stage);
                        let size = texture.size * (frame.size() / texture.size).min_elem();
                        egui::Image::new(texture)
                            .corner_radius(5)
                            .paint_at(ui, egui::Rect::from_center_size(frame.center(), size));
                    }
                    ui.vertical(|ui| {
                        ui.add(
                            egui::Label::new(
                                egui::RichText::new(if crate::i18n::is_en() {
                                    format!("Source · {source_name}")
                                } else {
                                    format!("源片 · {source_name}")
                                })
                                .color(p.text),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&source_path_str);
                        ui.colored_label(p.subtle, batch.selection_label());
                    });
                });
                let previous_scope = self.workspace.sync_scope;
                ui.horizontal_wrapped(|ui| {
                    for scope in BatchScope::SCOPES
                        .into_iter()
                        .filter(|&s| s != BatchScope::Current)
                    {
                        let (count, hidden) = batch.counts(scope);
                        let scope_label = crate::i18n::tr(scope.label());
                        let label = if hidden > 0 {
                            if crate::i18n::is_en() {
                                format!("{scope_label} ({count} · {hidden} hidden)")
                            } else {
                                format!("{scope_label} ({count} · 隐藏 {hidden})")
                            }
                        } else {
                            format!("{scope_label} ({count})")
                        };
                        ui.add_enabled(
                            count > 0,
                            egui::RadioButton::new(self.workspace.sync_scope == scope, label),
                        )
                        .clicked()
                        .then(|| {
                            self.workspace.sync_scope = scope;
                        });
                    }
                });
                if self.workspace.sync_scope != previous_scope {
                    self.workspace.sync_hidden = false;
                }
                let scope = self.workspace.sync_scope;
                let (total, hidden) = batch.counts(scope);
                if hidden > 0 {
                    ui.checkbox(
                        &mut self.workspace.sync_hidden,
                        if crate::i18n::is_en() {
                            format!("Include {hidden} hidden photo(s)")
                        } else {
                            format!("包含 {hidden} 张隐藏照片")
                        },
                    );
                } else {
                    self.workspace.sync_hidden = false;
                }
                let visible = total - hidden;
                let included = if self.workspace.sync_hidden {
                    hidden
                } else {
                    0
                };
                let count = visible + included;
                ui.separator();

                ui.horizontal(|ui| {
                    ui.colored_label(p.secondary, crate::i18n::tr("同步参数组"));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button(crate::i18n::tr("全不选")).clicked() {
                            self.workspace.sync_groups = SyncGroups::default();
                        }
                        if ui.small_button(crate::i18n::tr("全选")).clicked() {
                            self.workspace.sync_groups = SyncGroups::all();
                        }
                        if ui.small_button(crate::i18n::tr("仅选已改")).clicked() {
                            self.workspace.sync_groups = counts.default_safe_selection();
                        }
                    });
                });

                let group_label = |name: &'static str, n: usize| {
                    let name = crate::i18n::tr(name);
                    if n > 0 {
                        egui::RichText::new(format!("{name} ({n})")).color(p.accent)
                    } else if crate::i18n::is_en() {
                        egui::RichText::new(format!("{name} (unchanged)")).color(p.subtle)
                    } else {
                        egui::RichText::new(format!("{name} (未改)")).color(p.subtle)
                    }
                };
                let g = &mut self.workspace.sync_groups;
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(&mut g.white_balance, group_label("白平衡", counts.white_balance));
                    ui.checkbox(&mut g.color, group_label("颜色", counts.color));
                    ui.checkbox(&mut g.tone, group_label("影调", counts.tone));
                    ui.checkbox(&mut g.curves, group_label("曲线", counts.curves));
                    ui.checkbox(&mut g.global, group_label("细节与特效", counts.global));
                    ui.checkbox(&mut g.local_masks, group_label("局部蒙版", counts.local_masks))
                        .on_hover_text(crate::i18n::tr(
                            "同步 AI 主体、背景、天空、渐变与范围蒙版（目标图动态重算；自动跳过手绘笔触与单人蒙版）",
                        ));
                });
                if g.local_masks {
                    egui::Frame::NONE
                        .inner_margin(egui::Margin::symmetric(10, 8))
                        .corner_radius(6)
                        .fill(p.inset)
                        .stroke(egui::Stroke::new(1_f32, p.line))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.colored_label(p.secondary, crate::i18n::tr("蒙版同步策略"));
                                let seg_w = (ui.available_width() - 6.).max(220.);
                                let (seg_rect, _) = ui.allocate_exact_size(
                                    egui::vec2(seg_w, 28.),
                                    egui::Sense::hover(),
                                );
                                ui.painter().rect(
                                    seg_rect,
                                    5,
                                    p.raised,
                                    egui::Stroke::new(1_f32, p.line),
                                    egui::StrokeKind::Inside,
                                );
                                let inner = seg_rect.shrink(2.);
                                let half = (inner.width() - 3.) * 0.5;
                                for (idx, (mode, label, tag)) in [
                                    (MaskSyncMode::Replace, "替换现有蒙版", "replace"),
                                    (MaskSyncMode::Append, "叠加保留现有蒙版", "append"),
                                ]
                                .into_iter()
                                .enumerate()
                                {
                                    let btn_rect = egui::Rect::from_min_size(
                                        egui::pos2(
                                            inner.left() + idx as f32 * (half + 3.),
                                            inner.top(),
                                        ),
                                        egui::vec2(half, inner.height()),
                                    );
                                    let resp = ui
                                        .interact(
                                            btn_rect,
                                            ui.id().with(("sync-mask-mode", idx)),
                                            egui::Sense::click(),
                                        )
                                        .on_hover_cursor(egui::CursorIcon::PointingHand);
                                    let active = self.workspace.sync_mask_mode == mode;
                                    if active {
                                        ui.painter().rect(
                                            btn_rect,
                                            4,
                                            p.selected,
                                            egui::Stroke::new(1_f32, p.accent),
                                            egui::StrokeKind::Inside,
                                        );
                                    } else if resp.hovered() {
                                        ui.painter().rect_filled(btn_rect, 4, p.hover);
                                    }
                                    ui.painter().text(
                                        btn_rect.center(),
                                        egui::Align2::CENTER_CENTER,
                                        crate::i18n::tr(label),
                                        egui::FontId::proportional(11.5),
                                        if active {
                                            p.accent
                                        } else if resp.hovered() {
                                            p.text
                                        } else {
                                            p.secondary
                                        },
                                    );
                                    if resp.clicked() {
                                        self.workspace.sync_mask_mode = mode;
                                        crate::trace::ui_trigger("sync_mask_mode", tag, label);
                                    }
                                }
                            });
                            let skipped_total =
                                counts.local_masks_skipped + counts.local_masks_person_skipped;
                            if skipped_total > 0 {
                                ui.add_space(4.);
                                let notice = if crate::i18n::is_en() {
                                    format!(
                                        "Note: {skipped_total} hand-brushed/click/single-person mask(s) will be skipped; {} semantic/range mask(s) recompute dynamically on targets.",
                                        counts.local_masks_syncable
                                    )
                                } else {
                                    format!(
                                        "提示：将自动跳过 {skipped_total} 个手绘/点选/单人蒙版；{} 个 AI 语义与范围蒙版将在目标图动态重算。",
                                        counts.local_masks_syncable
                                    )
                                };
                                let resp = ui.colored_label(p.secondary, notice);
                                if !counts.local_masks_skipped_names.is_empty() {
                                    let skipped_list = counts.local_masks_skipped_names.join("、");
                                    resp.on_hover_text(if crate::i18n::is_en() {
                                        format!("Skipped: {skipped_list}")
                                    } else {
                                        format!("跳过列表：{skipped_list}")
                                    });
                                }
                            } else if counts.local_masks_syncable > 0 {
                                ui.add_space(4.);
                                ui.colored_label(
                                    p.subtle,
                                    crate::i18n::tr(
                                        "AI 主体、背景、天空、渐变与范围蒙版将在目标照片自动动态重算",
                                    ),
                                );
                            }
                        });
                }
                ui.horizontal_wrapped(|ui| {
                    ui.checkbox(
                        &mut g.beauty_skin,
                        group_label("人像美肤与去瑕", counts.beauty_skin),
                    )
                    .on_hover_text(crate::i18n::tr(
                        "磨皮、祛斑祛痘、祛纹、眼部、牙齿、头发柔顺/去碎发、手足美化、衣服去褶皱",
                    ));
                    ui.checkbox(
                        &mut g.beauty_makeup,
                        group_label("妆容与发色", counts.beauty_makeup),
                    )
                    .on_hover_text(crate::i18n::tr("妆容主题/口红/腮红/美瞳、发色、眼神光"));
                    ui.checkbox(
                        &mut g.beauty_reshape,
                        group_label("面部重塑与美体", counts.beauty_reshape),
                    )
                    .on_hover_text(crate::i18n::tr(
                        "瘦脸、五官微调与美体塑形（不同人物/角度建议按需勾选）",
                    ));
                });
                if counts.has_unmodified_checked(*g) {
                    ui.colored_label(
                        p.warning,
                        crate::i18n::tr("已选未改分组将重置目标对应项"),
                    );
                }

                ui.separator();
                let summary_line = if included > 0 {
                    if crate::i18n::is_en() {
                        format!("{visible} visible · {included} hidden · Syncing {count} total")
                    } else {
                        format!("可见 {visible} 张 · 包含隐藏 {included} 张 · 最终同步 {count} 张")
                    }
                } else if crate::i18n::is_en() {
                    format!("Syncing {count} photo(s)")
                } else {
                    format!("最终同步 {count} 张")
                };
                ui.label(summary_line);
                ui.horizontal(|ui| {
                    ui.colored_label(p.subtle, crate::i18n::tr("目标"));
                    if count == 0 {
                        ui.colored_label(p.subtle, crate::i18n::tr("暂无照片"));
                    }
                    let width = if count == 1 { 420. } else { 156. };
                    for index in batch
                        .preview(scope, self.workspace.sync_hidden)
                        .into_iter()
                        .flatten()
                    {
                        let path = &doc.project.photos[index].path;
                        let name = path.file_name().unwrap_or_default().to_string_lossy();
                        ui.add_sized([width, 20.], egui::Label::new(name.as_ref()).truncate())
                            .on_hover_text(path.display().to_string());
                    }
                    if count > 2 {
                        ui.colored_label(
                            p.subtle,
                            if crate::i18n::is_en() {
                                format!("+{} more", count - 2)
                            } else {
                                format!("另 {} 张", count - 2)
                            },
                        );
                    }
                });
                let any_group = self.workspace.sync_groups.any();
                if count == 0 {
                    ui.colored_label(p.warning, batch.empty_reason(scope));
                } else if !any_group {
                    ui.colored_label(p.warning, crate::i18n::tr("请选择至少一组参数"));
                }
                ui.add_space(4.);
                let (footer, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 36.),
                    egui::Sense::hover(),
                );
                let action = footer.with_min_x(footer.right() - 108.);
                let cancel = footer
                    .with_min_x(action.left() - 88.)
                    .with_max_x(action.left() - 10.);
                if p.button(ui, cancel, "取消", false, 6, true).clicked() {
                    self.workspace.sync = false;
                }
                let enabled = count > 0 && any_group && !self.editor.is_modal_busy();
                let enter_submit = enabled
                    && !crate::widgets::editing_text(ui.ctx())
                    && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter));
                if (p.button(ui, action, "开始同步", true, 6, enabled)
                    .on_hover_text(if crate::i18n::is_en() {
                        format!("Sync to {count} photo(s)  Enter")
                    } else {
                        format!("同步到 {count} 张照片  Enter")
                    })
                    .clicked()
                    || enter_submit)
                    && enabled
                {
                    submit = Some(batch.targets(scope, self.workspace.sync_hidden));
                    self.workspace.sync = false;
                }
            });
            if let Some(targets) = submit {
                if let Err(err) = self.sync_to(&targets) {
                    self.error = Some(if crate::i18n::is_en() {
                        format!("Sync failed · {err:#}")
                    } else {
                        format!("同步失败 · {err:#}")
                    });
                }
            }
            if modal.should_close() || !self.workspace.sync {
                self.workspace.sync = false;
                self.workspace.sync_initialized = false;
                self.workspace.sync_hidden = false;
                self.workspace.sync_scope = Default::default();
            }
        }
    }
}
