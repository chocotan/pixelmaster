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
    let mut n = count_diffs!(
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
    );
    if s.is_relight_active() || b.is_relight_active() {
        n += count_diffs!(
            s,
            b,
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
        if s.relight_enabled != b.relight_enabled {
            n += 1;
        }
        if s.relight_preset != b.relight_preset {
            n += 1;
        }
        if s.relight_lights != b.relight_lights {
            n += 1;
        }
    }
    n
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
            relight_enabled,
            relight_preset,
            relight_amount,
            relight_ambient,
            relight_bg_dim,
            relight_delight,
            relight_sss,
            relight_normal_strength,
            relight_ao,
            relight_active_slot,
            relight_lights,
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

const DEFAULT_RELIGHT_ANCHOR: [f32; 4] = [0.5, 0.42, 0.35, 0.0];

#[derive(Clone, Copy, Debug, PartialEq)]
struct RelightFaceAnchor {
    anchor: [f32; 4],
    has_valid_yaw: bool,
}

impl RelightFaceAnchor {
    fn fallback() -> Self {
        Self {
            anchor: DEFAULT_RELIGHT_ANCHOR,
            has_valid_yaw: false,
        }
    }
}

static LAST_COPIED_RELIGHT_ANCHOR: std::sync::Mutex<Option<RelightFaceAnchor>> =
    std::sync::Mutex::new(None);

fn relight_anchor_from_analysis(
    analysis: &pm_sdk::PhotoAnalysisHandle,
    active_face: f32,
) -> RelightFaceAnchor {
    if analysis.context.faces.is_empty() {
        return RelightFaceAnchor::fallback();
    }
    let idx = if active_face >= 0.0 {
        let wanted = active_face.round() as usize;
        if wanted < analysis.context.faces.len() {
            wanted
        } else {
            0
        }
    } else {
        0
    };
    let face = &analysis.context.faces[idx];
    if !face.bbox.iter().all(|v| v.is_finite()) {
        return RelightFaceAnchor::fallback();
    }
    let sw = analysis.source_width.max(1) as f32;
    let sh = analysis.source_height.max(1) as f32;
    let cx = ((face.bbox[0] + face.bbox[2]) * 0.5 / sw).clamp(0.05, 0.95);
    let cy = ((face.bbox[1] + face.bbox[3]) * 0.5 / sh).clamp(0.05, 0.95);
    let fh = ((face.bbox[3] - face.bbox[1]) / sh).clamp(0.08, 0.90);
    let has_valid_yaw = face.pose_euler.is_some_and(|e| e[1].is_finite());
    let yaw = face.pose_euler.map_or(0.0, |e| {
        if e[1].is_finite() {
            e[1].clamp(-85.0, 85.0)
        } else {
            0.0
        }
    });
    RelightFaceAnchor {
        anchor: [cx, cy, fh, yaw],
        has_valid_yaw,
    }
}

fn cached_relight_anchor(
    shared_cache: Option<&pm_sdk::BackgroundCacheHandle>,
    path: &std::path::Path,
    active_face: f32,
) -> Option<RelightFaceAnchor> {
    if path.as_os_str().is_empty() || !path.is_file() {
        return None;
    }
    let analysis = shared_cache?.cached_analysis_for_path(path)?;
    Some(relight_anchor_from_analysis(&analysis, active_face))
}

fn wrap_azimuth_deg(azimuth: f32) -> f32 {
    let mut wrapped = (azimuth + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped <= -180.0 {
        wrapped += 360.0;
    }
    wrapped.clamp(-180.0, 180.0)
}

fn effective_relight_yaw(yaw: f32, crop: &pm_engine::crop::CropSettings) -> f32 {
    let turns = crop.quarter_turns % 4;
    if turns % 2 == 1 {
        return 0.0;
    }
    let sign = if crop.flip_h ^ (turns == 2) { -1.0 } else { 1.0 };
    sign * (crop.straighten as f32).to_radians().cos() * yaw
}

fn apply_relight_semantic_sync(
    dst: &mut AdjustParams,
    src_anchor: RelightFaceAnchor,
    dst_anchor: RelightFaceAnchor,
    src_crop: &pm_engine::crop::CropSettings,
) {
    dst.relight_anchor = Some(dst_anchor.anchor);
    if src_anchor.has_valid_yaw && dst_anchor.has_valid_yaw {
        let yaw_a = effective_relight_yaw(src_anchor.anchor[3], src_crop);
        let yaw_b = effective_relight_yaw(dst_anchor.anchor[3], &dst.crop);
        let delta_az = (yaw_b - yaw_a) * 0.5;
        if delta_az.is_finite() && delta_az.abs() > 1e-4 {
            for slot in &mut dst.relight_lights {
                slot.azimuth = wrap_azimuth_deg(slot.azimuth + delta_az);
            }
        }
    }
}

fn apply_sync_to_photo(
    photo: &mut PhotoEntry,
    preset: Option<&EditPreset>,
    src: &PhotoEntry,
    src_is_raw: bool,
    groups: SyncGroups,
    mask_mode: MaskSyncMode,
    relight_anchors: Option<(RelightFaceAnchor, RelightFaceAnchor)>,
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
        if src_params.is_relight_active() {
            if let Some((src_anchor, dst_anchor)) = relight_anchors {
                apply_relight_semantic_sync(
                    &mut photo.params,
                    src_anchor,
                    dst_anchor,
                    &src_params.crop,
                );
            }
        } else {
            photo.params.relight_anchor = None;
        }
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
                    let defaults = pm_engine::AdjustParams::default();
                    photo.params.defringe_amount = defaults.defringe_amount;
                    photo.params.lens_blur_amount = defaults.lens_blur_amount;
                    photo.params.lens_blur_focus = defaults.lens_blur_focus;
                    photo.params.lens_blur_range = defaults.lens_blur_range;
                    photo.params.lens_blur_catseye = defaults.lens_blur_catseye;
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
        let mut copied_params = source.params;
        if groups.beauty_skin && copied_params.is_relight_active() {
            let shared_cache = self.strip.cache.clone().or_else(|| self.worker.cache_handle());
            let anchor_a = cached_relight_anchor(
                shared_cache.as_ref(),
                &source.path,
                copied_params.active_face,
            )
            .or_else(|| {
                self.editor
                    .info
                    .as_ref()
                    .and_then(|i| i.ai_analysis.as_ref())
                    .and_then(|a| a.active_relight_anchor)
                    .map(|anchor| RelightFaceAnchor {
                        anchor,
                        has_valid_yaw: anchor[3].is_finite(),
                    })
            })
            .unwrap_or_else(RelightFaceAnchor::fallback);
            if copied_params.relight_anchor.is_none() {
                copied_params.relight_anchor = Some(anchor_a.anchor);
            }
            *LAST_COPIED_RELIGHT_ANCHOR
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some(anchor_a);
        } else {
            *LAST_COPIED_RELIGHT_ANCHOR
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = None;
        }
        self.workspace.copied = Some(CopiedSettings {
            source_is_raw: is_raw_path(&source.path),
            params: copied_params,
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
        let src_relight_anchor = if copied.groups.beauty_skin && src_photo.params.is_relight_active()
        {
            *LAST_COPIED_RELIGHT_ANCHOR
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_ref()
                .unwrap_or(&RelightFaceAnchor {
                    anchor: src_photo
                        .params
                        .relight_anchor
                        .unwrap_or(DEFAULT_RELIGHT_ANCHOR),
                    has_valid_yaw: src_photo
                        .params
                        .relight_anchor
                        .is_some_and(|a| a != DEFAULT_RELIGHT_ANCHOR),
                })
        } else {
            RelightFaceAnchor::fallback()
        };
        if let Err(err) = self.apply_batch_params(
            &targets,
            "粘贴参数",
            &src_photo,
            copied.source_is_raw,
            copied.groups,
            copied.mask_mode,
            Some(src_relight_anchor),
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
            let width = if crate::i18n::is_en() { 640. } else { 560. };
            ui.set_width(width);
            ui.spacing_mut().item_spacing = egui::vec2(12., 8.);
            let (hdr, _) =
                ui.allocate_exact_size(egui::vec2(width, 28.), egui::Sense::hover());
            ui.painter().text(
                hdr.left_center(),
                egui::Align2::LEFT_CENTER,
                crate::i18n::tr("快捷键"),
                crate::style::medium_font(ui.ctx(), 16.),
                p.text,
            );
            if p.icon_button(
                ui,
                egui::Rect::from_min_size(
                    egui::pos2(hdr.right() - 26., hdr.center().y - 13.),
                    egui::vec2(26., 26.),
                ),
                "x",
                "关闭  Esc",
            )
            .clicked()
            {
                close_clicked = true;
            }
            let (sep, _) = ui.allocate_exact_size(egui::vec2(width, 1.), egui::Sense::hover());
            ui.painter()
                .hline(sep.x_range(), sep.center().y, (1., p.line_subtle));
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
                        ("G / D", "切换图库网格 / 精修视图"),
                        ("Enter / Space", "图库中打开选中照片进入精修"),
                        ("← / → (图库 ↑/↓)", "切换照片"),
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
                        ("H", "显示/隐藏画布 3D 控光手柄"),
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
                        ("Ctrl + Shift + S", "批量同步设置（含人像美颜）"),
                        ("Ctrl + E", "导出弹窗（Enter 立即导出）"),
                        ("Ctrl + Shift + E", "沿用上次设置一键快速导出"),
                        ("Ctrl + S / Ctrl + O", "保存项目 / 导入照片"),
                    ],
                ),
            ];
            let col_w = if crate::i18n::is_en() { 308. } else { 268. };
            let key_w = if crate::i18n::is_en() { 138. } else { 126. };
            for pair in groups.chunks(2) {
                ui.horizontal_top(|ui| {
                    for &(title, rows) in pair {
                        ui.vertical(|ui| {
                            ui.set_width(col_w);
                            ui.label(
                                egui::RichText::new(crate::i18n::tr(title))
                                    .font(crate::style::medium_font(ui.ctx(), 13.))
                                    .color(p.accent),
                            );
                            ui.add_space(2.);
                            for &(keys, desc) in rows {
                                ui.horizontal(|ui| {
                                    let (kr, _) = ui.allocate_exact_size(
                                        egui::vec2(key_w, 20.),
                                        egui::Sense::hover(),
                                    );
                                    let stroke = if p.light {
                                        egui::Stroke::new(1.0_f32, p.line_subtle)
                                    } else {
                                        egui::Stroke::NONE
                                    };
                                    ui.painter().rect(
                                        kr,
                                        crate::style::R_XS,
                                        p.chip_bg,
                                        stroke,
                                        egui::StrokeKind::Inside,
                                    );
                                    ui.painter().text(
                                        kr.left_center() + egui::vec2(6., 0.),
                                        egui::Align2::LEFT_CENTER,
                                        shortcut_label(keys),
                                        egui::FontId::monospace(10.5),
                                        p.text,
                                    );
                                    ui.colored_label(p.secondary, crate::i18n::tr(desc));
                                });
                            }
                        });
                    }
                });
                ui.add_space(4.);
            }
            let (sep2, _) = ui.allocate_exact_size(egui::vec2(width, 1.), egui::Sense::hover());
            ui.painter()
                .hline(sep2.x_range(), sep2.center().y, (1., p.line_subtle));
            let (bar, _) = ui.allocate_exact_size(
                egui::vec2(ui.available_width(), 32.),
                egui::Sense::hover(),
            );
            let btn = bar.with_min_x(bar.right() - 88.);
            if p.button(ui, btn, "关闭", true, crate::style::R_SM, true)
                .clicked()
            {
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
            None,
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
        src_relight_anchor_override: Option<RelightFaceAnchor>,
        toast_prefix: &str,
    ) -> Result<()> {
        let preset = build_filtered_preset(history_label, src.params, src.curves.clone(), groups)?;
        let sync_relight = groups.beauty_skin && src.params.is_relight_active();
        let shared_cache = sync_relight
            .then(|| self.strip.cache.clone().or_else(|| self.worker.cache_handle()))
            .flatten();
        let active_index = self.editor.index;
        let active_info_anchor = self
            .editor
            .info
            .as_ref()
            .and_then(|info| info.ai_analysis.as_ref())
            .and_then(|a| a.active_relight_anchor);
        let src_relight_anchor = if sync_relight {
            Some(src_relight_anchor_override.unwrap_or_else(|| {
                if !src.path.as_os_str().is_empty() {
                    cached_relight_anchor(
                        shared_cache.as_ref(),
                        &src.path,
                        src.params.active_face,
                    )
                    .or_else(|| {
                        active_info_anchor.map(|anchor| RelightFaceAnchor {
                            anchor,
                            has_valid_yaw: anchor[3].is_finite(),
                        })
                    })
                    .unwrap_or_else(RelightFaceAnchor::fallback)
                } else {
                    RelightFaceAnchor {
                        anchor: src.params.relight_anchor.unwrap_or(DEFAULT_RELIGHT_ANCHOR),
                        has_valid_yaw: false,
                    }
                }
            }))
        } else {
            None
        };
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
            let relight_anchors = if let Some(src_anchor) = src_relight_anchor {
                let dst_anchor = cached_relight_anchor(
                    shared_cache.as_ref(),
                    &photo.path,
                    photo.params.active_face,
                )
                .or_else(|| {
                    (i == active_index)
                        .then_some(active_info_anchor)
                        .flatten()
                        .map(|anchor| RelightFaceAnchor {
                            anchor,
                            has_valid_yaw: anchor[3].is_finite(),
                        })
                })
                .unwrap_or_else(RelightFaceAnchor::fallback);
                Some((src_anchor, dst_anchor))
            } else {
                None
            };
            if let Some(report) = apply_sync_to_photo(
                &mut photo,
                preset.as_ref(),
                src,
                src_is_raw,
                groups,
                mask_mode,
                relight_anchors,
            )? {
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
                ui.set_width(360.);
                ui.spacing_mut().item_spacing = egui::vec2(10., 10.);
                let title = if filename.is_empty() {
                    crate::i18n::tr("从项目移除照片？").into()
                } else if crate::i18n::is_en() {
                    format!("Remove \"{filename}\" from project?")
                } else {
                    format!("从项目移除「{filename}」？")
                };
                ui.label(
                    egui::RichText::new(title)
                        .font(crate::style::medium_font(ui.ctx(), 15.5))
                        .color(p.text),
                );
                ui.label(
                    egui::RichText::new(crate::i18n::tr(
                        "只移除项目中的照片及编辑记录，磁盘上的原始文件始终保留。",
                    ))
                    .size(12.5)
                    .color(p.secondary),
                );
                ui.add_space(4.);
                let (bar, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 32.),
                    egui::Sense::hover(),
                );
                let del_w = if crate::i18n::is_en() { 96. } else { 88. };
                let can_w = if crate::i18n::is_en() { 76. } else { 68. };
                let del_rect = bar.with_min_x(bar.right() - del_w);
                let can_rect = egui::Rect::from_min_size(
                    egui::pos2(del_rect.left() - can_w - 8., bar.top()),
                    egui::vec2(can_w, 32.),
                );
                if p.button(ui, can_rect, "取消", false, crate::style::R_SM, true)
                    .clicked()
                {
                    self.workspace.remove = None;
                }
                let enabled = !self.editor.is_modal_busy();
                let del_resp = ui.interact(
                    del_rect,
                    ui.id().with("confirm-remove-btn"),
                    if enabled {
                        egui::Sense::click()
                    } else {
                        egui::Sense::hover()
                    },
                );
                let fill = if !enabled {
                    p.muted
                } else if del_resp.hovered() {
                    p.danger.gamma_multiply(0.85)
                } else {
                    p.danger
                };
                ui.painter().rect_filled(del_rect, crate::style::R_SM, fill);
                ui.painter().text(
                    del_rect.center(),
                    egui::Align2::CENTER_CENTER,
                    crate::i18n::tr("确认移除"),
                    crate::style::medium_font(ui.ctx(), 13.),
                    p.on_accent,
                );
                if enabled && del_resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                    confirmed = true;
                }
                if enabled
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
                let width = 520.;
                ui.set_width(width);
                ui.spacing_mut().item_spacing = egui::vec2(10., 10.);
                let (hdr, _) =
                    ui.allocate_exact_size(egui::vec2(width, 28.), egui::Sense::hover());
                ui.painter().text(
                    hdr.left_center(),
                    egui::Align2::LEFT_CENTER,
                    crate::i18n::tr("批量同步设置"),
                    crate::style::medium_font(ui.ctx(), 16.),
                    p.text,
                );
                if p.icon_button(
                    ui,
                    egui::Rect::from_min_size(
                        egui::pos2(hdr.right() - 26., hdr.center().y - 13.),
                        egui::vec2(26., 26.),
                    ),
                    "x",
                    "关闭  Esc",
                )
                .clicked()
                {
                    self.workspace.sync = false;
                }

                ui.horizontal(|ui| {
                    if let Some(texture) = thumbnail {
                        let (frame, _) =
                            ui.allocate_exact_size(egui::vec2(72., 48.), egui::Sense::hover());
                        ui.painter()
                            .rect_filled(frame, crate::style::R_SM, p.gallery_well);
                        let size = texture.size * (frame.size() / texture.size).min_elem();
                        egui::Image::new(texture)
                            .corner_radius(crate::style::R_SM)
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
                                .font(crate::style::medium_font(ui.ctx(), 13.))
                                .color(p.text),
                            )
                            .truncate(),
                        )
                        .on_hover_text(&source_path_str);
                        ui.colored_label(p.subtle, batch.selection_label());
                    });
                });

                let (sep1, _) = ui.allocate_exact_size(egui::vec2(width, 1.), egui::Sense::hover());
                ui.painter()
                    .hline(sep1.x_range(), sep1.center().y, (1., p.line_subtle));

                // Section 1: 同步范围
                ui.label(
                    egui::RichText::new(crate::i18n::tr("同步范围"))
                        .font(crate::style::medium_font(ui.ctx(), 12.5))
                        .color(p.secondary),
                );
                let previous_scope = self.workspace.sync_scope;
                let scopes: Vec<BatchScope> = BatchScope::SCOPES
                    .into_iter()
                    .filter(|&s| s != BatchScope::Current)
                    .collect();
                let scope_rows = scopes.len().div_ceil(3);
                let scope_gap = 6.;
                let scope_cell_w = (width - scope_gap * 2.) / 3.;
                let (scope_area, _) = ui.allocate_exact_size(
                    egui::vec2(width, scope_rows as f32 * 30. + (scope_rows - 1) as f32 * scope_gap),
                    egui::Sense::hover(),
                );
                for (i, scope) in scopes.into_iter().enumerate() {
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
                    let r = egui::Rect::from_min_size(
                        egui::pos2(
                            scope_area.left() + (i % 3) as f32 * (scope_cell_w + scope_gap),
                            scope_area.top() + (i / 3) as f32 * (30. + scope_gap),
                        ),
                        egui::vec2(scope_cell_w, 30.),
                    );
                    if p.option_pill(ui, r, &label, self.workspace.sync_scope == scope, count > 0)
                        .clicked()
                        && count > 0
                    {
                        self.workspace.sync_scope = scope;
                    }
                }
                if self.workspace.sync_scope != previous_scope {
                    self.workspace.sync_hidden = false;
                }
                let scope = self.workspace.sync_scope;
                let (total, hidden) = batch.counts(scope);
                if hidden > 0 {
                    let (chk_r, _) =
                        ui.allocate_exact_size(egui::vec2(width, 24.), egui::Sense::hover());
                    let chk_label = if crate::i18n::is_en() {
                        format!("Include {hidden} hidden photo(s)")
                    } else {
                        format!("包含 {hidden} 张隐藏照片")
                    };
                    p.checkbox(
                        ui,
                        chk_r,
                        ui.id().with("sync-include-hidden"),
                        &mut self.workspace.sync_hidden,
                        &chk_label,
                        true,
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

                let (sep2, _) = ui.allocate_exact_size(egui::vec2(width, 1.), egui::Sense::hover());
                ui.painter()
                    .hline(sep2.x_range(), sep2.center().y, (1., p.line_subtle));

                // Section 2: 同步参数组
                let (hdr_row, _) =
                    ui.allocate_exact_size(egui::vec2(width, 24.), egui::Sense::hover());
                ui.painter().text(
                    hdr_row.left_center(),
                    egui::Align2::LEFT_CENTER,
                    crate::i18n::tr("同步参数组"),
                    crate::style::medium_font(ui.ctx(), 12.5),
                    p.secondary,
                );
                let bw_none = if crate::i18n::is_en() { 54. } else { 52. };
                let bw_all = if crate::i18n::is_en() { 44. } else { 44. };
                let bw_mod = if crate::i18n::is_en() { 96. } else { 68. };
                let r_none = egui::Rect::from_min_size(
                    egui::pos2(hdr_row.right() - bw_none, hdr_row.top()),
                    egui::vec2(bw_none, 24.),
                );
                let r_all = egui::Rect::from_min_size(
                    egui::pos2(r_none.left() - bw_all - 6., hdr_row.top()),
                    egui::vec2(bw_all, 24.),
                );
                let r_mod = egui::Rect::from_min_size(
                    egui::pos2(r_all.left() - bw_mod - 6., hdr_row.top()),
                    egui::vec2(bw_mod, 24.),
                );
                if crate::widgets::button(
                    ui,
                    r_mod,
                    "",
                    "仅选已改",
                    "",
                    crate::widgets::Look::Box,
                )
                .clicked()
                {
                    self.workspace.sync_groups = counts.default_safe_selection();
                }
                if crate::widgets::button(ui, r_all, "", "全选", "", crate::widgets::Look::Box)
                    .clicked()
                {
                    self.workspace.sync_groups = SyncGroups::all();
                }
                if crate::widgets::button(ui, r_none, "", "全不选", "", crate::widgets::Look::Box)
                    .clicked()
                {
                    self.workspace.sync_groups = SyncGroups::default();
                }

                let g = &mut self.workspace.sync_groups;
                let items: [(&'static str, usize, &mut bool, &'static str); 9] = [
                    ("白平衡", counts.white_balance, &mut g.white_balance, ""),
                    ("颜色", counts.color, &mut g.color, ""),
                    ("影调", counts.tone, &mut g.tone, ""),
                    ("曲线", counts.curves, &mut g.curves, ""),
                    ("细节与特效", counts.global, &mut g.global, ""),
                    (
                        "局部蒙版",
                        counts.local_masks,
                        &mut g.local_masks,
                        "同步 AI 主体、背景、天空、渐变与范围蒙版（目标图动态重算；自动跳过手绘笔触与单人蒙版）",
                    ),
                    (
                        "美肤去瑕与 3D 打光",
                        counts.beauty_skin,
                        &mut g.beauty_skin,
                        "磨皮、祛斑祛痘、祛纹、眼部、牙齿、头发柔顺/去碎发、手足美化、衣服去褶皱、3D 人像打光",
                    ),
                    (
                        "妆容与发色",
                        counts.beauty_makeup,
                        &mut g.beauty_makeup,
                        "妆容主题/口红/腮红/美瞳、发色、眼神光",
                    ),
                    (
                        "面部重塑与美体",
                        counts.beauty_reshape,
                        &mut g.beauty_reshape,
                        "瘦脸、五官微调与美体塑形（不同人物/角度建议按需勾选）",
                    ),
                ];
                let card_gap = 8.;
                let card_w = (width - card_gap) * 0.5;
                let card_h = 34.;
                let card_rows = items.len().div_ceil(2);
                let (grid_rect, _) = ui.allocate_exact_size(
                    egui::vec2(
                        width,
                        card_rows as f32 * card_h + (card_rows - 1) as f32 * card_gap,
                    ),
                    egui::Sense::hover(),
                );
                for (i, (name, n, checked, tip)) in items.into_iter().enumerate() {
                    let card_r = egui::Rect::from_min_size(
                        egui::pos2(
                            grid_rect.left() + (i % 2) as f32 * (card_w + card_gap),
                            grid_rect.top() + (i / 2) as f32 * (card_h + card_gap),
                        ),
                        egui::vec2(card_w, card_h),
                    );
                    let active = *checked;
                    let fill = if active {
                        p.chip_selected_bg
                    } else {
                        p.chip_bg
                    };
                    let stroke = if active {
                        egui::Stroke::new(1.0_f32, p.chip_selected_border)
                    } else if p.light {
                        egui::Stroke::new(1.0_f32, p.line_subtle)
                    } else {
                        egui::Stroke::NONE
                    };
                    ui.painter().rect(
                        card_r,
                        crate::style::R_SM,
                        fill,
                        stroke,
                        egui::StrokeKind::Inside,
                    );
                    let inner_r = card_r.shrink2(egui::vec2(10., 0.));
                    let resp = p.checkbox(
                        ui,
                        inner_r,
                        ui.id().with(("sync-group-card", i)),
                        checked,
                        "",
                        true,
                    );
                    if !tip.is_empty() {
                        resp.on_hover_text(crate::i18n::tr(tip));
                    }
                    let title_font = if active {
                        crate::style::medium_font(ui.ctx(), 12.5)
                    } else {
                        egui::FontId::proportional(12.5)
                    };
                    let title_fg = if active || n > 0 {
                        p.text
                    } else {
                        p.secondary
                    };
                    ui.painter().text(
                        egui::pos2(inner_r.left() + 24., card_r.center().y),
                        egui::Align2::LEFT_CENTER,
                        crate::i18n::tr(name),
                        title_font,
                        title_fg,
                    );
                    let (badge_text, badge_font, badge_fg) = if n > 0 {
                        (
                            format!("{n}"),
                            crate::style::medium_font(ui.ctx(), 11.5),
                            p.accent,
                        )
                    } else {
                        (
                            if crate::i18n::is_en() {
                                "(unchanged)".into()
                            } else {
                                "(未改)".into()
                            },
                            egui::FontId::proportional(11.),
                            p.muted,
                        )
                    };
                    ui.painter().text(
                        egui::pos2(inner_r.right(), card_r.center().y),
                        egui::Align2::RIGHT_CENTER,
                        badge_text,
                        badge_font,
                        badge_fg,
                    );
                }

                if g.local_masks {
                    let (mode_row, _) =
                        ui.allocate_exact_size(egui::vec2(width, 30.), egui::Sense::hover());
                    ui.painter().text(
                        mode_row.left_center(),
                        egui::Align2::LEFT_CENTER,
                        crate::i18n::tr("蒙版同步策略"),
                        egui::FontId::proportional(12.),
                        p.secondary,
                    );
                    let seg_r = egui::Rect::from_min_max(
                        egui::pos2(mode_row.left() + 92., mode_row.top()),
                        mode_row.right_bottom(),
                    );
                    let mut mode_idx = match self.workspace.sync_mask_mode {
                        MaskSyncMode::Replace => 0,
                        MaskSyncMode::Append => 1,
                    };
                    if p.segmented(
                        ui,
                        seg_r,
                        ui.id().with("sync-mask-mode"),
                        &["替换现有蒙版", "叠加保留现有蒙版"],
                        &mut mode_idx,
                    ) {
                        let (next_mode, tag, label) = if mode_idx == 0 {
                            (MaskSyncMode::Replace, "replace", "替换现有蒙版")
                        } else {
                            (MaskSyncMode::Append, "append", "叠加保留现有蒙版")
                        };
                        self.workspace.sync_mask_mode = next_mode;
                        crate::trace::ui_trigger("sync_mask_mode", tag, label);
                    }
                    let skipped_total =
                        counts.local_masks_skipped + counts.local_masks_person_skipped;
                    if skipped_total > 0 {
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
                        ui.colored_label(
                            p.subtle,
                            crate::i18n::tr(
                                "AI 主体、背景、天空、渐变与范围蒙版将在目标照片自动动态重算",
                            ),
                        );
                    }
                }
                if counts.has_unmodified_checked(*g) {
                    ui.colored_label(
                        p.warning,
                        crate::i18n::tr("已选未改分组将重置目标对应项"),
                    );
                }

                let (sep3, _) = ui.allocate_exact_size(egui::vec2(width, 1.), egui::Sense::hover());
                ui.painter()
                    .hline(sep3.x_range(), sep3.center().y, (1., p.line_subtle));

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
                ui.label(
                    egui::RichText::new(summary_line)
                        .font(crate::style::medium_font(ui.ctx(), 12.5))
                        .color(p.text),
                );
                ui.horizontal(|ui| {
                    ui.colored_label(p.subtle, crate::i18n::tr("目标"));
                    if count == 0 {
                        ui.colored_label(p.subtle, crate::i18n::tr("暂无照片"));
                    }
                    let preview_w = if count == 1 { 420. } else { 156. };
                    for index in batch
                        .preview(scope, self.workspace.sync_hidden)
                        .into_iter()
                        .flatten()
                    {
                        let path = &doc.project.photos[index].path;
                        let name = path.file_name().unwrap_or_default().to_string_lossy();
                        ui.add_sized([preview_w, 20.], egui::Label::new(name.as_ref()).truncate())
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
                ui.add_space(2.);
                let (footer, _) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 34.),
                    egui::Sense::hover(),
                );
                let action = footer.with_min_x(footer.right() - 108.);
                let cancel = footer
                    .with_min_x(action.left() - 88.)
                    .with_max_x(action.left() - 10.);
                if p.button(ui, cancel, "取消", false, crate::style::R_SM, true)
                    .clicked()
                {
                    self.workspace.sync = false;
                }
                let enabled = count > 0 && any_group && !self.editor.is_modal_busy();
                let enter_submit = enabled
                    && !crate::widgets::editing_text(ui.ctx())
                    && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter));
                if (p
                    .button(ui, action, "开始同步", true, crate::style::R_SM, enabled)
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

#[cfg(test)]
mod relight_sync_tests {
    use super::*;

    #[test]
    fn beauty_skin_sync_counts_and_reanchors_relight() {
        let base = AdjustParams::default();
        let mut inactive = AdjustParams::default();
        inactive.relight_amount = 80.0;
        inactive.relight_ambient = 45.0;
        inactive.relight_enabled = false;
        assert!(!inactive.is_relight_active());
        assert_eq!(count_beauty_skin_diffs(&inactive, &base), 0);

        inactive.relight_enabled = true;
        inactive.relight_amount = 0.0;
        assert!(!inactive.is_relight_active());
        assert_eq!(count_beauty_skin_diffs(&inactive, &base), 0);

        let mut src = AdjustParams::default();
        pm_engine::apply_relight_preset(&mut src, 1);
        let init_az = src.relight_lights[0].azimuth;
        assert!(count_beauty_skin_diffs(&src, &base) >= 3);

        let mut dst = AdjustParams::default();
        copy_beauty_skin(&mut dst, &src);
        assert!(dst.is_relight_active());
        assert_eq!(dst.relight_preset, 1);

        let src_anchor = RelightFaceAnchor {
            anchor: [0.48, 0.40, 0.42, -20.0],
            has_valid_yaw: true,
        };
        let dst_anchor = RelightFaceAnchor {
            anchor: [0.52, 0.24, 0.14, 16.0],
            has_valid_yaw: true,
        };
        apply_relight_semantic_sync(&mut dst, src_anchor, dst_anchor, &src.crop);
        assert_eq!(dst.relight_anchor, Some([0.52, 0.24, 0.14, 16.0]));
        assert!((dst.relight_lights[0].azimuth - (init_az + 18.0)).abs() < 1e-4);

        let mut flipped_dst = AdjustParams::default();
        copy_beauty_skin(&mut flipped_dst, &src);
        flipped_dst.crop.flip_h = true;
        apply_relight_semantic_sync(&mut flipped_dst, src_anchor, dst_anchor, &src.crop);
        // dst yaw = -16.0 when flipped_h, src yaw = -20.0 => delta = +2.0 deg
        assert!((flipped_dst.relight_lights[0].azimuth - (init_az + 2.0)).abs() < 1e-4);

        let mut fallback_dst = AdjustParams::default();
        copy_beauty_skin(&mut fallback_dst, &src);
        apply_relight_semantic_sync(
            &mut fallback_dst,
            src_anchor,
            RelightFaceAnchor::fallback(),
            &src.crop,
        );
        assert_eq!(fallback_dst.relight_anchor, Some([0.5, 0.42, 0.35, 0.0]));
        assert!((fallback_dst.relight_lights[0].azimuth - init_az).abs() < 1e-4);
    }
}
