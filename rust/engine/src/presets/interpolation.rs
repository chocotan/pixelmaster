//! Project scalar controls, compound edits and curves at intermediate preset strengths.
use super::{clothes, portrait, AdjustParams, CurveBank};
use anyhow::Result;
use pm_render_contract::makeup_presets::OverrideState;
use serde_json::{Map, Value};

#[inline]
fn lerp_clamped(a: f32, b: f32, t: f32, low: f32, high: f32) -> f32 {
    if (a - b).abs() <= 1e-6 {
        a
    } else {
        (a + (b - a) * t).clamp(low, high)
    }
}

// Interpolate user percentages before the warp applies its response curve.
// In particular, a linked 80 → [0, 80] at 150% must not increase the right side.
fn shoulder_pair(base: [f32; 3], full: [f32; 3], t: f32, min: f32) -> [f32; 3] {
    if base == full {
        return base;
    }
    let values =
        |[all, left, right]: [f32; 3]| [left, right].map(|offset| (all + offset).clamp(min, 100.0));
    let a = values(base);
    let b = values(full);
    let [left, right] = [0, 1].map(|i| lerp_clamped(a[i], b[i], t, min, 100.0));
    if left == right {
        [left, 0.0, 0.0]
    } else {
        [0.0, left, right]
    }
}

fn lerp_opt(a: Option<f32>, b: Option<f32>, master_a: f32, master_b: f32, t: f32) -> Option<f32> {
    if a.is_none() && b.is_none() {
        return None;
    }
    let va = a.unwrap_or(master_a);
    let vb = b.unwrap_or(master_b);
    Some(lerp_clamped(va, vb, t, -100.0, 100.0))
}

#[derive(Clone, Copy)]
struct Blend<'a> {
    base: &'a AdjustParams,
    full: &'a AdjustParams,
    t: f32,
}

macro_rules! blend_fields {
    ($mix:ident, $out:ident, $lo:expr, $hi:expr; $($field:ident),+ $(,)?) => {
        $(
            $out.$field = lerp_clamped(
                $mix.base.$field, $mix.full.$field, $mix.t, $lo, $hi,
            );
        )+
    };
}

pub(super) fn interpolate_params(
    base: &AdjustParams,
    full: &AdjustParams,
    t: f32,
    beauty: Option<&Map<String, Value>>,
) -> Result<AdjustParams> {
    let mut out = *full;
    let mix = Blend { base, full, t };
    mix.global(&mut out);
    mix.color(&mut out);
    if let Some(beauty) = beauty {
        mix.skin(&mut out);
        if portrait::touches_reshape(beauty) {
            mix.reshape(&mut out);
            mix.reshape_sides(&mut out);
        }
        mix.eyes_and_teeth(&mut out);
        mix.makeup(&mut out);
        if beauty.contains_key("makeupPresets") {
            mix.makeup_overrides(&mut out);
        }
        mix.hair_and_body(&mut out);
        clothes::interpolate(base, &mut out, t)?;
        mix.relight(&mut out, beauty.contains_key("relightAmount"));
    }
    Ok(out)
}

impl Blend<'_> {
    fn global(self, out: &mut AdjustParams) {
        let Self { base, full, t } = self;
        blend_fields!(self, out, -5.0, 5.0; exposure);
        blend_fields!(self, out, 0.0, 5.0; hdr_max_ev);
        blend_fields!(self, out, -100.0, 100.0;
            sdr_brightness, sdr_contrast, sdr_highlights, sdr_shadows, sdr_whites, sdr_clarity,
            contrast, saturation, vibrance, highlights, shadows, whites, blacks, temperature,
            tint, brightness, texture, clarity, dehaze, calib_rh, calib_rs, calib_gh, calib_gs,
            calib_bh, calib_bs, vignette, vignette_roundness, distortion, chromatic_aberration,
            grading_balance,
        );
        blend_fields!(self, out, 0.0, 150.0; sharpen);
        blend_fields!(self, out, 0.5, 3.0; sharpen_radius);
        blend_fields!(self, out, 0.0, 100.0;
            sharpen_detail, sharpen_masking, ai_denoise_amount, noise_reduction,
            noise_reduction_detail, noise_reduction_contrast, color_noise, color_noise_detail,
            color_noise_smoothness,
            grain_amount, grain_roughness, vignette_mid, vignette_feather, vignette_highlights,
            defringe_amount, lens_blur_amount, lens_blur_catseye, grading_blending, fade,
            soft_glow, portrait_blur, color_dispersion, radial_blur,
        );
        blend_fields!(self, out, 0.0, 4.0; grain_size);
        blend_fields!(self, out, 0.0, 1.0; lens_blur_focus);
        blend_fields!(self, out, 0.05, 0.5; lens_blur_range);
        blend_fields!(self, out, 0.0, 200.0;
            lens_distortion_amount, lens_tca_amount, lens_vignette_amount, profile_amount,
        );
        if base.kelvin > 0.0 && full.kelvin > 0.0 {
            out.kelvin = lerp_clamped(base.kelvin, full.kelvin, t, 2000.0, 12500.0);
        } else if t < 0.5 && full.kelvin != base.kelvin {
            out.kelvin = base.kelvin;
        }

        // Algorithm selectors switch at the midpoint. A missing key leaves
        // both endpoints at the destination's saved version.
        if t < 0.5 {
            out.tone_mapping_mode = base.tone_mapping_mode;
            out.wb_model_version = base.wb_model_version;
            out.calibration_version = base.calibration_version;
            out.grain_version = base.grain_version;
        }
    }

    fn color(self, out: &mut AdjustParams) {
        let Self { base, full, t } = self;
        for i in 0..4 {
            out.parametric_regions[i] = lerp_clamped(
                base.parametric_regions[i],
                full.parametric_regions[i],
                t,
                -100.0,
                100.0,
            );
        }
        for i in 0..8 {
            for c in 0..3 {
                out.hsl[i][c] = lerp_clamped(base.hsl[i][c], full.hsl[i][c], t, -100.0, 100.0);
            }
            out.bw_mix[i] = lerp_clamped(base.bw_mix[i], full.bw_mix[i], t, -100.0, 100.0);
        }
        for i in 0..4 {
            out.color_grading[i][0] = full.color_grading[i][0];
            out.color_grading[i][1] = lerp_clamped(
                base.color_grading[i][1],
                full.color_grading[i][1],
                t,
                0.0,
                100.0,
            );
            out.color_grading[i][2] = lerp_clamped(
                base.color_grading[i][2],
                full.color_grading[i][2],
                t,
                -100.0,
                100.0,
            );
        }
        for i in 0..out.point_colors.len() {
            out.point_colors[i].hue_shift = lerp_clamped(
                base.point_colors[i].hue_shift,
                full.point_colors[i].hue_shift,
                t,
                -100.0,
                100.0,
            );
            out.point_colors[i].sat_shift = lerp_clamped(
                base.point_colors[i].sat_shift,
                full.point_colors[i].sat_shift,
                t,
                -100.0,
                100.0,
            );
            out.point_colors[i].lum_shift = lerp_clamped(
                base.point_colors[i].lum_shift,
                full.point_colors[i].lum_shift,
                t,
                -100.0,
                100.0,
            );
        }
        if full.bw_enabled != base.bw_enabled {
            out.bw_enabled = if t >= 0.5 {
                full.bw_enabled
            } else {
                base.bw_enabled
            };
        }
    }

    fn skin(self, out: &mut AdjustParams) {
        blend_fields!(self, out, 0.0, 100.0;
            retouch_blemish, retouch_acne, retouch_spot, deoil, dark_circle, retouch_eye_bag,
            retouch_aegyosal_keep, retouch_lip_wrinkles, retouch_double_chin,
            retouch_double_chin_fold, retouch_double_chin_shadow, retouch_jawline,
            retouch_beard, retouch_beard_shadow, retouch_beard_stubble, retouch_neck_wrinkles,
            retouch_forehead_wrinkles, retouch_frown_wrinkles, retouch_crow_feet,
            retouch_nasal_wrinkles, retouch_cheek_wrinkles, retouch_marionette_lines,
            retouch_perioral_wrinkles, retouch_body_blemish, retouch_armpit_fold,
            retouch_stretch_marks, retouch_tattoo_remove, retouch_neutral_gray,
            retouch_body_neutral_gray, retouch_textured_smooth, face_hl_smooth, face_hl_high,
            face_hl_low, retouch_body_hlsmooth, body_hl_high, body_hl_low, face_moisturize,
            body_moisturize, retouch_clavicle, skin_smooth, neutral_gray_stereoscopic,
            retouch_feature_lighting, retouch_contour_lighting, retouch_plump, skin_clarity,
            skin_translucency, skin_whiten, skin_ruddy, retouch_face_skin_unify,
            body_skin_uniform, skin_tone_preset_amount, skin_picker_amount,
        );
        blend_fields!(self, out, -100.0, 100.0;
            skin_glow, skin_texture, skin_temperature, skin_tint, face_bright,
        );
        self.nasolabial_folds(out);
        self.linked_gains(out);
    }

    /// Interpolating a rising master and a falling child independently can
    /// turn on an effect that is zero at both endpoints. Interpolate the
    /// effective signals, retaining the slider representation when possible.
    fn linked_gains(self, out: &mut AdjustParams) {
        let Self { base, full, t } = self;
        let interpolate = |from: [f32; 2], to: [f32; 2], max: f32| {
            [0, 1].map(|i| lerp_clamped(from[i], to[i], t, 0., max))
        };
        let project = |values: [f32; 2],
                       actual: [f32; 2],
                       master: &mut f32,
                       left: &mut f32,
                       right: &mut f32| {
            if values
                .iter()
                .zip(actual)
                .all(|(a, b)| (a - b).abs() <= 1e-5)
            {
                return;
            }
            if values == [0.; 2] {
                *master = 0.;
                return;
            }
            *master = master.max(values[0]).max(values[1]);
            [*left, *right] = values.map(|v| (v / *master * 100.).clamp(0., 100.));
        };
        project(
            interpolate(base.chin_degrees(), full.chin_degrees(), 100.),
            out.chin_degrees(),
            &mut out.retouch_double_chin,
            &mut out.retouch_double_chin_fold,
            &mut out.retouch_double_chin_shadow,
        );
        project(
            interpolate(base.beard_degrees(), full.beard_degrees(), 100.),
            out.beard_degrees(),
            &mut out.retouch_beard,
            &mut out.retouch_beard_shadow,
            &mut out.retouch_beard_stubble,
        );
        // The contour floor belongs to the final mixer, never to the disabled endpoint.
        project(
            interpolate(base.stereo_products(), full.stereo_products(), 100.),
            out.stereo_products(),
            &mut out.neutral_gray_stereoscopic,
            &mut out.retouch_feature_lighting,
            &mut out.retouch_contour_lighting,
        );
    }

    fn nasolabial_folds(self, out: &mut AdjustParams) {
        // The renderer uses max(master, side). Blending those three fields
        // separately would dim an unchanged side when unlinking a preset.
        let effective = |p: &AdjustParams| {
            [
                p.retouch_nasolabial_folds_left,
                p.retouch_nasolabial_folds_right,
            ]
            .map(|side| p.retouch_nasolabial_folds.max(side))
        };
        let from = effective(self.base);
        let to = effective(self.full);
        if from == to {
            return;
        }
        let [left, right] = [0, 1].map(|i| lerp_clamped(from[i], to[i], self.t, 0.0, 100.0));
        if left == right {
            out.retouch_nasolabial_folds = left;
            out.retouch_nasolabial_folds_left = 0.0;
            out.retouch_nasolabial_folds_right = 0.0;
        } else {
            out.retouch_nasolabial_folds = 0.0;
            out.retouch_nasolabial_folds_left = left;
            out.retouch_nasolabial_folds_right = right;
        }
    }

    fn reshape(self, out: &mut AdjustParams) {
        blend_fields!(self, out, 0.0, 100.0;
            face_slim, face_slim_left, face_slim_right, face_fluency,
        );
        blend_fields!(self, out, -100.0, 100.0;
            face_small, short_face, v_face, v_face_left, v_face_right, temple, temple_left,
            temple_right, face_width, face_width_left, face_width_right, quangu, quangu_left,
            quangu_right, hegu, hegu_left, hegu_right, chin_len, chin_sharp, chin_sharp_left,
            chin_sharp_right, chin_tuck, dianxiaba, shouxiaba, philtrum, mid_face, lower_face,
            hairline, forehead_width, forehead_height, face3d_pitch, face3d_yaw, face3d_roll,
            brow_thick, brow_thick_left, brow_thick_right, brow_tilt, brow_tilt_left,
            brow_tilt_right, brow_height, brow_height_left, brow_height_right, brow_dist,
            brow_shape, brow_shape_left, brow_shape_right, brow_len, brow_len_left,
            brow_len_right, brow_tail, brow_tail_left, brow_tail_right, eye_size,
            eye_size_left, eye_size_right, pupil_size, pupil_size_left, pupil_size_right,
            eye_height, eye_height_left, eye_height_right, eye_width, eye_width_left,
            eye_width_right, eye_dist, eye_pos, eye_pos_left, eye_pos_right, eye_corner_in,
            eye_corner_in_left, eye_corner_in_right, eye_corner_out, eye_corner_out_left,
            eye_corner_out_right, eye_lid_down, eye_lid_down_left, eye_lid_down_right,
            eye_tilt, eye_tilt_left, eye_tilt_right, nose_size, nose_len, nose_wing,
            nose_bridge, nose_root, nose_tip, nose_shift, mouth_size, mouth_width, mouth_pos,
            mouth_shift, upper_lip, lower_lip, mouth_m, mouth_tilt,
        );
    }

    fn reshape_sides(self, out: &mut AdjustParams) {
        let Self { base, full, t } = self;
        out.eye_dist_left = lerp_opt(
            base.eye_dist_left,
            full.eye_dist_left,
            base.eye_dist,
            full.eye_dist,
            t,
        );
        out.eye_dist_right = lerp_opt(
            base.eye_dist_right,
            full.eye_dist_right,
            base.eye_dist,
            full.eye_dist,
            t,
        );
        out.brow_dist_left = lerp_opt(
            base.brow_dist_left,
            full.brow_dist_left,
            base.brow_dist,
            full.brow_dist,
            t,
        );
        out.brow_dist_right = lerp_opt(
            base.brow_dist_right,
            full.brow_dist_right,
            base.brow_dist,
            full.brow_dist,
            t,
        );
        out.forehead_width_left = lerp_opt(
            base.forehead_width_left,
            full.forehead_width_left,
            base.forehead_width,
            full.forehead_width,
            t,
        );
        out.forehead_width_right = lerp_opt(
            base.forehead_width_right,
            full.forehead_width_right,
            base.forehead_width,
            full.forehead_width,
            t,
        );
        out.forehead_height_left = lerp_opt(
            base.forehead_height_left,
            full.forehead_height_left,
            base.forehead_height,
            full.forehead_height,
            t,
        );
        out.forehead_height_right = lerp_opt(
            base.forehead_height_right,
            full.forehead_height_right,
            base.forehead_height,
            full.forehead_height,
            t,
        );
        out.normalize_reshape_key();
    }

    fn eyes_and_teeth(self, out: &mut AdjustParams) {
        blend_fields!(self, out, 0.0, 100.0;
            smile, smile_3d, retouch_teeth_blemish, teeth_white, teeth_brightness,
            teeth_desaturation, gum_reduce, gum_reduce_left, gum_reduce_right, eye_sym,
            eye_sym_hori, eye_sym_size, eye_bright, eye_bright_white, eye_bright_highlight,
            eye_bright_pupil, retouch_eye_redness, eye_red, retouch_glasses_glare,
            retouch_eyelid, retouch_eyelid_width, retouch_eyelid_length,
            retouch_eyelid_medial_height, retouch_eyelid_lateral_height,
            retouch_eyelid_medial_length, retouch_eyelid_lateral_length, eyelight_amount,
            eyelight_left, eyelight_right,
        );
    }

    fn makeup(self, out: &mut AdjustParams) {
        blend_fields!(self, out, 0.0, 100.0;
            stereo_highlight, stereo_shadow, eye_makeup_stereo, lip_stereo, silkworm,
            retouch_makeup_removal, makeup_theme_amount, makeup_contact_amount,
            makeup_blush_amount, makeup_lip_amount,
        );
        blend_fields!(self, out, -100.0, 100.0;
            brow_enhance, eye_makeup_enhance, eye_makeup_sat, eye_makeup_luma, lip_enhance,
            lip_sat, lip_luma,
        );
    }

    fn makeup_overrides(self, out: &mut AdjustParams) {
        let Self { full, t, .. } = self;
        if let Some(mut mp) = full.makeup_presets {
            if let OverrideState::Preset(ref mut theme) = mp.theme {
                theme.degree = (theme.degree * t).clamp(0.0, 100.0);
            }
            if let OverrideState::Preset(ref mut blush) = mp.blush {
                blush.degree = (blush.degree * t).clamp(0.0, 100.0);
            }
            if let OverrideState::Preset(ref mut contact) = mp.contact {
                contact.degree = (contact.degree * t).clamp(0.0, 100.0);
            }
            if let OverrideState::Preset(ref mut lip) = mp.lip {
                lip.degree = (lip.degree * t).clamp(0.0, 100.0);
            }
            out.makeup_presets = Some(mp);
        }
    }

    fn hair_and_body(self, out: &mut AdjustParams) {
        blend_fields!(self, out, 0.0, 100.0;
            retouch_hair_part, retouch_hair_remove, retouch_hair_remove_bg,
            retouch_hair_remove_person, retouch_hair_strand, retouch_hair_flyaway,
            retouch_hair_smooth, retouch_hair_remove_frizzy, retouch_hair_gloss, retouch_hair_gray, hair_color_amount,
            retouch_hand_veins, retouch_hand_neutral, retouch_foot_veins, body_slim_inc,
            body_fluency, body_height, swan_neck, chest_lift, slim_waist, hips,
            pregnant_protect,
        );
        blend_fields!(self, out, -100.0, 100.0;
            hair_crown, hair_crown_top, hair_volume, hair_volume_left, hair_volume_right,
            retouch_hair_color_unify, body_slim, upper_body_len, waist_len, long_legs,
            long_legs_thigh, long_legs_calf, thigh, calf, little_head, neck_len, slim_neck,
            slim_arm, chest_enlarge,
        );
        let angles = |p: &AdjustParams| {
            [
                p.right_shoulder,
                p.right_shoulder_left,
                p.right_shoulder_right,
            ]
        };
        let widths = |p: &AdjustParams| {
            [
                p.shoulder_width,
                p.shoulder_width_left,
                p.shoulder_width_right,
            ]
        };
        [
            out.right_shoulder,
            out.right_shoulder_left,
            out.right_shoulder_right,
        ] = shoulder_pair(angles(self.base), angles(self.full), self.t, 0.0);
        [
            out.shoulder_width,
            out.shoulder_width_left,
            out.shoulder_width_right,
        ] = shoulder_pair(widths(self.base), widths(self.full), self.t, -100.0);
    }

    fn relight(self, out: &mut AdjustParams, has_amount: bool) {
        let Self { base, full, t } = self;
        blend_fields!(self, out, 0.0, 200.0; relight_ambient, relight_normal_strength);
        blend_fields!(self, out, 0.0, 100.0;
            relight_bg_dim, relight_delight, relight_sss, relight_ao,
        );
        if has_amount {
            let base_relight_amount = if base.relight_enabled {
                base.relight_amount
            } else {
                0.0
            };
            out.relight_amount =
                lerp_clamped(base_relight_amount, full.relight_amount, t, 0.0, 100.0);
        }

        out.relight_anchor = base.relight_anchor;
    }
}

fn eval_curve(points: &[(f32, f32)], x: f32) -> f32 {
    if points.is_empty() {
        return x;
    }
    if x <= points[0].0 {
        return points[0].1;
    }
    let last = points.len() - 1;
    if x >= points[last].0 {
        return points[last].1;
    }
    let idx = points.partition_point(|&(px, _)| px < x);
    if idx == 0 {
        return points[0].1;
    }
    let (x0, y0) = points[idx - 1];
    let (x1, y1) = points[idx];
    let span = (x1 - x0).max(1e-6);
    let frac = ((x - x0) / span).clamp(0.0, 1.0);
    y0 + (y1 - y0) * frac
}

pub(super) fn interpolate_curves(base: &CurveBank, target: &CurveBank, t: f32) -> CurveBank {
    std::array::from_fn(|ch| {
        if base[ch] == target[ch] {
            return base[ch].clone();
        }
        let mut xs: Vec<f32> = base[ch]
            .iter()
            .chain(target[ch].iter())
            .map(|&(x, _)| x)
            .collect();
        xs.sort_by(f32::total_cmp);
        let mut dedup = Vec::with_capacity(xs.len());
        for x in xs {
            if dedup
                .last()
                .is_none_or(|&prev: &f32| (x - prev).abs() > 1e-4)
            {
                dedup.push(x);
            }
        }
        if dedup.len() < 2 {
            return vec![(0.0, 0.0), (1.0, 1.0)];
        }
        dedup
            .into_iter()
            .map(|x| {
                let yb = eval_curve(&base[ch], x);
                let yt = eval_curve(&target[ch], x);
                (x, (yb + (yt - yb) * t).clamp(0.0, 1.0))
            })
            .collect()
    })
}
