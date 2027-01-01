//! Validate recipe inputs before stage selection combines or clamps controls.
use super::*;

pub(crate) fn validate_strengths(p: &AdjustParams) -> Result<()> {
    if let Some(v) = p.retouch_clothes_v2 {
        anyhow::ensure!(v.iter().all(|x| x.is_finite() && (0.0..=100.0).contains(x)),
            "retouchClothesV2 percentages must be finite in [0,100]");
        anyhow::ensure!([p.retouch_clothes_coarse, p.retouch_clothes_detail,
            p.retouch_clothes_top_coarse, p.retouch_clothes_top_detail,
            p.retouch_clothes_bottom_coarse, p.retouch_clothes_bottom_detail] == [0.0; 6],
            "retouchClothesV2 cannot be mixed with legacy clothing controls");
    }
    for value in [
        p.dark_circle,
        p.retouch_textured_smooth,
        p.retouch_neutral_gray,
        p.retouch_blemish,
        p.retouch_acne,
        p.retouch_spot,
        p.retouch_nasolabial_folds,
        p.retouch_face_skin_unify,
        p.retouch_body_hlsmooth,
        p.retouch_body_neutral_gray,
        p.retouch_eye_redness,
        p.eye_red,
        p.retouch_body_blemish,
        p.retouch_body_blemish_deep,
        p.retouch_mole,
        p.retouch_forehead_wrinkles,
        p.retouch_crow_feet,
        p.retouch_eye_bag,
        p.retouch_aegyosal_keep,
        p.retouch_lip_wrinkles,
        p.retouch_neck_wrinkles,
        p.retouch_double_chin,
        p.retouch_double_chin_fold,
        p.retouch_double_chin_shadow,
        p.retouch_beard,
        p.retouch_beard_shadow,
        p.retouch_beard_stubble,
        p.retouch_marionette_lines,
        p.retouch_frown_wrinkles,
        p.retouch_armpit_fold,
        p.retouch_feature_lighting,
        p.retouch_contour_lighting,
        p.retouch_teeth_blemish,
        p.retouch_teeth_edge,
        p.retouch_hair_remove,
        p.retouch_hair_remove_bg,
        p.retouch_hair_remove_person,
        p.retouch_hair_flyaway,
        p.retouch_hair_smooth,
        p.retouch_hair_gloss,
        p.retouch_hair_gray,
        p.retouch_hair_part,
        p.retouch_hair_strand,
        p.retouch_hair_color_unify.abs(),
        p.retouch_clothes_detail,
        p.retouch_clothes_coarse,
        p.retouch_hand_veins,
        p.retouch_hand_neutral,
        p.retouch_nasal_wrinkles,
        p.retouch_cheek_wrinkles,
        p.retouch_perioral_wrinkles,
        p.retouch_glasses_glare,
        p.retouch_eyelid_tape,
        p.retouch_nasolabial_folds_left,
        p.retouch_nasolabial_folds_right,
        p.retouch_eyelid_tape_left,
        p.retouch_eyelid_tape_right,
        p.retouch_beard_protect,
        p.retouch_clothes_top_coarse,
        p.retouch_clothes_top_detail,
        p.retouch_clothes_bottom_coarse,
        p.retouch_clothes_bottom_detail,
        p.retouch_foot_veins,
        p.retouch_stretch_marks,
        p.retouch_teeth_repair,
        p.retouch_eyelid,
        p.retouch_eyelid_style,
        p.retouch_eyelid_width,
        p.retouch_eyelid_length,
        p.retouch_eyelid_medial_height,
        p.retouch_eyelid_lateral_height,
        p.retouch_eyelid_medial_length,
        p.retouch_eyelid_lateral_length,
        p.retouch_makeup_removal,
        p.retouch_clavicle,
        p.retouch_plump,
        p.retouch_jawline,
        p.retouch_tattoo_remove,
    ] {
        anyhow::ensure!(
            value.is_finite() && (0.0..=100.0).contains(&value),
            "AI retouch strengths must be finite in [0,100]; hair color unification allows [-100,100]"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_serialized_retouch_control_rejects_raw_out_of_range_values() {
        let baseline = serde_json::to_value(AdjustParams::default()).unwrap();
        for key in baseline
            .as_object()
            .unwrap()
            .keys()
            .filter(|key| key.starts_with("retouch"))
        {
            let lower = if key == "retouchHairColorUnify" {
                -100.0
            } else {
                0.0
            };
            for value in [lower - 1.0, 101.0, lower, 0.0, 0.5, 100.0] {
                let mut input = baseline.clone();
                input[key] = serde_json::json!(value);
                let recipe = Recipe {
                    params: serde_json::from_value(input).unwrap(),
                    ..Default::default()
                };
                assert_eq!(
                    recipe.validate().is_ok(),
                    (lower..=100.0).contains(&value),
                    "{key}={value}"
                );
            }
        }
    }
    #[test]
    fn stage_combination_cannot_hide_nonfinite_controls() {
        let controls: [fn(&mut AdjustParams) -> &mut f32; 4] = [
            |p| &mut p.retouch_nasolabial_folds,
            |p| &mut p.retouch_mole,
            |p| &mut p.retouch_beard_shadow,
            |p| &mut p.retouch_hair_color_unify,
        ];
        for field in controls {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut recipe = Recipe::default();
                *field(&mut recipe.params) = invalid;
                assert!(recipe.validate().is_err());
            }
        }
    }
}
