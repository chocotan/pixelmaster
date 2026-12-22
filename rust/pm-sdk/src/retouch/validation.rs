//! Validate recipe inputs before stage selection combines or clamps controls.
use super::*;

pub(crate) fn validate_strengths(p: &AdjustParams) -> Result<()> {
    for value in [
        p.dark_circle,
        p.retouch_textured,
        p.retouch_neutral_gray,
        p.retouch_blemish,
        p.retouch_blemish_legacy,
        p.retouch_acne,
        p.retouch_spot,
        p.retouch_blemish_texture,
        p.retouch_flw,
        p.retouch_face_skin_unify,
        p.retouch_body_hlsmooth,
        p.retouch_body_neutral_gray,
        p.retouch_eye_hxs,
        p.retouch_body_blemish,
        p.retouch_body_blemish_deep,
        p.retouch_quzhi,
        p.retouch_ttw,
        p.retouch_yzw,
        p.retouch_qyd,
        p.retouch_wocan_keep,
        p.retouch_cw,
        p.retouch_jw,
        p.retouch_sxb,
        p.retouch_sxb_cd,
        p.retouch_sxb_yy,
        p.retouch_huxu,
        p.retouch_qhq,
        p.retouch_qhz,
        p.retouch_mow,
        p.retouch_czw,
        p.retouch_furu,
        p.retouch_wg,
        p.retouch_lk,
        p.retouch_ycxc,
        p.retouch_ycby,
        p.retouch_qsf,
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
        p.retouch_bbw,
        p.retouch_ljw,
        p.retouch_zzw,
        p.retouch_yjfg,
        p.retouch_sypt,
        p.retouch_flw_left,
        p.retouch_flw_right,
        p.retouch_sypt_left,
        p.retouch_sypt_right,
        p.retouch_huxu_protect,
        p.retouch_clothes_top_coarse,
        p.retouch_clothes_top_detail,
        p.retouch_clothes_bottom_coarse,
        p.retouch_clothes_bottom_detail,
        p.retouch_foot_veins,
        p.retouch_stretch_marks,
        p.retouch_tooth_repair,
        p.retouch_eyelid,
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
            |p| &mut p.retouch_flw,
            |p| &mut p.retouch_quzhi,
            |p| &mut p.retouch_qhq,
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
