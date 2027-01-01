//! Retouch parameter extraction, L1/L2/L3 parameter partitioning, and model-availability lookup.
use super::*;
use pm_ai::retouch_endpoint::RetouchPreset;

mod geometry;
pub(crate) use geometry::{l1_params, l1_params_for_zones, warp_delta_mask};
pub(super) use geometry::{
    geometry_cache_key, l1_cache_key, non_face_l1_params, same_non_liquify_frame_transform,
    strip_liquify_params,
};
mod components;
pub(super) use components::SparseSubParams;

use pm_engine::screen_percent;

impl Session {
    /// Pin the same selection for preflight, preprocess, key building and execution.
    /// An explicit AI control remains a request even when its file is missing.
    pub(crate) fn verify_retouch_request(
        &self,
        params: &AdjustParams,
    ) -> Result<Option<pm_ai::model_paths::ModelCatalogGuard>> {
        let dir = self.config.retouch_models_dir.as_deref();
        if !enabled_with_dir(params, dir) {
            return Ok(None);
        }
        let dir = dir.context("active retouch model requires retouchModelsDir")?;
        let catalog = pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime()?;
        let guard = catalog.enter();
        let mut checked = std::collections::HashSet::new();
        for (strength, spec) in released_degrees(params, Some(dir)).iter().zip(&STAGE_SPECS) {
            if *strength > 0.0 {
                if spec.id == StageId::FaceNeutralGrayFlat {
                    let role = pm_ai::skin_db::Role::Flat768;
                    anyhow::ensure!(
                        pm_ai::skin_db::is_installed(dir, role),
                        "精修模型 skin_db_flat 或模板缺失: {}",
                        dir.join("retouch/face_neutral_gray_flat.onnx").display()
                    );
                    continue;
                }
                if spec.id == StageId::FaceNeutralGrayStereo {
                    let role = pm_ai::skin_db::Role::Stereo768;
                    anyhow::ensure!(
                        pm_ai::skin_db::is_installed(dir, role),
                        "精修模型 skin_db_stereo 或模板缺失: {}",
                        dir.join("retouch/face_neutral_gray_stereo.onnx").display()
                    );
                    continue;
                }
                if spec.id == StageId::FaceDeoil && pm_ai::qyg_v21::is_installed(dir) {
                    continue;
                }
                if spec.id == StageId::EyelidEnhance {
                    if pm_ai::eyelid_v2::is_installed(dir) {
                        continue;
                    }
                    // A legacy generator alone cannot remove an existing crease.
                    anyhow::ensure!(
                        !params.full_monolid_mode(),
                        "monolid removal requires the native eyelid models and alignment template"
                    );
                }
                if (spec.id == StageId::DoubleChin || spec.id == StageId::DoubleChinShadow)
                    && pm_ai::sxb_v2::is_installed(dir)
                {
                    continue;
                }
                if spec.id == StageId::DoubleChinShadow {
                    anyhow::ensure!(
                        pm_ai::sxb_v2::is_installed(dir),
                        "精修模型 sxb_v2 或模板缺失: {}",
                        dir.join("retouch/double_chin_shadow.onnx").display()
                    );
                    continue;
                }
                if spec.id == StageId::LipWrinkles {
                    anyhow::ensure!(
                        pm_ai::cw_v6::is_installed(dir),
                        "精修模型 lip_wrinkles 或模板缺失: {}",
                        dir.join("retouch/lip_wrinkles.template.bin").display()
                    );
                    let model = pm_ai::cw_v6::model_path(dir).context("missing lip_wrinkles.onnx")?;
                    let tpl = pm_ai::cw_v6::template_path(dir).context("missing lip_wrinkles.template.bin")?;
                    for (label, path) in [("lip_wrinkles", model), ("lip_wrinkles.template.bin", tpl)] {
                        let meta = fs::metadata(&path).with_context(|| {
                            format!("精修模型 {label} 缺失或无法访问: {}", path.display())
                        })?;
                        anyhow::ensure!(
                            meta.is_file() && meta.len() > 0,
                            "精修模型 {label} 无效或为空: {}",
                            path.display()
                        );
                    }
                    continue;
                }
                if !checked.insert(spec.preset.key()) {
                    continue;
                }
                if spec.id == StageId::ClothesWrinkle {
                    catalog.clothes_pair_paths(dir)?;
                    continue;
                }
                if spec.id == StageId::HairSmooth {
                    catalog.hair_smooth_paths(dir)?;
                    continue;
                }
                if spec.id == StageId::JawlineEnhance {
                    catalog.jawline_paths(dir)?;
                    continue;
                }
                let paths = pm_ai::model_paths::resolve_retouch_paths(dir, spec.preset.key());
                let meta = fs::metadata(&paths.model).with_context(|| {
                    format!(
                        "精修模型 {} 缺失或无法访问: {}",
                        spec.preset.key(),
                        paths.model.display()
                    )
                })?;
                anyhow::ensure!(
                    meta.is_file() && meta.len() > 0,
                    "精修模型 {} 无效或为空: {}",
                    spec.preset.key(),
                    paths.model.display()
                );
                if let Some(ext) = crate::cache_hub::external_weights_candidate(&paths.model) {
                    let ext_meta = fs::metadata(&ext).with_context(|| {
                        format!(
                            "精修模型 {} 外部权重缺失或无法访问: {}",
                            spec.preset.key(),
                            ext.display()
                        )
                    })?;
                    anyhow::ensure!(
                        ext_meta.is_file() && ext_meta.len() > 0,
                        "精修模型 {} 外部权重无效或为空: {}",
                        spec.preset.key(),
                        ext.display()
                    );
                }
            }
        }
        Ok(Some(guard))
    }

    pub(crate) fn prune_faceless_retouch(&self, params: &mut AdjustParams) {
        // At exactly 0.1% only the no-face fallback is eligible. Prune the
        // working recipe before cache identity and execution are derived.
        if params.retouch_hair_gray / 100.0 == 0.001
            && self.doc.analysis.as_ref().is_some_and(|a| !a.context.faces.is_empty())
        {
            params.retouch_hair_gray = 0.0;
        }
        if !self.doc.analysis.as_ref().is_some_and(|a| a.context.faces.is_empty()) {
            return;
        }
        for (id, value) in [
            (StageId::FaceBlemish, &mut params.retouch_blemish),
            (StageId::FaceTexturedSmooth, &mut params.retouch_textured_smooth),
            (StageId::FaceNeutralGrayFlat, &mut params.retouch_neutral_gray),
            (StageId::FaceSkinUnify, &mut params.retouch_face_skin_unify),
            (StageId::FaceDeoil, &mut params.deoil),
            (StageId::EyeDarkCircles, &mut params.dark_circle),
            (StageId::EyeBag, &mut params.retouch_eye_bag),
            (StageId::EyeRedness, &mut params.retouch_eye_redness),
            (StageId::EyeWhiten, &mut params.eye_red),
        ] {
            if *value > 0.0 {
                *value = 0.0;
                pm_ai::portrait_trace::event("retouch_roi_pruned", || serde_json::json!({
                    "stage": id.component_id(), "preset": id.spec().preset.key(), "reason": "no_faces",
                }));
            }
        }
        params.retouch_aegyosal_keep = 0.0;
    }

    pub(crate) fn retouch_degrees(&self, params: &AdjustParams) -> [f32; COUNT] {
        released_degrees_with_analysis(
            params,
            self.config.retouch_models_dir.as_deref(),
            self.doc.analysis.as_deref(),
        )
    }

    pub(crate) fn retouch_enabled(&self, params: &AdjustParams) -> bool {
        enabled_with_analysis(
            params,
            self.config.retouch_models_dir.as_deref(),
            self.doc.analysis.as_deref(),
        )
    }

    pub(crate) fn retouch_native_params(&self, params: &AdjustParams) -> AdjustParams {
        native_params_with_analysis(
            params,
            self.config.retouch_models_dir.as_deref(),
            self.doc.analysis.as_deref(),
        )
    }
}

/// True when the portrait analysis has a detected face reference bound to a person slot
/// (or when analysis has not yet executed). Reference-conditioned `BodySkinUnify` requires
/// a face crop; faceless photos fall back cleanly to the native GPU `body_skin_uniform` pass.
pub(crate) fn analysis_has_face_reference(
    analysis: Option<&pm_ai::analyzer::PhotoAnalysis>,
) -> bool {
    let Some(a) = analysis else {
        return true;
    };
    !a.context.faces.is_empty() && a.slot_faces().iter().any(|&fid| fid >= 0)
}

pub(crate) fn released_degrees_with_analysis(
    p: &AdjustParams,
    dir: Option<&Path>,
    analysis: Option<&pm_ai::analyzer::PhotoAnalysis>,
) -> [f32; COUNT] {
    let mut out = released_degrees(p, dir);
    if out[StageId::BodySkinUnify.index()] > 0.0 && !analysis_has_face_reference(analysis) {
        out[StageId::BodySkinUnify.index()] = 0.0;
    }
    out
}

pub(crate) fn enabled_with_analysis(
    p: &AdjustParams,
    dir: Option<&Path>,
    analysis: Option<&pm_ai::analyzer::PhotoAnalysis>,
) -> bool {
    released_degrees_with_analysis(p, dir, analysis)
        .iter()
        .any(|&d| d != 0.0)
}

pub(crate) fn native_params_with_analysis(
    p: &AdjustParams,
    dir: Option<&Path>,
    analysis: Option<&pm_ai::analyzer::PhotoAnalysis>,
) -> AdjustParams {
    let strengths = released_degrees_with_analysis(p, dir, analysis);
    strip_native_retouch_stages(*p, &strengths)
}

/// Unbound parameter conversion for recipe validation and inventory mapping.
/// This helper never authorizes a producer. Requests use `released_degrees` instead.
pub(super) fn degrees_with_dir(p: &AdjustParams, dir: Option<&Path>) -> [f32; COUNT] {
    let installed = |preset: RetouchPreset| {
        dir.is_some_and(|d| d.join("retouch").join(format!("{}.onnx", preset.key())).is_file())
    };
    map_degrees(p, dir, installed)
}

/// Preflight verifies each requested model against the catalog and models directory.
pub(crate) fn released_degrees(p: &AdjustParams, dir: Option<&Path>) -> [f32; COUNT] {
    let mut catalog = None;
    map_degrees(p, dir, |preset| {
        let Some(dir) = dir else {
            return false;
        };
        if catalog
            .get_or_insert_with(pm_ai::model_paths::ModelCatalogSnapshot::capture_runtime)
            .as_ref()
            .is_ok_and(|c| c.has_retouch_release(preset.key()))
        {
            return true;
        }
        let model_path = pm_ai::model_paths::resolve_retouch_paths(dir, preset.key()).model;
        fs::metadata(&model_path).is_ok_and(|m| m.is_file() && m.len() > 0)
    })
}

fn map_degrees(
    p: &AdjustParams,
    dir: Option<&Path>,
    mut selected: impl FnMut(RetouchPreset) -> bool,
) -> [f32; COUNT] {
    let [[tc, td], [bc, bd]] = p.clothes_bands();
    // The joint two-stage clothing pyramid applies all coarse/detail & top/bottom weights once.
    let clothes = if tc.max(bc) > 0.0 || td.max(bd) > 0.0 { 100.0 } else { 0.0 };
    let qyd = if p.retouch_eye_bag / 100.0 > 0.001 { p.retouch_eye_bag } else { 0.0 };
    let [fold, shadow] = p.chin_degrees();
    let [sxb, sxb_shadow] = if fold == 0. && shadow == 0. {
        [0., 0.]
    } else if features::SxbV2::enabled(dir) {
        [fold, shadow]
    } else {
        // The single legacy stage applies both products while mixing its patch.
        [p.retouch_double_chin.clamp(0., 100.), 0.]
    };
    let [beard_shadow, beard_stubble] = p.beard_degrees();
    let hyq = if p.dark_circle / 100.0 > 0.001 && selected(RetouchPreset::EyeDarkCircles) {
        p.dark_circle
    } else {
        0.0
    };
    let qyg = if p.deoil != 0.0 && (selected(RetouchPreset::FaceDeoil) || features::QygV21::enabled(dir)) {
        p.deoil
    } else {
        0.0
    };
    let flat_installed = features::SkinDbStage::enabled(dir, pm_ai::skin_db::Role::Flat768);
    let skin_db_flat = if flat_installed {
        screen_percent(p.retouch_neutral_gray, p.skin_smooth)
    } else if dir.is_none() {
        p.retouch_neutral_gray.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let [features_gain, contour_gain] = p.stereo_degrees();
    let stereo = features_gain.max(contour_gain);
    let (skin_db_stereo, feature_lighting, contour_lighting) = if stereo == 0. {
        (0., 0., 0.)
    } else if features::SkinDbStage::enabled(dir, pm_ai::skin_db::Role::Stereo768) {
        (stereo, 0., 0.)
    } else {
        // Older installations have separate 0..100 lighting endpoints.
        (0., features_gain, contour_gain)
    };
    let eye_whiten = if p.eye_red != 0.0 && selected(RetouchPreset::EyeWhiten) {
        p.eye_red
    } else {
        0.0
    };
    // The signed control is stored as a normalized f32 with neutral at 0.5.
    // Test the reference dead zone in that space, retaining exact UI percentages.
    let hair_unify = p.retouch_hair_color_unify;
    let hair_degree = 1.0 - 2.0 * ((hair_unify + 100.0) / 200.0);
    let hair_unify = if hair_degree.abs() > 0.001 { hair_unify } else { 0.0 };
    let [hair_flyaway, hair_strand] = p.hair_remove_degrees();
    [
        if p.retouch_textured_smooth / 100.0 > 0.01 { p.retouch_textured_smooth } else { 0.0 },
        p.retouch_nasolabial_folds
            .max(p.retouch_nasolabial_folds_left)
            .max(p.retouch_nasolabial_folds_right)
            .clamp(0.0, 100.0),
        p.retouch_face_skin_unify,
        if p.retouch_body_neutral_gray / 100.0 > 0.01 { p.retouch_body_neutral_gray } else { 0.0 },
        p.retouch_eye_redness,
        p.retouch_body_blemish,
        p.retouch_body_blemish_deep,
        if p.retouch_mole > 0.5 { 100.0 } else { 0.0 },
        p.retouch_forehead_wrinkles,
        p.retouch_crow_feet,
        hyq,
        qyd,
        0.0, // Qwc has no public control; wocan_keep protects the Qyd delta instead.
        p.retouch_lip_wrinkles,
        p.retouch_marionette_lines,
        p.retouch_frown_wrinkles,
        beard_shadow,
        beard_stubble,
        p.retouch_neck_wrinkles,
        sxb,
        if p.retouch_armpit_fold / 100.0 > 0.001 { p.retouch_armpit_fold } else { 0.0 },
        feature_lighting,
        contour_lighting,
        p.retouch_teeth_blemish,
        p.retouch_teeth_edge.clamp(0.0, 100.0),
        hair_flyaway,
        p.hair_smooth_degree(),
        if p.retouch_hair_gloss / 100.0 > 0.001 { p.retouch_hair_gloss } else { 0.0 },
        if p.retouch_hair_gray / 100.0 >= 0.001 { p.retouch_hair_gray } else { 0.0 },
        if p.retouch_hair_part / 100.0 > 0.001 { p.retouch_hair_part } else { 0.0 },
        hair_strand,
        hair_unify.clamp(0.0, 100.0),
        (-hair_unify).clamp(0.0, 100.0),
        clothes,
        qyg,
        if p.retouch_hand_veins / 100.0 > 0.01 { p.retouch_hand_veins } else { 0.0 },
        if p.retouch_hand_neutral / 100.0 > 0.01 { p.retouch_hand_neutral } else { 0.0 },
        p.retouch_nasal_wrinkles,
        p.retouch_cheek_wrinkles,
        p.retouch_perioral_wrinkles,
        p.retouch_glasses_glare,
        0.0, // Sypt disabled: deployed model has 0/73 real tape recall and 38% bare-eyelid lash FP.
        p.retouch_blemish,
        eye_whiten,
        if p.body_skin_uniform / 100.0 > 0.001 && selected(RetouchPreset::BodySkinUnify) {
            p.body_skin_uniform
        } else {
            0.0
        },
        p.retouch_foot_veins,
        p.retouch_stretch_marks,
        p.retouch_teeth_repair,
        p.effective_eyelid_degree(),
        p.retouch_makeup_removal,
        if p.retouch_clavicle / 100.0 > 0.001 { p.retouch_clavicle } else { 0.0 },
        p.retouch_plump,
        p.retouch_jawline,
        p.retouch_tattoo_remove,
        skin_db_flat,
        skin_db_stereo,
        sxb_shadow,
    ]
}

pub(crate) fn enabled_with_dir(p: &AdjustParams, dir: Option<&Path>) -> bool {
    released_degrees(p, dir).iter().any(|&d| d != 0.0)
}

// Native queries/renders must not receive controls consumed by the SDK's ONNX stages.
#[cfg(any(test, feature = "local-retouch", feature = "wgpu-backend"))]
pub(crate) fn native_params(p: &AdjustParams, dir: Option<&Path>) -> AdjustParams {
    let strengths = released_degrees(p, dir);
    strip_native_retouch_stages(*p, &strengths)
}

pub(crate) fn strip_native_retouch_stages(
    p: AdjustParams,
    strengths: &[f32; COUNT],
) -> AdjustParams {
    let mut out = without_retouch_model_params(p, |stage| strengths[stage.index()] > 0.);
    if strengths[StageId::FaceNeutralGrayFlat.index()] > 0.0 {
        out.skin_smooth = 0.0;
    } else if p.retouch_neutral_gray > 0.0 {
        out.skin_smooth = screen_percent(p.skin_smooth, p.retouch_neutral_gray);
    }
    out
}

/// Remove controls already consumed by SDK stages. A native fallback is
/// retained only when its corresponding model did not own the adjustment.
pub(crate) fn without_retouch_model_params(
    mut p: AdjustParams,
    model_active: impl Fn(StageId) -> bool,
) -> AdjustParams {
    p.reset_sdk_retouch();
    p.reset_lens_blur();
    // The joint and separate lighting models own stereo, even when both
    // child controls are off. Never send the master alone to the GPU.
    p.neutral_gray_stereoscopic = 0.0;
    if model_active(StageId::BodySkinUnify) || p.body_skin_uniform / 100.0 <= 0.001 {
        p.body_skin_uniform = 0.0;
    }
    if model_active(StageId::EyeDarkCircles) || p.dark_circle / 100.0 <= 0.001 {
        p.dark_circle = 0.0;
    }
    if model_active(StageId::FaceDeoil) {
        p.deoil = 0.0;
    }
    if model_active(StageId::EyeWhiten) {
        p.eye_red = 0.0;
    }
    p
}

/// Render planning passes native parameters after stage ownership is resolved.
pub(super) fn recipe_has_l3_grading(recipe: &Recipe, params: &AdjustParams) -> Result<bool> {
    if !recipe.local_curves.is_empty() || recipe.curves != Recipe::default().curves {
        return Ok(true);
    }
    if params.exposure != 0.0
        || params.brightness != 0.0
        || params.contrast != 0.0
        || params.highlights != 0.0
        || params.shadows != 0.0
        || params.whites != 0.0
        || params.blacks != 0.0
        || params.temperature != 0.0
        || params.tint != 0.0
        || params.vibrance != 0.0
        || params.saturation != 0.0
        || params.clarity != 0.0
        || params.dehaze != 0.0
        || params.texture != 0.0
        || params.vignette != 0.0
        || params.skin_smooth != 0.0
        || params.skin_whiten != 0.0
        || params.skin_ruddy != 0.0
        || params.face_bright != 0.0
        || params.lt_exposure != 0.0
    {
        return Ok(true);
    }
    let l1_key = crate::structured_hash::structured_hash(&l1_params(params))?;
    let l3_key = crate::structured_hash::structured_hash(params)?;
    Ok(l1_key != l3_key)
}

#[cfg(test)]
mod body_hlf_native_tests {
    use super::*;

    #[test]
    fn body_hlf_native_keeps_all_six_controls_without_nn_stages() {
        let p = AdjustParams {
            face_hl_smooth: 37., face_hl_high: 63., face_hl_low: 81.,
            retouch_body_hlsmooth: 49., body_hl_high: 22., body_hl_low: 94.,
            ..AdjustParams::default()
        };
        let controls = |p: AdjustParams| [p.face_hl_smooth, p.face_hl_high, p.face_hl_low,
            p.retouch_body_hlsmooth, p.body_hl_high, p.body_hl_low];
        assert_eq!(controls(without_retouch_model_params(p, |_| true)), controls(p));
        assert!(recipe_has_l3_grading(&Recipe::default(), &p).unwrap());
        for dir in [None, Some(Path::new("ml/data/hlf-no-model-fixture"))] {
            assert!(degrees_with_dir(&p, dir).iter().all(|&d| d == 0.));
            assert_eq!(controls(native_params(&p, dir)), [37., 63., 81., 49., 22., 94.]);
        }
    }

    #[test]
    fn retired_body_hlf_files_do_not_change_production_material_identity() -> Result<()> {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../ml/qa/retouch/body-hlf-retirement");
        fs::create_dir_all(&root)?;
        let directory = tempfile::tempdir_in(root)?;
        let dir = directory.path();
        let session = Session::new(crate::SdkConfig::default())?;
        let identity = session.render_material_identity(&AdjustParams::default(), Some(dir))?;
        let p = AdjustParams {retouch_body_hlsmooth: 75., ..AdjustParams::default()};
        for model in [dir.join("body_hlsmooth.onnx"), dir.join("retouch/body_hlsmooth.onnx")] {
            fs::create_dir_all(model.parent().unwrap())?;
            for bytes in [b"invalid retired model".as_slice(), b"changed retired model contents".as_slice()] {
                fs::write(&model, bytes)?;
                assert_eq!(session.render_material_identity(&p, Some(dir))?, identity);
                assert!(degrees_with_dir(&p, Some(dir)).iter().all(|&d| d == 0.));
                assert_eq!(native_params(&p, Some(dir)).retouch_body_hlsmooth, 75.);
            }
        }
        // An inactive registered producer is also outside this material scope.
        let model = pm_ai::model_paths::resolve_retouch_paths(dir, RetouchPreset::FaceBlemish.key()).model;
        fs::create_dir_all(model.parent().unwrap())?;
        fs::write(model, b"registered producer")?;
        assert_eq!(session.render_material_identity(&p, Some(dir))?, identity);
        Ok(())
    }

    #[test]
    fn body_hlf_native_does_not_disable_unrelated_models() {
        let p = AdjustParams {retouch_body_hlsmooth: 75., retouch_body_neutral_gray: 21., retouch_body_blemish: 34., ..AdjustParams::default()};
        let d = degrees_with_dir(&p, None);
        assert_eq!(d[StageId::BodyNeutralGray.index()], 21.);
        assert_eq!(d[StageId::BodyBlemish.index()], 34.);
        let native = without_retouch_model_params(p, |_| false);
        assert_eq!(native.retouch_body_hlsmooth, 75.);
        assert_eq!(native.retouch_body_neutral_gray, 0.);
        assert_eq!(native.retouch_body_blemish, 0.);
    }
}
