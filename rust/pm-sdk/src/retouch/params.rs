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

// Existing projects allow a child to run by itself. In either axis alone the
// calibrated endpoint is 0.4, or 80% of the joint 0.5 endpoint. Bilinear
// interpolation preserves both axes and keeps each child live at master 100.
pub(super) const STEREO_SOLO: f32 = 0.8;

fn stereo_channels(p: &AdjustParams) -> [f32; 2] {
    let m = (p.neutral_gray_stereoscopic / 100.0).clamp(0.0, 1.0);
    [p.retouch_feature_lighting, p.retouch_contour_lighting].map(|level| {
        let c = (level / 100.0).clamp(0.0, 1.0);
        STEREO_SOLO * (m * (1.0 - c) + c * (1.0 - m)) + m * c
    })
}

fn screen_combine(a: f32, b: f32) -> f32 {
    let a = a.clamp(0.0, 100.0);
    let b = b.clamp(0.0, 100.0);
    (100.0 - (100.0 - a) * (100.0 - b) / 100.0).clamp(0.0, 100.0)
}

impl Session {
    /// Pin the same selection for preflight, preprocess, key building and execution.
    /// An explicit AI control remains a request even when its file is missing.
    pub(crate) fn verify_retouch_request(
        &self,
        params: &AdjustParams,
    ) -> Result<Option<pm_ai::model_paths::ModelCatalogGuard>> {
        validate_feature_geometry(params)?;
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
                if spec.id == StageId::EyelidEnhance && pm_ai::eyelid_v2::is_installed(dir) {
                    continue;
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
    let sxb_v2 = features::SxbV2::enabled(dir);
    let (sxb, sxb_shadow) = if sxb_v2 {
        let master = p.retouch_double_chin.clamp(0.0, 100.0);
        let cd = p.retouch_double_chin_fold.clamp(0.0, 100.0);
        let yy = p.retouch_double_chin_shadow.clamp(0.0, 100.0);
        (
            (master * cd / 100.0).clamp(0.0, 100.0),
            (master * yy / 100.0).clamp(0.0, 100.0),
        )
    } else if p.retouch_double_chin_fold > 0.0 || p.retouch_double_chin_shadow > 0.0 {
        (p.retouch_double_chin.clamp(0.0, 100.0), 0.0)
    } else {
        (0.0, 0.0)
    };
    let qhq = screen_combine(p.retouch_beard, p.retouch_beard_shadow);
    let qhz = screen_combine(p.retouch_beard, p.retouch_beard_stubble);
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
        screen_combine(p.retouch_neutral_gray, p.skin_smooth)
    } else if dir.is_none() {
        p.retouch_neutral_gray.clamp(0.0, 100.0)
    } else {
        0.0
    };
    let stereo_installed = features::SkinDbStage::enabled(dir, pm_ai::skin_db::Role::Stereo768);
    let (skin_db_stereo, feature_lighting, contour_lighting) = if stereo_installed {
        let [wg, lk] = stereo_channels(p);
        (100.0 * wg.max(lk), 0.0, 0.0)
    } else {
        (0.0, p.retouch_feature_lighting, p.retouch_contour_lighting)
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
    // Apply the per-region cutoff to the normalized product. Recipes saved
    // with the previous independent controls still activate their own branch.
    let hair_remove = |region: f32, legacy: f32| {
        let strength = (p.retouch_hair_remove.clamp(0.0, 100.0) / 100.0)
            * (region.clamp(0.0, 100.0) / 100.0);
        let degree = if f64::from(strength) < 0.001 { 0.0 } else { strength * 100.0 };
        if legacy > 0.0 { screen_combine(degree, legacy) } else { degree }
    };
    let hair_flyaway = hair_remove(p.retouch_hair_remove_bg, p.retouch_hair_flyaway);
    let hair_strand = hair_remove(p.retouch_hair_remove_person, p.retouch_hair_strand);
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
        qhq,
        qhz,
        p.retouch_neck_wrinkles,
        sxb,
        if p.retouch_armpit_fold / 100.0 > 0.001 { p.retouch_armpit_fold } else { 0.0 },
        feature_lighting,
        contour_lighting,
        p.retouch_teeth_blemish,
        p.retouch_teeth_edge.clamp(0.0, 100.0),
        hair_flyaway,
        p.retouch_hair_smooth,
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
        p.retouch_eyelid,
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
    let mut out = without_retouch_model_params(
        p,
        strengths[StageId::EyeDarkCircles.index()] > 0.0,
        strengths[StageId::FaceDeoil.index()] > 0.0,
        strengths[StageId::EyeWhiten.index()] > 0.0,
        strengths[StageId::BodySkinUnify.index()] > 0.0,
    );
    if strengths[StageId::FaceNeutralGrayFlat.index()] > 0.0 {
        out.skin_smooth = 0.0;
    } else if p.retouch_neutral_gray > 0.0 {
        out.skin_smooth = screen_combine(p.skin_smooth, p.retouch_neutral_gray);
    }
    if strengths[StageId::FaceNeutralGrayStereo.index()] > 0.0 {
        out.neutral_gray_stereoscopic = 0.0;
    }
    out
}

pub(crate) fn without_retouch_model_params(
    mut p: AdjustParams,
    hyq_active: bool,
    qyg_active: bool,
    eye_whiten_active: bool,
    body_skin_unify_active: bool,
) -> AdjustParams {
    p.retouch_textured_smooth = 0.0;
    p.retouch_neutral_gray = 0.0;
    p.retouch_blemish = 0.0;
    p.retouch_acne = 100.0;
    p.retouch_spot = 100.0;
    p.retouch_nasolabial_folds = 0.0;
    p.retouch_nasolabial_folds_left = 0.0;
    p.retouch_nasolabial_folds_right = 0.0;
    p.retouch_face_skin_unify = 0.0;
    p.retouch_body_neutral_gray = 0.0;
    p.retouch_eye_redness = 0.0;
    p.retouch_body_blemish = 0.0;
    p.retouch_body_blemish_deep = 0.0;
    p.retouch_mole = 0.0;
    p.makeup_protect = 0.0;
    p.retouch_forehead_wrinkles = 0.0;
    p.retouch_crow_feet = 0.0;
    p.retouch_eye_bag = 0.0;
    p.retouch_aegyosal_keep = 100.0;
    p.retouch_lip_wrinkles = 0.0;
    p.retouch_neck_wrinkles = 0.0;
    p.retouch_double_chin = 0.0;
    p.retouch_double_chin_fold = 100.0;
    p.retouch_double_chin_shadow = 0.0;
    p.retouch_beard = 0.0;
    p.retouch_beard_protect = 0.0;
    p.retouch_beard_shadow = 0.0;
    p.retouch_beard_stubble = 0.0;
    p.retouch_marionette_lines = 0.0;
    p.retouch_frown_wrinkles = 0.0;
    p.retouch_armpit_fold = 0.0;
    p.retouch_feature_lighting = 0.0;
    p.retouch_contour_lighting = 0.0;
    p.retouch_teeth_blemish = 0.0;
    p.retouch_teeth_edge = 0.0;
    p.retouch_hair_remove = 0.0;
    p.retouch_hair_remove_bg = 100.0;
    p.retouch_hair_remove_person = 100.0;
    p.retouch_hair_flyaway = 0.0;
    p.retouch_hair_smooth = 0.0;
    p.retouch_hair_gloss = 0.0;
    p.retouch_hair_gray = 0.0;
    p.retouch_hair_part = 0.0;
    p.retouch_hair_strand = 0.0;
    p.retouch_hair_color_unify = 0.0;
    p.retouch_clothes_detail = 0.0;
    p.retouch_clothes_coarse = 0.0;
    p.retouch_clothes_top_coarse = 0.0;
    p.retouch_clothes_top_detail = 0.0;
    p.retouch_clothes_bottom_coarse = 0.0;
    p.retouch_clothes_bottom_detail = 0.0;
    p.retouch_clothes_v2 = None;
    p.retouch_hand_veins = 0.0;
    p.retouch_hand_neutral = 0.0;
    p.retouch_nasal_wrinkles = 0.0;
    p.retouch_cheek_wrinkles = 0.0;
    p.retouch_perioral_wrinkles = 0.0;
    p.retouch_glasses_glare = 0.0;
    p.retouch_eyelid_tape = 0.0;
    p.retouch_eyelid_tape_left = 0.0;
    p.retouch_eyelid_tape_right = 0.0;
    p.retouch_foot_veins = 0.0;
    p.retouch_stretch_marks = 0.0;
    p.retouch_teeth_repair = 0.0;
    p.retouch_eyelid = 0.0;
    p.retouch_eyelid_style = 0.0;
    p.retouch_eyelid_width = 50.0;
    p.retouch_eyelid_length = 50.0;
    p.retouch_eyelid_medial_height = 50.0;
    p.retouch_eyelid_lateral_height = 50.0;
    p.retouch_eyelid_medial_length = 50.0;
    p.retouch_eyelid_lateral_length = 50.0;
    p.retouch_makeup_removal = 0.0;
    p.retouch_clavicle = 0.0;
    p.retouch_plump = 0.0;
    p.retouch_jawline = 0.0;
    p.retouch_tattoo_remove = 0.0;
    p.lens_blur_amount = 0.0;
    p.lens_blur_focus = 0.5;
    p.lens_blur_range = 0.2;
    p.lens_blur_catseye = 0.0;
    if body_skin_unify_active || p.body_skin_uniform / 100.0 <= 0.001 {
        p.body_skin_uniform = 0.0;
    }
    if hyq_active || p.dark_circle / 100.0 <= 0.001 {
        p.dark_circle = 0.0;
    }
    if qyg_active {
        p.deoil = 0.0;
    }
    if eye_whiten_active {
        p.eye_red = 0.0;
    }
    p
}

pub(super) fn recipe_has_l3_grading(
    recipe: &Recipe,
    params: &AdjustParams,
    hyq_active: bool,
    qyg_active: bool,
    eye_whiten_active: bool,
    body_skin_unify_active: bool,
) -> Result<bool> {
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
    let l3_key = crate::structured_hash::structured_hash(&without_retouch_model_params(
        *params,
        hyq_active,
        qyg_active,
        eye_whiten_active,
        body_skin_unify_active,
    ))?;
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
        assert_eq!(controls(without_retouch_model_params(p, true, true, true, true)), controls(p));
        assert!(recipe_has_l3_grading(&Recipe::default(), &p, false, false, false, false).unwrap());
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
        let native = without_retouch_model_params(p, false, false, false, false);
        assert_eq!(native.retouch_body_hlsmooth, 75.);
        assert_eq!(native.retouch_body_neutral_gray, 0.);
        assert_eq!(native.retouch_body_blemish, 0.);
    }
}
