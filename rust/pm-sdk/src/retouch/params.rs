//! Retouch parameter extraction, L1/L2/L3 parameter partitioning, and model-availability lookup.
use super::*;
use pm_ai::retouch_endpoint::RetouchPreset;

#[derive(Clone, Copy, Debug)]
pub(super) struct SparseSubParams {
    pub(super) wocan_keep: f32,
    pub(super) sxb_master: f32,
    pub(super) sxb_cd: f32,
    pub(super) sxb_yy: f32,
    pub(super) blemish_acne: f32,
    pub(super) blemish_spot: f32,
    pub(super) flw_left: f32,
    pub(super) flw_right: f32,
    pub(super) sypt_left: f32,
    pub(super) sypt_right: f32,
    pub(super) huxu_protect: f32,
    pub(super) clothes_coarse_top: f32,
    pub(super) clothes_coarse_bottom: f32,
    pub(super) clothes_detail_top: f32,
    pub(super) clothes_detail_bottom: f32,
    pub(super) stereo_wg: f32,
    pub(super) stereo_lk: f32,
    pub(super) eyelid_style: f32,
    pub(super) eyelid_width: f32,
    pub(super) eyelid_length: f32,
    pub(super) eyelid_medial_height: f32,
    pub(super) eyelid_lateral_height: f32,
    pub(super) eyelid_medial_length: f32,
    pub(super) eyelid_lateral_length: f32,
}

impl Default for SparseSubParams {
    fn default() -> Self {
        Self {
            wocan_keep: 0.0,
            sxb_master: 0.0,
            sxb_cd: 1.0,
            sxb_yy: 0.0,
            blemish_acne: 1.0,
            blemish_spot: 1.0,
            flw_left: 0.0,
            flw_right: 0.0,
            sypt_left: 0.0,
            sypt_right: 0.0,
            huxu_protect: 0.0,
            clothes_coarse_top: 0.0,
            clothes_coarse_bottom: 0.0,
            clothes_detail_top: 0.0,
            clothes_detail_bottom: 0.0,
            stereo_wg: 0.0,
            stereo_lk: 0.0,
            eyelid_style: 0.0,
            eyelid_width: 50.0,
            eyelid_length: 50.0,
            eyelid_medial_height: 50.0,
            eyelid_lateral_height: 50.0,
            eyelid_medial_length: 50.0,
            eyelid_lateral_length: 50.0,
        }
    }
}

impl SparseSubParams {
    pub(super) fn from_params(p: &AdjustParams) -> Self {
        let [[clothes_coarse_top, clothes_detail_top], [clothes_coarse_bottom, clothes_detail_bottom]] = p.clothes_bands();
        let [stereo_wg, stereo_lk] = stereo_channels(p);
        Self {
            wocan_keep: (p.retouch_aegyosal_keep / 100.0).clamp(0.0, 1.0),
            sxb_master: (p.retouch_double_chin / 100.0).clamp(0.0, 1.0),
            sxb_cd: (p.retouch_double_chin_fold / 100.0).clamp(0.0, 1.0),
            sxb_yy: (p.retouch_double_chin_shadow / 100.0).clamp(0.0, 1.0),
            blemish_acne: (p.retouch_acne / 100.0).clamp(0.0, 1.0),
            blemish_spot: (p.retouch_spot / 100.0).clamp(0.0, 1.0),
            flw_left: (p.retouch_nasolabial_folds.max(p.retouch_nasolabial_folds_left) / 100.0).clamp(0.0, 1.0),
            flw_right: (p.retouch_nasolabial_folds.max(p.retouch_nasolabial_folds_right) / 100.0).clamp(0.0, 1.0),
            sypt_left: ((p.retouch_eyelid_tape + p.retouch_eyelid_tape_left) / 100.0).clamp(0.0, 1.0),
            sypt_right: ((p.retouch_eyelid_tape + p.retouch_eyelid_tape_right) / 100.0).clamp(0.0, 1.0),
            huxu_protect: (p.retouch_beard_protect / 100.0).clamp(0.0, 1.0),
            clothes_coarse_top,
            clothes_coarse_bottom,
            clothes_detail_top,
            clothes_detail_bottom,
            stereo_wg,
            stereo_lk,
            eyelid_style: p.retouch_eyelid_style.clamp(0.0, 100.0),
            eyelid_width: p.retouch_eyelid_width.clamp(0.0, 100.0),
            eyelid_length: p.retouch_eyelid_length.clamp(0.0, 100.0),
            eyelid_medial_height: p.retouch_eyelid_medial_height.clamp(0.0, 100.0),
            eyelid_lateral_height: p.retouch_eyelid_lateral_height.clamp(0.0, 100.0),
            eyelid_medial_length: p.retouch_eyelid_medial_length.clamp(0.0, 100.0),
            eyelid_lateral_length: p.retouch_eyelid_lateral_length.clamp(0.0, 100.0),
        }
    }

    pub(super) fn cache_key(self) -> [u32; 24] {
        [
            (self.wocan_keep.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_master.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_cd.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_yy.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.blemish_acne.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.blemish_spot.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.flw_left.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.flw_right.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sypt_left.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sypt_right.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.huxu_protect.clamp(0.0, 1.0) * 1000.0).round() as u32,
            self.clothes_coarse_top.to_bits(),
            self.clothes_coarse_bottom.to_bits(),
            self.clothes_detail_top.to_bits(),
            self.clothes_detail_bottom.to_bits(),
            (self.stereo_wg.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.stereo_lk.clamp(0.0, 1.0) * 1000.0).round() as u32,
            self.eyelid_style.round().clamp(0.0, 100.0) as u32,
            (self.eyelid_width.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_length.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_medial_height.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_lateral_height.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_medial_length.clamp(0.0, 100.0) * 10.0).round() as u32,
            (self.eyelid_lateral_length.clamp(0.0, 100.0) * 10.0).round() as u32,
        ]
    }
}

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

pub(crate) fn l1_params(p: &AdjustParams) -> AdjustParams {
    let mut out = AdjustParams {
        crop: p.crop,
        rotate: p.rotate,
        zoom: p.zoom,
        pan_x: p.pan_x,
        pan_y: p.pan_y,
        distortion: p.distortion,
        chromatic_aberration: p.chromatic_aberration,
        keystone_v: p.keystone_v,
        keystone_h: p.keystone_h,
        lens_profile_mode: p.lens_profile_mode,
        lens_distortion_amount: p.lens_distortion_amount,
        lens_tca_amount: p.lens_tca_amount,
        lens_vignette_amount: p.lens_vignette_amount,
        lens_auto_crop: p.lens_auto_crop,
        active_face: p.active_face,
        role_beauty_enabled: p.role_beauty_enabled,
        active_role_filter: p.active_role_filter,
        face_role_overrides: p.face_role_overrides,
        face_slim: p.face_slim,
        face_slim_left: p.face_slim_left,
        face_slim_right: p.face_slim_right,
        face_fluency: p.face_fluency,
        face_small: p.face_small,
        v_face: p.v_face,
        chin_len: p.chin_len,
        chin_sharp: p.chin_sharp,
        eye_size: p.eye_size,
        eye_dist: p.eye_dist,
        reshape_sides_version: p.reshape_sides_version,
        eye_dist_left: p.eye_dist_left,
        eye_dist_right: p.eye_dist_right,
        nose_size: p.nose_size,
        mouth_size: p.mouth_size,
        mouth_width: p.mouth_width,
        quangu: p.quangu,
        hegu: p.hegu,
        face_width: p.face_width,
        temple: p.temple,
        dianxiaba: p.dianxiaba,
        shouxiaba: p.shouxiaba,
        eye_width: p.eye_width,
        eye_height: p.eye_height,
        eye_tilt: p.eye_tilt,
        eye_corner_in: p.eye_corner_in,
        eye_corner_out: p.eye_corner_out,
        eye_lid_down: p.eye_lid_down,
        nose_len: p.nose_len,
        nose_tip: p.nose_tip,
        nose_wing: p.nose_wing,
        nose_bridge: p.nose_bridge,
        nose_root: p.nose_root,
        mouth_pos: p.mouth_pos,
        upper_lip: p.upper_lip,
        lower_lip: p.lower_lip,
        brow_height: p.brow_height,
        brow_thick: p.brow_thick,
        brow_len: p.brow_len,
        brow_tilt: p.brow_tilt,
        brow_tail: p.brow_tail,
        hairline: p.hairline,
        hair_crown: p.hair_crown,
        hair_crown_top: p.hair_crown_top,
        hair_volume: p.hair_volume,
        hair_volume_left: p.hair_volume_left,
        hair_volume_right: p.hair_volume_right,
        sym_liquify: p.sym_liquify,
        smile: p.smile,
        body_slim: p.body_slim,
        body_slim_inc: p.body_slim_inc,
        body_height: p.body_height,
        little_head: p.little_head,
        neck_len: p.neck_len,
        slim_neck: p.slim_neck,
        swan_neck: p.swan_neck,
        right_shoulder: p.right_shoulder,
        slim_arm: p.slim_arm,
        slim_waist: p.slim_waist,
        hips: p.hips,
        thigh: p.thigh,
        calf: p.calf,
        pregnant_protect: p.pregnant_protect,
        body_bg_protect: p.body_bg_protect,
        long_legs: p.long_legs,
        v_face_left: p.v_face_left,
        v_face_right: p.v_face_right,
        temple_left: p.temple_left,
        temple_right: p.temple_right,
        face_width_left: p.face_width_left,
        face_width_right: p.face_width_right,
        quangu_left: p.quangu_left,
        quangu_right: p.quangu_right,
        hegu_left: p.hegu_left,
        hegu_right: p.hegu_right,
        chin_sharp_left: p.chin_sharp_left,
        chin_sharp_right: p.chin_sharp_right,
        short_face: p.short_face,
        chin_tuck: p.chin_tuck,
        philtrum: p.philtrum,
        mid_face: p.mid_face,
        lower_face: p.lower_face,
        forehead_width: p.forehead_width,
        forehead_width_left: p.forehead_width_left,
        forehead_width_right: p.forehead_width_right,
        forehead_height: p.forehead_height,
        forehead_height_left: p.forehead_height_left,
        forehead_height_right: p.forehead_height_right,
        pupil_size: p.pupil_size,
        eye_pos: p.eye_pos,
        nose_shift: p.nose_shift,
        mouth_shift: p.mouth_shift,
        mouth_m: p.mouth_m,
        mouth_tilt: p.mouth_tilt,
        brow_dist: p.brow_dist,
        brow_dist_left: p.brow_dist_left,
        brow_dist_right: p.brow_dist_right,
        brow_shape: p.brow_shape,
        body_fluency: p.body_fluency,
        chest_enlarge: p.chest_enlarge,
        chest_lift: p.chest_lift,
        shoulder_width: p.shoulder_width,
        waist_len: p.waist_len,
        upper_body_len: p.upper_body_len,
        long_legs_thigh: p.long_legs_thigh,
        long_legs_calf: p.long_legs_calf,
        eye_size_left: p.eye_size_left,
        eye_size_right: p.eye_size_right,
        pupil_size_left: p.pupil_size_left,
        pupil_size_right: p.pupil_size_right,
        eye_height_left: p.eye_height_left,
        eye_height_right: p.eye_height_right,
        eye_width_left: p.eye_width_left,
        eye_width_right: p.eye_width_right,
        eye_pos_left: p.eye_pos_left,
        eye_pos_right: p.eye_pos_right,
        eye_corner_in_left: p.eye_corner_in_left,
        eye_corner_in_right: p.eye_corner_in_right,
        eye_corner_out_left: p.eye_corner_out_left,
        eye_corner_out_right: p.eye_corner_out_right,
        eye_lid_down_left: p.eye_lid_down_left,
        eye_lid_down_right: p.eye_lid_down_right,
        eye_tilt_left: p.eye_tilt_left,
        eye_tilt_right: p.eye_tilt_right,
        brow_thick_left: p.brow_thick_left,
        brow_thick_right: p.brow_thick_right,
        brow_tilt_left: p.brow_tilt_left,
        brow_tilt_right: p.brow_tilt_right,
        brow_height_left: p.brow_height_left,
        brow_height_right: p.brow_height_right,
        brow_shape_left: p.brow_shape_left,
        brow_shape_right: p.brow_shape_right,
        brow_len_left: p.brow_len_left,
        brow_len_right: p.brow_len_right,
        brow_tail_left: p.brow_tail_left,
        brow_tail_right: p.brow_tail_right,
        gum_reduce: p.gum_reduce,
        gum_reduce_left: p.gum_reduce_left,
        gum_reduce_right: p.gum_reduce_right,
        eye_sym: p.eye_sym,
        eye_sym_hori: p.eye_sym_hori,
        eye_sym_size: p.eye_sym_size,
        eye_sym_ref: p.eye_sym_ref,
        face3d_pitch: p.face3d_pitch,
        face3d_yaw: p.face3d_yaw,
        face3d_roll: p.face3d_roll,
        smile_3d: p.smile_3d,
        ai_denoise_amount: p.ai_denoise_amount,
        profile_amount: p.profile_amount,
        ..AdjustParams::default()
    };
    out.normalize_reshape_key();
    out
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

pub(crate) fn l1_params_for_zones(p: &AdjustParams, zones: WarpZoneMask) -> AdjustParams {
    let mut out = l1_params(p);
    if !zones.intersects(WarpZoneMask::GLOBAL_FRAME) {
        out.crop = crate::CropSettings::default();
        out.rotate = 0.0;
        out.zoom = 1.0;
        out.pan_x = 0.0;
        out.pan_y = 0.0;
        out.distortion = 0.0;
        out.chromatic_aberration = 0.0;
        out.keystone_v = 0.0;
        out.keystone_h = 0.0;
        let def = AdjustParams::default();
        out.lens_profile_mode = def.lens_profile_mode;
        out.lens_distortion_amount = def.lens_distortion_amount;
        out.lens_tca_amount = def.lens_tca_amount;
        out.lens_vignette_amount = def.lens_vignette_amount;
        out.lens_auto_crop = def.lens_auto_crop;
        out.ai_denoise_amount = 0.0;
        out.profile_amount = 0.0;
        out.lens_blur_amount = 0.0;
        out.lens_blur_focus = 0.5;
        out.lens_blur_range = 0.2;
        out.lens_blur_catseye = 0.0;
    }
    if !zones.intersects(WarpZoneMask::EYE) {
        out.eye_size = 0.0;
        out.eye_dist = 0.0;
        out.eye_dist_left = None;
        out.eye_dist_right = None;
        out.eye_width = 0.0;
        out.eye_height = 0.0;
        out.eye_tilt = 0.0;
        out.eye_corner_in = 0.0;
        out.eye_corner_out = 0.0;
        out.eye_lid_down = 0.0;
        out.pupil_size = 0.0;
        out.eye_pos = 0.0;
        out.brow_height = 0.0;
        out.brow_thick = 0.0;
        out.brow_len = 0.0;
        out.brow_tilt = 0.0;
        out.brow_tail = 0.0;
        out.brow_dist = 0.0;
        out.brow_dist_left = None;
        out.brow_dist_right = None;
        out.brow_shape = 0.0;
        out.eye_size_left = 0.0;
        out.eye_size_right = 0.0;
        out.pupil_size_left = 0.0;
        out.pupil_size_right = 0.0;
        out.eye_height_left = 0.0;
        out.eye_height_right = 0.0;
        out.eye_width_left = 0.0;
        out.eye_width_right = 0.0;
        out.eye_pos_left = 0.0;
        out.eye_pos_right = 0.0;
        out.eye_corner_in_left = 0.0;
        out.eye_corner_in_right = 0.0;
        out.eye_corner_out_left = 0.0;
        out.eye_corner_out_right = 0.0;
        out.eye_lid_down_left = 0.0;
        out.eye_lid_down_right = 0.0;
        out.eye_tilt_left = 0.0;
        out.eye_tilt_right = 0.0;
        out.brow_thick_left = 0.0;
        out.brow_thick_right = 0.0;
        out.brow_tilt_left = 0.0;
        out.brow_tilt_right = 0.0;
        out.brow_height_left = 0.0;
        out.brow_height_right = 0.0;
        out.brow_shape_left = 0.0;
        out.brow_shape_right = 0.0;
        out.brow_len_left = 0.0;
        out.brow_len_right = 0.0;
        out.brow_tail_left = 0.0;
        out.brow_tail_right = 0.0;
        out.eye_sym = 0.0;
        out.eye_sym_hori = 100.0;
        out.eye_sym_size = 100.0;
        out.eye_sym_ref = 0.0;
    }
    if !zones.intersects(WarpZoneMask::NOSE) {
        out.nose_size = 0.0;
        out.nose_len = 0.0;
        out.nose_tip = 0.0;
        out.nose_wing = 0.0;
        out.nose_bridge = 0.0;
        out.nose_root = 0.0;
        out.nose_shift = 0.0;
    }
    if !zones.intersects(WarpZoneMask::MOUTH) {
        out.mouth_size = 0.0;
        out.mouth_width = 0.0;
        out.mouth_pos = 0.0;
        out.upper_lip = 0.0;
        out.lower_lip = 0.0;
        out.mouth_shift = 0.0;
        out.mouth_m = 0.0;
        out.mouth_tilt = 0.0;
        out.philtrum = 0.0;
        out.gum_reduce = 0.0;
        out.gum_reduce_left = 0.0;
        out.gum_reduce_right = 0.0;
    }
    // Both corner controls affect the lips and adjacent cheek. Invalidate
    // mouth-dependent dental stages even for a 3D-only smile edit.
    if !zones.intersects(WarpZoneMask::MOUTH.union(WarpZoneMask::LOWER_JAW_CHEEK)) {
        out.smile = 0.0;
        out.smile_3d = 0.0;
    }
    if ![
        WarpZoneMask::LOWER_JAW_CHEEK,
        WarpZoneMask::EYE,
        WarpZoneMask::NOSE,
        WarpZoneMask::MOUTH,
        WarpZoneMask::HAIR,
    ].into_iter().any(|zone| zones.intersects(zone)) {
        out.face_small = 0.0;
    }
    if !zones.intersects(WarpZoneMask::LOWER_JAW_CHEEK) {
        out.face_slim = 0.0;
        out.face_slim_left = 0.0;
        out.face_slim_right = 0.0;
        out.face_fluency = 0.0;
        out.v_face = 0.0;
        out.chin_len = 0.0;
        out.chin_sharp = 0.0;
        out.quangu = 0.0;
        out.hegu = 0.0;
        out.face_width = 0.0;
        out.temple = 0.0;
        out.dianxiaba = 0.0;
        out.shouxiaba = 0.0;
        out.sym_liquify = 0.0;
        out.v_face_left = 0.0;
        out.v_face_right = 0.0;
        out.temple_left = 0.0;
        out.temple_right = 0.0;
        out.face_width_left = 0.0;
        out.face_width_right = 0.0;
        out.quangu_left = 0.0;
        out.quangu_right = 0.0;
        out.hegu_left = 0.0;
        out.hegu_right = 0.0;
        out.chin_sharp_left = 0.0;
        out.chin_sharp_right = 0.0;
        out.short_face = 0.0;
        out.chin_tuck = 0.0;
        out.mid_face = 0.0;
        out.lower_face = 0.0;
        out.forehead_width = 0.0;
        out.forehead_width_left = None;
        out.forehead_width_right = None;
        out.forehead_height = 0.0;
        out.forehead_height_left = None;
        out.forehead_height_right = None;
        out.retouch_double_chin = 0.0;
        out.retouch_double_chin_fold = 100.0;
        out.retouch_double_chin_shadow = 0.0;
        out.face3d_pitch = 0.0;
        out.face3d_yaw = 0.0;
        out.face3d_roll = 0.0;
    }
    if !zones.intersects(WarpZoneMask::BODY) {
        out.body_slim = 0.0;
        out.body_slim_inc = 0.0;
        out.body_height = 0.0;
        out.little_head = 0.0;
        out.neck_len = 0.0;
        out.slim_neck = 0.0;
        out.swan_neck = 0.0;
        out.right_shoulder = 0.0;
        out.slim_arm = 0.0;
        out.slim_waist = 0.0;
        out.hips = 0.0;
        out.thigh = 0.0;
        out.calf = 0.0;
        out.pregnant_protect = 0.0;
        out.body_bg_protect = 1.0;
        out.long_legs = 0.0;
        out.body_fluency = 0.0;
        out.chest_enlarge = 0.0;
        out.chest_lift = 0.0;
        out.shoulder_width = 0.0;
        out.waist_len = 0.0;
        out.upper_body_len = 0.0;
        out.long_legs_thigh = 0.0;
        out.long_legs_calf = 0.0;
    }
    if !zones.intersects(WarpZoneMask::HAIR) {
        out.hairline = 0.0;
        out.hair_crown = 0.0;
        out.hair_crown_top = 0.0;
        out.hair_volume = 0.0;
        out.hair_volume_left = 0.0;
        out.hair_volume_right = 0.0;
    }
    out.normalize_reshape_key();
    out
}

/// Exact bitmask of which anatomical warp zones changed between `a` and `b`.
pub(crate) fn warp_delta_mask(a: &AdjustParams, b: &AdjustParams) -> WarpZoneMask {
    let mut delta = WarpZoneMask::NONE;
    if (a.active_face - b.active_face).abs() > 1e-4
        || crate::retouch::role_routing::role_policy_key(a)
            != crate::retouch::role_routing::role_policy_key(b)
    {
        return WarpZoneMask::ALL;
    }
    for (zone, eq) in [
        (
            WarpZoneMask::GLOBAL_FRAME,
            a.crop == b.crop
                && a.rotate.to_bits() == b.rotate.to_bits()
                && a.zoom.to_bits() == b.zoom.to_bits()
                && a.pan_x.to_bits() == b.pan_x.to_bits()
                && a.pan_y.to_bits() == b.pan_y.to_bits()
                && a.distortion.to_bits() == b.distortion.to_bits()
                && a.chromatic_aberration.to_bits() == b.chromatic_aberration.to_bits()
                && a.keystone_v.to_bits() == b.keystone_v.to_bits()
                && a.keystone_h.to_bits() == b.keystone_h.to_bits()
                && a.lens_profile_mode.to_bits() == b.lens_profile_mode.to_bits()
                && a.lens_distortion_amount.to_bits() == b.lens_distortion_amount.to_bits()
                && a.lens_tca_amount.to_bits() == b.lens_tca_amount.to_bits()
                && a.lens_vignette_amount.to_bits() == b.lens_vignette_amount.to_bits()
                && a.lens_auto_crop.to_bits() == b.lens_auto_crop.to_bits()
                && a.ai_denoise_amount.to_bits() == b.ai_denoise_amount.to_bits()
                && a.profile_amount.to_bits() == b.profile_amount.to_bits()
                && a.body_height.to_bits() == b.body_height.to_bits()
                && a.long_legs.to_bits() == b.long_legs.to_bits()
                && a.long_legs_thigh.to_bits() == b.long_legs_thigh.to_bits()
                && a.long_legs_calf.to_bits() == b.long_legs_calf.to_bits(),
        ),
        (
            WarpZoneMask::EYE,
            crate::structured_hash::structured_hash(&l1_params_for_zones(a, WarpZoneMask::EYE)).ok()
                == crate::structured_hash::structured_hash(&l1_params_for_zones(b, WarpZoneMask::EYE)).ok(),
        ),
        (
            WarpZoneMask::NOSE,
            crate::structured_hash::structured_hash(&l1_params_for_zones(a, WarpZoneMask::NOSE)).ok()
                == crate::structured_hash::structured_hash(&l1_params_for_zones(b, WarpZoneMask::NOSE)).ok(),
        ),
        (
            WarpZoneMask::MOUTH,
            crate::structured_hash::structured_hash(&l1_params_for_zones(a, WarpZoneMask::MOUTH)).ok()
                == crate::structured_hash::structured_hash(&l1_params_for_zones(b, WarpZoneMask::MOUTH)).ok(),
        ),
        (
            WarpZoneMask::LOWER_JAW_CHEEK,
            crate::structured_hash::structured_hash(&l1_params_for_zones(a, WarpZoneMask::LOWER_JAW_CHEEK)).ok()
                == crate::structured_hash::structured_hash(&l1_params_for_zones(b, WarpZoneMask::LOWER_JAW_CHEEK)).ok(),
        ),
        (
            WarpZoneMask::BODY,
            crate::structured_hash::structured_hash(&l1_params_for_zones(a, WarpZoneMask::BODY)).ok()
                == crate::structured_hash::structured_hash(&l1_params_for_zones(b, WarpZoneMask::BODY)).ok(),
        ),
        (
            WarpZoneMask::HAIR,
            crate::structured_hash::structured_hash(&l1_params_for_zones(a, WarpZoneMask::HAIR)).ok()
                == crate::structured_hash::structured_hash(&l1_params_for_zones(b, WarpZoneMask::HAIR)).ok(),
        ),
    ] {
        if !eq {
            delta = delta.union(zone);
        }
    }
    delta
}

pub(super) fn non_face_l1_params(p: &AdjustParams) -> AdjustParams {
    let mut nf = l1_params_for_zones(
        p,
        WarpZoneMask::GLOBAL_FRAME
            .union(WarpZoneMask::BODY)
            .union(WarpZoneMask::HAIR),
    );
    nf.hair_volume = 0.0;
    nf.hair_volume_left = 0.0;
    nf.hair_volume_right = 0.0;
    nf
}

/// Return a copy of `p` with all face/body/hair liquify warp sliders reset to defaults while
/// preserving every L3 grading, crop/lens, retouch strength, and overlay parameter.
pub(super) fn strip_liquify_params(p: &AdjustParams) -> AdjustParams {
    let mut out = *p;
    // Eye & brow liquify
    out.eye_size = 0.0;
    out.eye_dist = 0.0;
    out.eye_dist_left = None;
    out.eye_dist_right = None;
    out.reshape_sides_version = None;
    out.eye_width = 0.0;
    out.eye_height = 0.0;
    out.eye_tilt = 0.0;
    out.eye_corner_in = 0.0;
    out.eye_corner_out = 0.0;
    out.eye_lid_down = 0.0;
    out.pupil_size = 0.0;
    out.eye_pos = 0.0;
    out.brow_height = 0.0;
    out.brow_thick = 0.0;
    out.brow_len = 0.0;
    out.brow_tilt = 0.0;
    out.brow_tail = 0.0;
    out.brow_dist = 0.0;
    out.brow_dist_left = None;
    out.brow_dist_right = None;
    out.brow_shape = 0.0;
    out.eye_size_left = 0.0;
    out.eye_size_right = 0.0;
    out.pupil_size_left = 0.0;
    out.pupil_size_right = 0.0;
    out.eye_height_left = 0.0;
    out.eye_height_right = 0.0;
    out.eye_width_left = 0.0;
    out.eye_width_right = 0.0;
    out.eye_pos_left = 0.0;
    out.eye_pos_right = 0.0;
    out.eye_corner_in_left = 0.0;
    out.eye_corner_in_right = 0.0;
    out.eye_corner_out_left = 0.0;
    out.eye_corner_out_right = 0.0;
    out.eye_lid_down_left = 0.0;
    out.eye_lid_down_right = 0.0;
    out.eye_tilt_left = 0.0;
    out.eye_tilt_right = 0.0;
    out.brow_thick_left = 0.0;
    out.brow_thick_right = 0.0;
    out.brow_tilt_left = 0.0;
    out.brow_tilt_right = 0.0;
    out.brow_height_left = 0.0;
    out.brow_height_right = 0.0;
    out.brow_shape_left = 0.0;
    out.brow_shape_right = 0.0;
    out.brow_len_left = 0.0;
    out.brow_len_right = 0.0;
    out.brow_tail_left = 0.0;
    out.brow_tail_right = 0.0;
    out.eye_sym = 0.0;
    out.eye_sym_hori = 100.0;
    out.eye_sym_size = 100.0;
    out.eye_sym_ref = 0.0;
    // Nose liquify
    out.nose_size = 0.0;
    out.nose_len = 0.0;
    out.nose_tip = 0.0;
    out.nose_wing = 0.0;
    out.nose_bridge = 0.0;
    out.nose_root = 0.0;
    out.nose_shift = 0.0;
    // Mouth liquify
    out.mouth_size = 0.0;
    out.mouth_width = 0.0;
    out.mouth_pos = 0.0;
    out.upper_lip = 0.0;
    out.lower_lip = 0.0;
    out.smile = 0.0;
    out.mouth_shift = 0.0;
    out.mouth_m = 0.0;
    out.mouth_tilt = 0.0;
    out.philtrum = 0.0;
    out.gum_reduce = 0.0;
    out.gum_reduce_left = 0.0;
    out.gum_reduce_right = 0.0;
    // Jaw / cheek / contour / 3D face liquify
    out.face_slim = 0.0;
    out.face_slim_left = 0.0;
    out.face_slim_right = 0.0;
    out.face_fluency = 0.0;
    out.face_small = 0.0;
    out.v_face = 0.0;
    out.chin_len = 0.0;
    out.chin_sharp = 0.0;
    out.quangu = 0.0;
    out.hegu = 0.0;
    out.face_width = 0.0;
    out.temple = 0.0;
    out.dianxiaba = 0.0;
    out.shouxiaba = 0.0;
    out.sym_liquify = 0.0;
    out.v_face_left = 0.0;
    out.v_face_right = 0.0;
    out.temple_left = 0.0;
    out.temple_right = 0.0;
    out.face_width_left = 0.0;
    out.face_width_right = 0.0;
    out.quangu_left = 0.0;
    out.quangu_right = 0.0;
    out.hegu_left = 0.0;
    out.hegu_right = 0.0;
    out.chin_sharp_left = 0.0;
    out.chin_sharp_right = 0.0;
    out.short_face = 0.0;
    out.chin_tuck = 0.0;
    out.mid_face = 0.0;
    out.lower_face = 0.0;
    out.forehead_width = 0.0;
    out.forehead_width_left = None;
    out.forehead_width_right = None;
    out.forehead_height = 0.0;
    out.forehead_height_left = None;
    out.forehead_height_right = None;
    out.face3d_pitch = 0.0;
    out.face3d_yaw = 0.0;
    out.face3d_roll = 0.0;
    out.smile_3d = 0.0;
    // Body liquify
    out.body_slim = 0.0;
    out.body_slim_inc = 0.0;
    out.body_height = 0.0;
    out.little_head = 0.0;
    out.neck_len = 0.0;
    out.slim_neck = 0.0;
    out.swan_neck = 0.0;
    out.right_shoulder = 0.0;
    out.slim_arm = 0.0;
    out.slim_waist = 0.0;
    out.hips = 0.0;
    out.thigh = 0.0;
    out.calf = 0.0;
    out.pregnant_protect = 0.0;
    out.body_bg_protect = 1.0;
    out.long_legs = 0.0;
    out.body_fluency = 0.0;
    out.chest_enlarge = 0.0;
    out.chest_lift = 0.0;
    out.shoulder_width = 0.0;
    out.waist_len = 0.0;
    out.upper_body_len = 0.0;
    out.long_legs_thigh = 0.0;
    out.long_legs_calf = 0.0;
    // Hair liquify
    out.hairline = 0.0;
    out.hair_crown = 0.0;
    out.hair_crown_top = 0.0;
    out.hair_volume = 0.0;
    out.hair_volume_left = 0.0;
    out.hair_volume_right = 0.0;
    out
}

pub(super) fn same_non_liquify_frame_transform(a: &AdjustParams, b: &AdjustParams) -> bool {
    a.active_face.to_bits() == b.active_face.to_bits()
        && crate::retouch::role_routing::role_policy_key(a)
            == crate::retouch::role_routing::role_policy_key(b)
        && a.crop == b.crop
        && a.rotate.to_bits() == b.rotate.to_bits()
        && a.zoom.to_bits() == b.zoom.to_bits()
        && a.pan_x.to_bits() == b.pan_x.to_bits()
        && a.pan_y.to_bits() == b.pan_y.to_bits()
        && a.distortion.to_bits() == b.distortion.to_bits()
        && a.chromatic_aberration.to_bits() == b.chromatic_aberration.to_bits()
        && a.keystone_v.to_bits() == b.keystone_v.to_bits()
        && a.keystone_h.to_bits() == b.keystone_h.to_bits()
        && a.lens_profile_mode.to_bits() == b.lens_profile_mode.to_bits()
        && a.lens_distortion_amount.to_bits() == b.lens_distortion_amount.to_bits()
        && a.lens_tca_amount.to_bits() == b.lens_tca_amount.to_bits()
        && a.lens_vignette_amount.to_bits() == b.lens_vignette_amount.to_bits()
        && a.lens_auto_crop.to_bits() == b.lens_auto_crop.to_bits()
        && a.ai_denoise_amount.to_bits() == b.ai_denoise_amount.to_bits()
        && a.profile_amount.to_bits() == b.profile_amount.to_bits()
}

pub(super) fn l1_cache_key(
    params: &AdjustParams,
    dcp_profile_path: Option<&Path>,
    lens_profile_override: Option<&str>,
) -> Result<String> {
    Ok(format!(
        "{:016x}",
        crate::structured_hash::structured_hash(&(
            l1_params(params),
            dcp_profile_path,
            lens_profile_override,
        ))?
    ))
}

pub(super) fn geometry_cache_key(
    params: &AdjustParams,
    revision: u64,
    dcp_profile_path: Option<&Path>,
    lens_profile_override: Option<&str>,
) -> Result<String> {
    Ok(format!(
        "{:016x}",
        crate::structured_hash::structured_hash(&(
            revision,
            l1_params(params),
            dcp_profile_path,
            lens_profile_override,
        ))?
    ))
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
