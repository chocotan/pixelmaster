//! Scene and pet class selection from the current photo's segmentation.
use super::{f32_to_u8_alpha, summarize_alpha, LocalAiMaskResult, RasterMaskOrigin};
use crate::Session;
use anyhow::{ensure, Result};
use image::RgbImage;
use pm_ai::{
    matting_refine::{refine_mask_auto_with_config, MattingRefineConfig},
    scene_seg::{
        SceneClass, SceneSegOutput, DEFAULT_GUIDED_EPS as SCENE_GUIDED_EPS,
        DEFAULT_GUIDED_RADIUS as SCENE_GUIDED_RADIUS,
    },
};
use std::path::Path;

impl Session {
    fn ensure_local_scene_seg(&mut self, guide: &RgbImage) -> Result<SceneSegOutput> {
        {
            let guard = self
                .doc
                .local_ai
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if let Some(out) = &guard.scene_seg_out {
                return Ok(out.clone());
            }
        }
        self.configure_ai_runtime()?;
        let models_dir = self.config.models()?.to_path_buf();
        let result = self.tools.local_ai_models.scene_seg(&models_dir)?.segment(guide);
        self.tools.local_ai_models.scene_seg = None;
        let out = result?;
        let mut guard = self
            .doc
            .local_ai
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        guard.scene_seg_out = Some(out.clone());
        Ok(out)
    }

    /// Detect which of the 12 scene & pet classes are present in the currently loaded photo
    /// (`min_coverage`, e.g. `0.015` = 1.5% of image area), sorted descending by coverage.
    pub fn detect_scene_pet_classes(&mut self, min_coverage: f32) -> Result<Vec<(SceneClass, f32)>> {
        let _lease = self.cancel.enter(None)?;
        let guide = self.ensure_local_guide_rgb()?;
        let out = self.ensure_local_scene_seg(&guide)?;
        Ok(out.detected_classes(min_coverage))
    }

    /// Compute a Guided-Filter refined local raster mask for one or more 12-class Scene/Pet
    /// targets (e.g. `&[SceneClass::Vegetation]`, `&[SceneClass::Architecture]`, `&[SceneClass::Cat, SceneClass::Dog]`).
    pub fn compute_scene_pet_mask(&mut self, classes: &[SceneClass]) -> Result<LocalAiMaskResult> {
        let _lease = self.cancel.enter(None)?;
        ensure!(
            !classes.is_empty(),
            "compute_scene_pet_mask requires at least one SceneClass"
        );
        let guide = self.ensure_local_guide_rgb()?;
        let (gw, gh) = guide.dimensions();
        let out = self.ensure_local_scene_seg(&guide)?;
        let is_pet_only = !classes.is_empty()
            && classes
                .iter()
                .all(|c| matches!(c, SceneClass::Cat | SceneClass::Dog));
        let alpha = if is_pet_only {
            let coarse = out.project_classes_f32(classes, gw, gh);
            let cfg = MattingRefineConfig {
                fallback_radius: SCENE_GUIDED_RADIUS,
                fallback_eps: SCENE_GUIDED_EPS,
                ..MattingRefineConfig::default()
            };
            let refiner = self
                .config
                .models()
                .ok()
                .map(Path::to_path_buf)
                .and_then(|dir| self.tools.local_ai_models.matting_refine(&dir));
            let (refined, _stats) = refine_mask_auto_with_config(refiner, &guide, &coarse, &cfg);
            f32_to_u8_alpha(&refined)
        } else {
            out.classes_mask_refined(&guide, classes, SCENE_GUIDED_RADIUS, SCENE_GUIDED_EPS)
                .into_raw()
        };
        let (coverage, bbox_norm) = summarize_alpha(gw, gh, &alpha);
        let origin = if classes == [SceneClass::Sky] {
            RasterMaskOrigin::Sky
        } else {
            let bits = classes
                .iter()
                .fold(0u16, |acc, c| acc | (1u16 << (c.as_usize() as u32)));
            RasterMaskOrigin::SceneClasses(bits)
        };
        let plane_id = self.register_custom_raster_mask(gw, gh, alpha.clone(), Some(origin))?;
        Ok(LocalAiMaskResult {
            plane_id,
            origin,
            width: gw,
            height: gh,
            alpha,
            coverage,
            bbox_norm,
            used_person_semantics: false,
            used_depth_sam2: false,
        })
    }
}
