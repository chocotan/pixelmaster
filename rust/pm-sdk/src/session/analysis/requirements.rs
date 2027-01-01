//! Recipe dependency policy shared by first edits, display, caching and export.
//! Keep optional shader fallbacks separate from effects requiring an actual mask.
use super::BodyShapingDemand;
use crate::{masks, overlays, pipeline, retouch, AdjustParams, Recipe, Session};
use anyhow::Result;
use std::sync::atomic::Ordering;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PortraitInput {
    None,
    WhenAvailable,
    Required,
}

impl PortraitInput {
    fn from_params(p: &AdjustParams, eyelight: bool) -> Self {
        if eyelight
            || masks::skin_texture::requested(p)
            || (p.eye_bright > 0.
                && (p.eye_bright_white > 0.
                    || p.eye_bright_pupil > 0.
                    || p.eye_bright_highlight > 0.))
        {
            Self::Required
        } else if uses_portrait_sidecars(p) {
            Self::WhenAvailable
        } else {
            Self::None
        }
    }
}

// Only primary controls and active pairs consume sidecars. Signed controls can
// use either direction, while a passive child value cannot enable its master.
fn uses_portrait_sidecars(p: &AdjustParams) -> bool {
    pipeline::geometry_sidecar_required(p)
        || p.stereo_degrees() != [0.; 2]
        || (p.skin_tone_preset != 0.0 && p.skin_tone_preset_amount != 0.0)
        || (p.teeth_white > 0.0 && (p.teeth_desaturation > 0.0 || p.teeth_brightness > 0.0))
        || [
            p.skin_smooth,
            p.blemish,
            p.dark_circle,
            p.deoil,
            p.face_skin_uniform,
            p.body_skin_uniform,
            p.face_hl_smooth,
            p.retouch_body_hlsmooth,
            p.face_moisturize,
            p.body_moisturize,
            p.skin_whiten,
            p.skin_ruddy,
            p.skin_temperature,
            p.skin_tint,
            p.face_bright,
            p.skin_translucency,
            p.eye_bright,
            p.eye_red,
            p.silkworm,
            p.stereo_highlight,
            p.stereo_shadow,
            p.brow_enhance,
            p.eye_makeup_enhance,
            p.eye_makeup_sat,
            p.eye_makeup_luma,
            p.eye_makeup_stereo,
            p.lip_enhance,
            p.lip_sat,
            p.lip_luma,
            p.lip_stereo,
        ]
        .iter()
        .any(|&v| v != 0.0)
}

/// Inputs to native (non-endpoint) passes. Model-backed stages account for
/// their own availability through the retouch registry.
pub(crate) struct RecipeAnalysis {
    portrait: PortraitInput,
    pub overlays: bool,
    pub local_masks: bool,
    scene: bool,
    color_match: bool,
}

impl RecipeAnalysis {
    pub(crate) fn inspect(recipe: &Recipe) -> Self {
        Self::with_eyelight(
            recipe,
            recipe
                .params
                .eyelight_params()
                .is_ok_and(|eye| eye.active()),
        )
    }

    fn with_eyelight(recipe: &Recipe, eyelight: bool) -> Self {
        let p = &recipe.params;
        Self {
            portrait: PortraitInput::from_params(p, eyelight),
            overlays: !recipe.makeup_face_overrides.is_empty() || overlays::has_active_overlays(p),
            local_masks: p
                .uses_ai_local_adjustments(&recipe.local_curves, &recipe.local_pro_grading),
            scene: p.is_relight_active() || p.portrait_blur > 0.1,
            color_match: recipe.color_match_uses_skin_masks(),
        }
    }

    #[cfg(feature = "wgpu-backend")]
    pub(in crate::session) fn portrait_target(&self) -> bool {
        self.portrait != PortraitInput::None
    }

    pub(crate) fn portrait_or_scene(&self) -> bool {
        self.portrait != PortraitInput::None || self.overlays || self.scene
    }

    fn semantic_masks(&self, session: &Session) -> bool {
        self.local_masks
            || session
                .doc
                .custom_masks_need_analysis
                .load(Ordering::Acquire)
    }

    fn uses_analysis(&self, session: &Session) -> bool {
        self.portrait_or_scene() || self.semantic_masks(session) || self.color_match
    }

    fn required(&self, session: &Session) -> bool {
        let installed = session.doc.analysis.is_some();
        self.portrait == PortraitInput::Required
            || ((installed || session.config.models_dir.is_some())
                && (self.portrait_or_scene() || self.semantic_masks(session)))
            // Standalone color match can protect skin analytically when the
            // installation lacks a usable set of base analysis models.
            || (self.color_match && (installed || session.config.has_base_analysis_models()))
    }
}

pub(in crate::session) struct RenderAnalysisDemand {
    pub features: bool,
    pub body: BodyShapingDemand,
}

impl Session {
    pub(in crate::session) fn render_analysis_demand(
        &self,
        recipe: &Recipe,
        neutral: bool,
    ) -> Result<Option<RenderAnalysisDemand>> {
        if neutral {
            return Ok(None);
        }
        let p = &recipe.params;
        let eyelight = p.eyelight_params()?.active();
        let features =
            retouch::features_enabled_with_dir(p, self.config.retouch_models_dir.as_deref());
        if !features && !RecipeAnalysis::with_eyelight(recipe, eyelight).required(self) {
            return Ok(None);
        }
        Ok(Some(RenderAnalysisDemand {
            features,
            body: BodyShapingDemand::from_params(p),
        }))
    }

    pub(in crate::session) fn recipe_uses_analysis(&self, recipe: &Recipe) -> bool {
        RecipeAnalysis::inspect(recipe).uses_analysis(self)
    }

    pub(crate) fn export_uses_analysis(&self, recipe: &Recipe) -> bool {
        self.doc.export_generation.is_some()
            || self.recipe_uses_analysis(recipe)
            || retouch::enabled_with_dir(&recipe.params, self.config.retouch_models_dir.as_deref())
    }

    /// The display thread may consume an installed version, never start a
    /// model job or draw a first frame with a different analysis scope.
    #[cfg(feature = "wgpu-backend")]
    pub(in crate::session) fn display_analysis_ready(
        &self,
        inputs: &RecipeAnalysis,
        p: &AdjustParams,
        retouch: bool,
    ) -> bool {
        if self.sync.analysis_rollback.is_some() {
            // The worker must restore the accepted banks before direct display.
            return false;
        }
        let needs_input = retouch
            || inputs.portrait_target()
            || ((self.config.models_dir.is_some() || self.doc.analysis.is_some())
                && inputs.uses_analysis(self));
        !needs_input || self.analysis_satisfies(BodyShapingDemand::from_params(p).required_scope())
    }
}
