//! Analysis digest lookup and effect-pyramid publication.

use crate::*;

#[cfg(test)]
#[path = "effect_pyramid_tests.rs"]
mod tests;

impl Session {
    pub(crate) fn compute_analysis_component_digest_for(
        &self,
        analysis: &Arc<PhotoAnalysis>,
    ) -> [u8; 32] {
        self.cache_hub.analysis_component_digest_cached(analysis)
    }

    pub(crate) fn publish_effect_pyramid_async(
        &mut self,
        recipe: &Recipe,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) {
        if self.doc.has_unkeyed_auxiliary_state || self.tools.is_active() || self.doc.remove_ops_digest != [0; 32]
            || *self.doc.custom_masks_digest.lock().unwrap_or_else(|p| p.into_inner()) != [0; 32]
            || recipe.params.ai_denoise_amount > 0.0
        { return; }
        let Some(store) = self.cache_hub.store().cloned() else {
            return;
        };
        let Some(source_sha256) = self.doc.source_sha256 else {
            return;
        };
        let Ok(final_recipe_digest) = retouch::sync_prebake::SyncEpochGuard::recipe_digest(recipe)
        else {
            return;
        };
        let analysis_component_digest = self
            .doc
            .analysis
            .as_ref()
            .map(|a| self.compute_analysis_component_digest_for(a))
            .unwrap_or([0u8; 32]);
        let custom_mask_digest = *self
            .doc
            .custom_masks_digest
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let Ok(Some(render_dependency_digest)) = self.cache_hub.effect_render_dependency_digest(recipe, &self.config, false) else {
            return;
        };
        let id = retouch::effect_pyramid::EffectPyramidIdentity {
            source_sha256,
            final_recipe_digest,
            analysis_component_digest,
            custom_mask_digest,
            target_epoch: 1,
            render_dependency_digest,
        };
        let hex = id.digest_hex();
        if self.last_pyramid_digest.as_deref() == Some(hex.as_str()) {
            return;
        }
        self.last_pyramid_digest = Some(hex);
        let rgba_owned = rgba.to_vec();
        let _ = std::thread::Builder::new()
            .name("pm-effect-pyramid".into())
            .spawn(move || {
                let frame = pm_engine::Frame {
                    width,
                    height,
                    rgba: rgba_owned,
                    gpu_ms: 0.0,
                    mip: 0,
                };
                let _ = retouch::effect_pyramid::store_effect_pyramid(
                    &store,
                    &id,
                    &frame,
                    pm_cache::PinLevel::SoftProject,
                );
            });
    }
}
