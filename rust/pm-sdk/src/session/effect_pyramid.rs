//! Effect-pyramid publication from the rendered document.

use crate::*;
use retouch::effect_pyramid::{store_effect_pyramid, EffectPyramidIdentity, EFFECT_PYRAMID_EDGES};

#[cfg(test)]
#[path = "effect_pyramid_tests.rs"]
mod tests;

impl Session {
    pub(super) fn rendered_effect_identity(
        &self,
        recipe: &Recipe,
        target_epoch: u64,
    ) -> Result<Option<EffectPyramidIdentity>> {
        let Some(source_sha256) = self.doc.source_sha256 else { return Ok(None); };
        let custom_mask_digest = *self.doc.custom_masks_digest.lock().unwrap_or_else(|p| p.into_inner());
        let has_auxiliary_state = self.doc.has_unkeyed_auxiliary_state || self.doc.hair.enabled()
            || self.doc.gingiva.uses_external_inputs(&recipe.params)
            || self.tools.is_active() || self.doc.remove_ops_digest != [0; 32];
        let identity = EffectPyramidIdentity::resolve(
            &self.cache_hub, &self.config, recipe, target_epoch, custom_mask_digest, has_auxiliary_state,
            || {
                let analysis = self.doc.analysis.as_ref()
                    .map(|a| self.cache_hub.analysis_component_digest_cached(a));
                Ok((source_sha256, analysis))
            },
        )?;
        // Never publish the previous frame under a newly replaced LUT.
        if identity.is_some() && !self.sync.active_luts.matches(recipe) {
            return Ok(None);
        }
        Ok(identity)
    }

    pub(super) fn publish_effect_pyramid_async(
        &mut self,
        recipe: &Recipe,
        target_epoch: u64,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) {
        let Some(store) = self.cache_hub.store().cloned() else { return; };
        let Some(edge) = EFFECT_PYRAMID_EDGES.into_iter().rfind(|&e| e <= width.max(height)) else {
            return;
        };
        let Ok(Some(id)) = self.rendered_effect_identity(recipe, target_epoch) else { return; };
        if width == 0 || height == 0 || rgba.len() != width as usize * height as usize * 4 {
            return;
        }
        let hex = id.digest_hex();
        if self.last_pyramid_digest.as_ref().is_some_and(|(key, max_edge)| *key == hex && *max_edge >= edge) {
            return;
        }
        let rgba_owned = rgba.to_vec();
        let worker = std::thread::Builder::new()
            .name("pm-effect-pyramid".into())
            .spawn(move || {
                let frame = pm_engine::Frame {
                    width,
                    height,
                    rgba: rgba_owned,
                    gpu_ms: 0.0,
                    mip: 0,
                };
                let _ = store_effect_pyramid(&store, &id, &frame, pm_cache::PinLevel::SoftProject);
            });
        if worker.is_ok() {
            self.last_pyramid_digest = Some((hex, edge));
        }
    }
}
