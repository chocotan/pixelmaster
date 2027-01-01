//! Background cache preparation and target-photo prebaking.

use crate::*;

impl Session {
    pub fn background_cache_handle(&self) -> cache_hub::BackgroundCacheHandle {
        cache_hub::BackgroundCacheHandle {
            hub: Arc::clone(&self.cache_hub),
            config: self.config.clone(),
        }
    }

    pub fn warmup_foreground_counter(&self) -> Arc<std::sync::atomic::AtomicUsize> {
        Arc::clone(&self.warmup.foreground)
    }

    pub fn plan_sync_prebake(
        &self,
        recipe: &Recipe,
        has_custom_masks: bool,
        has_manual_tools: bool,
    ) -> retouch::sync_prebake::SyncExecutionPlan {
        retouch::sync_prebake::derive_sync_execution_plan(
            recipe,
            has_custom_masks || (recipe.color_match_uses_skin_masks() && self.config.has_base_analysis_models()),
            has_manual_tools,
            self.config.retouch_models_dir.as_deref(),
        )
    }

    /// Background SyncPrebake target worker using a dedicated headless render pass (`target_epoch`-guarded),
    /// persisting `requestCache`, `PMAIC11`, and `effect_pyramid` (`256/512/1024/2048px`).
    pub fn prebake_target_photo(
        &mut self,
        path: &Path,
        recipe: &Recipe,
        target_epoch: u64,
        custom_mask_digest: [u8; 32],
        has_auxiliary_state: bool,
    ) -> Result<bool> {
        let _ = self.open(path)?;
        self.doc.has_unkeyed_auxiliary_state = has_auxiliary_state;
        if custom_mask_digest != [0u8; 32] {
            *self
                .doc
                .custom_masks_digest
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = custom_mask_digest;
        }
        let plan = self.plan_sync_prebake(recipe, custom_mask_digest != [0u8; 32], false);
        if plan.needs_analysis {
            let _ = self.analyze_for_recipe(recipe, false)?;
        }
        let frame = self.render_preview_with_flags(
            recipe,
            PreviewOptions {
                max_width: 2048,
                max_height: 2048,
                neutral_compare: false,
            },
            false,
            true,
        )?;
        let Some(store) = self.cache_hub.store() else { return Ok(true); };
        if let Some(id) = self.rendered_effect_identity(recipe, target_epoch)? {
            let _ = retouch::effect_pyramid::store_effect_pyramid(
                store,
                &id,
                &pm_engine::Frame {
                    width: frame.width,
                    height: frame.height,
                    rgba: frame.rgba,
                    gpu_ms: frame.gpu_ms,
                    mip: 0,
                },
                pm_cache::PinLevel::SoftBatch,
            );
        }
        Ok(true)
    }
}
