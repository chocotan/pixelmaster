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
            has_custom_masks,
            has_manual_tools,
            self.config.retouch_models_dir.as_deref(),
        )
    }

    pub fn read_thumbnail_cached(&self, path: &Path, max_edge: u32) -> Result<Vec<u8>> {
        self.background_cache_handle()
            .read_thumbnail_cached(path, max_edge)
    }

    pub fn load_effect_pyramid_preview(
        &self,
        path: &Path,
        recipe: &Recipe,
        custom_mask_digest: [u8; 32],
        target_epoch: u64,
        requested_edge: u32,
        has_auxiliary_state: bool,
    ) -> Result<Option<retouch::effect_pyramid::CachedEffectLevel>> {
        self.background_cache_handle().load_effect_pyramid_preview(
            path,
            recipe,
            custom_mask_digest,
            target_epoch,
            requested_edge,
            has_auxiliary_state,
        )
    }

    pub fn predecode_raw_window(
        &self,
        library_paths: &[PathBuf],
        active_index: usize,
        cancel_flag: Option<Arc<std::sync::atomic::AtomicBool>>,
    ) {
        self.background_cache_handle().schedule_raw_window(
            library_paths.to_vec(),
            active_index,
            Arc::clone(&self.warmup.foreground),
            cancel_flag.unwrap_or_else(|| Arc::new(std::sync::atomic::AtomicBool::new(false))),
        );
    }

    pub fn prepare_single_photo_background(
        &self,
        path: &Path,
        include_analysis: bool,
        project_epoch: i64,
        target_epoch: i64,
    ) -> Result<()> {
        self.background_cache_handle().prepare_single_photo(
            path,
            include_analysis,
            project_epoch,
            target_epoch,
        )
    }

    pub fn load_project_prep_state(
        &self,
        project_epoch: i64,
        path: &Path,
    ) -> Option<(i64, String)> {
        self.background_cache_handle()
            .load_project_prep_state(project_epoch, path)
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
        if plan.needs_analysis && self.doc.analysis.is_none() {
            let _ = self.analyze(false)?;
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
        if !has_auxiliary_state && custom_mask_digest == [0; 32] && recipe.params.ai_denoise_amount <= 0.0 {
        if let (Some(store), Some(source_sha256)) = (self.cache_hub.store(), self.doc.source_sha256)
        {
            let Some(render_dependency_digest) = self.cache_hub.effect_render_dependency_digest(recipe, &self.config, false)? else { return Ok(true); };
            let final_recipe_digest = retouch::sync_prebake::SyncEpochGuard::recipe_digest(recipe)?;
            let analysis_component_digest = self
                .doc
                .analysis
                .as_ref()
                .map(|a| self.compute_analysis_component_digest_for(a))
                .unwrap_or([0u8; 32]);
            let cm = *self
                .doc
                .custom_masks_digest
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let id = retouch::effect_pyramid::EffectPyramidIdentity {
                source_sha256,
                final_recipe_digest,
                analysis_component_digest,
                custom_mask_digest: cm,
                target_epoch,
                render_dependency_digest,
            };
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
        }
        Ok(true)
    }
}
