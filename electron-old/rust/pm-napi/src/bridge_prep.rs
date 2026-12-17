//! N-API background preparation, sliding-window RAW predecode, `effect_pyramid` lookup,
//! and semantic `SyncPrebake` routing without contending on foreground render locks.

use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

#[napi(object)]
#[derive(Clone, Debug)]
pub struct SyncExecutionPlanDto {
    pub kind: String,
    pub needs_analysis: bool,
    pub active_stage_count: u32,
    pub has_shape_warp: bool,
    pub has_person_or_local_mask: bool,
    pub has_ai_denoise: bool,
    pub heavy_gpu_concurrency: u32,
}

#[napi(object)]
pub struct EffectPyramidPreviewDto {
    pub max_edge: u32,
    pub width: u32,
    pub height: u32,
    pub rgba: Buffer,
}

#[napi(object)]
#[derive(Clone, Debug)]
pub struct PrepStateDto {
    pub target_epoch: f64,
    pub state_json: String,
}

fn parse_digest32_hex(hex: Option<&str>) -> [u8; 32] {
    let mut out = [0u8; 32];
    let Some(s) = hex.filter(|v| v.len() == 64) else {
        return out;
    };
    for (slot, pair) in out.iter_mut().zip(s.as_bytes().chunks_exact(2)) {
        if let Some(b) = std::str::from_utf8(pair).ok().and_then(|s| u8::from_str_radix(s, 16).ok()) {
            *slot = b;
        } else {
            return [0u8; 32];
        }
    }
    out
}

#[napi]
impl PixelMasterBridge {
    /// Cached JPEG thumbnail read through `CachePartition::OriginalPyramidAndThumbs` (0 Session lock wait).
    #[napi]
    pub async fn read_thumbnail_cached(&self, path: String, max_edge: u32) -> Result<Buffer> {
        let handle = self.bg_cache.clone();
        let bytes = tokio::task::spawn_blocking(move || {
            handle.read_thumbnail_cached(Path::new(&path), max_edge.max(64))
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)?;
        Ok(Buffer::from(bytes))
    }

    /// Speculative ORT warmup triggered ONLY after `first_paint + idle` (`P0-1`).
    #[napi]
    pub fn prewarm_startup_models(&self) -> AsyncTask<SessionTask<bool>> {
        self.with_session(move |s| {
            s.prewarm_retouch_background();
            Ok(true)
        })
    }

    /// Start background `±15 / ±4` sliding-window LibRaw predecode + `original_pyramid`.
    #[napi]
    pub fn schedule_raw_window(&self, library_paths: Vec<String>, active_index: u32) -> Result<bool> {
        let flag = Arc::new(AtomicBool::new(false));
        {
            let mut prev = self
                .raw_window_cancel
                .lock()
                .map_err(|_| napi_err("raw window lock poisoned"))?;
            if let Some(old) = prev.replace(Arc::clone(&flag)) {
                old.store(true, Ordering::Release);
            }
        }
        let paths: Vec<PathBuf> = library_paths.into_iter().map(PathBuf::from).collect();
        self.bg_cache.schedule_raw_window(
            paths,
            active_index as usize,
            Arc::clone(&self.fg_counter),
            flag,
        );
        Ok(true)
    }

    #[napi]
    pub fn cancel_raw_window(&self) -> Result<bool> {
        let mut prev = self
            .raw_window_cancel
            .lock()
            .map_err(|_| napi_err("raw window lock poisoned"))?;
        if let Some(old) = prev.take() {
            old.store(true, Ordering::Release);
        }
        Ok(true)
    }

    /// Derive `SyncPrebake` mode directly from Rust `STAGE_SPECS` + `EXEC_ORDER` + `DomainMask`.
    #[napi]
    pub fn plan_sync_prebake(
        &self,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        dcp_profile_path: Option<String>,
        has_custom_masks: bool,
        has_manual_tools: bool,
    ) -> AsyncTask<SessionTask<SyncExecutionPlanDto>> {
        self.with_session(move |s| {
            let recipe = legacy_recipe(
                &params_json,
                curves_json.as_deref(),
                local_curves_json.as_deref(),
                dcp_profile_path.map(PathBuf::from),
            )?;
            let plan = s.plan_sync_prebake(&recipe, has_custom_masks, has_manual_tools);
            Ok(SyncExecutionPlanDto {
                kind: match plan.kind {
                    pm_sdk::SyncPlanKind::FastPaletteOnly => "fastPalette".into(),
                    pm_sdk::SyncPlanKind::FullPortraitRetouch => "fullPortrait".into(),
                },
                needs_analysis: plan.needs_analysis,
                active_stage_count: plan.active_stage_count as u32,
                has_shape_warp: plan.has_shape_warp,
                has_person_or_local_mask: plan.has_person_or_local_mask,
                has_ai_denoise: plan.has_ai_denoise,
                heavy_gpu_concurrency: plan.heavy_gpu_concurrency as u32,
            })
        })
    }

    /// Instant display-only `effect_pyramid` lookup (`256/512/1024/2048px`) without Session lock.
    #[napi]
    pub async fn load_effect_pyramid_preview(
        &self,
        photo_path: String,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        dcp_profile_path: Option<String>,
        custom_mask_digest_hex: Option<String>,
        target_epoch: u32,
        max_edge: u32,
        has_auxiliary_state: Option<bool>,
    ) -> Result<Option<EffectPyramidPreviewDto>> {
        let handle = self.bg_cache.clone();
        let has_auxiliary_state = has_auxiliary_state.unwrap_or(false)
            || custom_mask_digest_hex.as_ref().is_some_and(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()));
        let digest = parse_digest32_hex(custom_mask_digest_hex.as_deref());
        tokio::task::spawn_blocking(move || -> anyhow::Result<Option<EffectPyramidPreviewDto>> {
            let recipe = legacy_recipe(
                &params_json,
                curves_json.as_deref(),
                local_curves_json.as_deref(),
                dcp_profile_path.map(PathBuf::from),
            )?;
            Ok(handle
                .load_effect_pyramid_preview(
                    Path::new(&photo_path),
                    &recipe,
                    digest,
                    u64::from(target_epoch),
                    max_edge,
                    has_auxiliary_state,
                )?
                .map(|lvl| EffectPyramidPreviewDto {
                    max_edge: lvl.max_edge,
                    width: lvl.width,
                    height: lvl.height,
                    rgba: Buffer::from(lvl.rgba8),
                }))
        })
        .await
        .map_err(napi_err)?
        .map_err(dto::sdk_err)
    }

    /// Prepare one photo for `"准备整个项目"` (RAW fixed decode + thumb + optional analysis) off Session lock.
    #[napi]
    pub async fn prepare_single_photo(
        &self,
        photo_path: String,
        include_analysis: bool,
        project_epoch: f64,
        target_epoch: f64,
    ) -> Result<bool> {
        let handle = self.bg_cache.clone();
        tokio::task::spawn_blocking(move || {
            handle.prepare_single_photo(
                Path::new(&photo_path),
                include_analysis,
                project_epoch as i64,
                target_epoch as i64,
            )?;
            Ok::<_, anyhow::Error>(true)
        })
        .await
        .map_err(napi_err)?
        .map_err(dto::sdk_err)
    }

    #[napi]
    pub async fn load_project_prep_state(
        &self,
        project_epoch: f64,
        photo_path: String,
    ) -> Result<Option<PrepStateDto>> {
        let handle = self.bg_cache.clone();
        tokio::task::spawn_blocking(move || {
            Ok::<_, anyhow::Error>(
                handle
                    .load_project_prep_state(project_epoch as i64, Path::new(&photo_path))
                    .map(|(target_epoch, state_json)| PrepStateDto {
                        target_epoch: target_epoch as f64,
                        state_json,
                    }),
            )
        })
        .await
        .map_err(napi_err)?
        .map_err(dto::sdk_err)
    }

    /// Execute background `SyncPrebake` target baking on a worker Session (`requestCache` + `effect_pyramid`).
    #[napi]
    pub fn prebake_target_photo(
        &self,
        photo_path: String,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        dcp_profile_path: Option<String>,
        custom_mask_digest_hex: Option<String>,
        target_epoch: u32,
        has_auxiliary_state: Option<bool>,
    ) -> AsyncTask<SessionTask<bool>> {
        let has_auxiliary_state = has_auxiliary_state.unwrap_or(false)
            || custom_mask_digest_hex.as_ref().is_some_and(|s| s.len() != 64 || !s.bytes().all(|b| b.is_ascii_hexdigit()));
        let digest = parse_digest32_hex(custom_mask_digest_hex.as_deref());
        self.with_session(move |s| {
            let recipe = legacy_recipe(
                &params_json,
                curves_json.as_deref(),
                local_curves_json.as_deref(),
                dcp_profile_path.map(PathBuf::from),
            )?;
            s.prebake_target_photo(Path::new(&photo_path), &recipe, u64::from(target_epoch), digest, has_auxiliary_state)
        })
    }

    #[napi]
    pub async fn gpu_budget_snapshot_json(&self) -> Result<String> {
        let handle = self.bg_cache.clone();
        tokio::task::spawn_blocking(move || {
            let snap = handle.gpu_budget_snapshot();
            let obj = serde_json::json!({
                "tierName": snap.tier_name,
                "conservativeMode": snap.conservative_mode,
                "wgpuWorkingSetBytes": snap.wgpu_working_set_bytes,
                "wgpuIdlePoolBytes": snap.wgpu_idle_pool_bytes,
                "ortSessionBytes": snap.ort_session_bytes,
                "activeWorkspaceBytes": snap.active_workspace_bytes,
                "cudaContextBytes": snap.cuda_context_bytes,
                "pipelineBuildBytes": snap.pipeline_build_bytes,
                "totalLedgerBytes": snap.total_ledger_bytes(),
                "reservedSessions": snap.reserved_sessions,
                "globalSessionCap": snap.global_session_cap,
                "appCapBytes": snap.app_cap_bytes,
                "physicalFreeBytes": snap.physical_free_bytes,
                "ledgerPeakBytes": snap.ledger_peak_bytes,
                "physicalUsedPeakBytes": snap.physical_used_peak_bytes,
                "pressureActive": snap.pressure_active,
                "speculativePaused": snap.speculative_paused,
                "pressureTrimRequested": snap.pressure_active || snap.speculative_paused,
            });
            Ok::<_, anyhow::Error>(serde_json::to_string(&obj)?)
        })
        .await
        .map_err(napi_err)?
        .map_err(dto::sdk_err)
    }

    /// Trim idle pooled AI sessions and wgpu textures/staging cleanly (`IdleTrimmed` state).
    #[napi]
    pub fn trim_idle_resources(&self, aggressive: Option<bool>) -> AsyncTask<SessionTask<bool>> {
        let agg = aggressive.unwrap_or(true);
        self.with_session(move |s| s.trim_idle_resources(agg))
    }
}
