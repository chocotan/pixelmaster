//! Background photo preparation, manifest verification and read-only preview restoration.
use super::file_identity::{strong_stamp, StrongStamp};
use super::{compute_analysis_component_digest, has_usable_masks, BackgroundCacheHandle, SessionCacheHub};
use anyhow::{Context, Result};
use pm_cache::{stat_file, CachePartition, CacheStore};
use pm_engine::raw_decode_cache::DecodePriority;
use std::path::{Path, PathBuf};
use std::sync::Arc;

impl SessionCacheHub {
    // Repair can replace the bytes under the same logical analysis key.
    fn stored_analysis_digest(&self, key: &pm_ai::analysis_cache::AnalysisCacheKey) -> Option<[u8; 32]> {
        let store = self.store()?;
        let blob_key = pm_ai::analysis_cache::store_blob_key(key);
        let path = store.root().join(CacheStore::rel_path_for(CachePartition::BaseCache, &blob_key));
        let stamp = stat_file(&path).ok()?;
        if let Some((saved, digest)) = self.analysis_component_digests.lock()
            .unwrap_or_else(|p| p.into_inner()).get(&blob_key)
        {
            if cfg!(unix) && saved == &stamp { return Some(*digest); }
        }
        let analysis = pm_ai::analysis_cache::read_from_store(store, key)?;
        if (key.scope() == pm_ai::analyzer::AnalysisScope::Base && !has_usable_masks(&analysis))
            || stat_file(&path).ok()? != stamp
        {
            return None;
        }
        let digest = compute_analysis_component_digest(&analysis);
        let mut guard = self.analysis_component_digests.lock().unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 1024 {
            guard.clear();
        }
        guard.insert(blob_key, (stamp, digest));
        Some(digest)
    }

    pub fn load_prep_state(&self, project_epoch: i64, photo_id: &str) -> Option<(i64, String)> {
        self.store
            .as_ref()
            .and_then(|s| s.load_prep_manifest(project_epoch, photo_id).ok().flatten())
    }
}

impl BackgroundCacheHandle {
    /// Model identity uses zero-I/O `FileStamp` metadata instead of whole-file SHA-256 hashing,
    /// so no background weight-hashing preflight thread is needed.
    #[cfg(unix)]
    pub fn prewarm_base_weights(&self, _cancel: &crate::CancellationToken) {}

    /// Warm the same thumbnail and Base analysis used by desktop editing. A cache hit
    /// must match the current source and model digests, not just a project progress row.
    pub fn prepare_local_photo(&self, path: &Path, edge: u32, cancel: &crate::CancellationToken) -> Result<bool> {
        let stamp = cancel.capture();
        let _lease = cancel.enter(Some(stamp.clone()))?;
        self.hub.store().context("项目缓存目录不可用")?;
        crate::runtime::analysis_models::retire_idle_analysis_models(&self.hub.gpu_coordinator());
        let catalog = crate::ModelCatalogSnapshot::capture()?;
        let source_stat = stat_file(path)?;
        let entry = self.hub.decode_source(path, DecodePriority::WindowNeighbor)?;
        cancel.check_stamp(&stamp)?;
        let sha = entry.source_sha256;
        let thumbnail = self.hub.thumbnail_for_source(path, Some(sha), edge, || {
            cancel.check_stamp(&stamp).is_err()
        });
        cancel.check_stamp(&stamp)?;
        anyhow::ensure!(thumbnail?.1, "缩略图缓存写入失败");
        anyhow::ensure!(stat_file(path)? == source_stat, "准备期间原片已变化，请重试");
        let job = crate::PreparedAnalysisJob::background(
            self, path, &entry, cancel, stamp.clone(), catalog, pm_ai::analyzer::AnalysisScope::Base,
        )?;
        let outcome = crate::Session::run_prepared_analysis(job)?;
        cancel.check_stamp(&stamp)?;
        outcome.persist_required()?;
        cancel.check_stamp(&stamp)?;
        self.prepared_raw_stamp(path, sha, &|| cancel.check_stamp(&stamp))?;
        cancel.check_stamp(&stamp)?;
        anyhow::ensure!(stat_file(path)? == source_stat, "准备期间原片已变化，请重试");
        Ok(outcome.from_cache)
    }

    /// Lightweight read-only lookup of a cached `Full` or `Base` `PhotoAnalysis` from the
    /// persistent store without decoding the image or opening a GPU `Session`.
    pub fn cached_analysis_for_path(&self, path: &Path) -> Option<crate::PhotoAnalysisHandle> {
        use pm_ai::analyzer::AnalysisScope::{Base, Full};
        let store = self.hub.store()?;
        let sha = self.hub.source_sha256(path).ok()?;
        let active = store.analysis_revision(&sha, false).ok()?.0;
        for scope in [Full, Base] {
            if let Some(key) = self.verified_analysis_key(path, sha, scope, active) {
                if let Some(analysis) = pm_ai::analysis_cache::read_from_store(store, &key) {
                    return Some(Arc::new(analysis));
                }
            }
        }
        None
    }

    pub fn load_effect_pyramid_preview(
        &self,
        path: &Path,
        recipe: &crate::Recipe,
        custom_mask_digest: [u8; 32],
        target_epoch: u64,
        requested_edge: u32,
        has_auxiliary_state: bool,
    ) -> Result<Option<crate::retouch::effect_pyramid::CachedEffectLevel>> {
        use crate::retouch::effect_pyramid::{load_best_effect_pyramid_level, EffectPyramidIdentity};
        use pm_ai::analyzer::AnalysisScope::{Base, Full};

        crate::retouch::validate_feature_geometry(&recipe.params)?;
        let Some(store) = self.hub.store() else { return Ok(None); };
        let body_active = crate::masks::liquify_params_from_adjust(&recipe.params).body_active();
        // A Full analysis may exist without a corresponding settled effect level.
        let candidates: &[_] = if self.config.models_dir.is_none() {
            &[None]
        } else if body_active {
            &[Some(Full)]
        } else {
            &[Some(Full), Some(Base), None]
        };
        for &scope in candidates {
            let mut binding = None;
            let source = || {
                let sha = self.hub.source_sha256(path)?;
                let digest = if let Some(scope) = scope {
                    let active = store.analysis_revision(&sha, false)?.0;
                    self.verified_analysis_key(path, sha, scope, active).and_then(|key| {
                        let digest = self.hub.stored_analysis_digest(&key)?;
                        binding = Some((active, scope, key));
                        Some(digest)
                    })
                } else { None };
                Ok((sha, digest))
            };
            let Some(id) = EffectPyramidIdentity::resolve(
                &self.hub, &self.config, recipe, target_epoch, custom_mask_digest, has_auxiliary_state, source,
            )? else { continue; };
            if scope.is_some() && binding.is_none() { continue; }
            let Some(level) = load_best_effect_pyramid_level(store, &id, requested_edge)? else { continue; };
            // An active table can be replaced during the disk read. Do not
            // charge ordinary previews for a second dependency lookup.
            if (pm_engine::cube_lut::active_global_lut_id(&recipe.params).is_some()
                || recipe.local_pro_grading.values().any(|entry| entry.has_lut()))
                && self.hub.effect_render_dependency_digest(recipe, &self.config, false)?
                    != Some(id.render_dependency_digest)
            {
                return Ok(None);
            }
            if let Some((active, scope, key)) = binding {
                if self.verified_analysis_key(path, id.source_sha256, scope, active).as_ref() != Some(&key)
                    || self.hub.stored_analysis_digest(&key) != Some(id.analysis_component_digest)
                    || store.analysis_revision(&id.source_sha256, false)?.0 != active
                {
                    return Ok(None);
                }
            }
            return Ok((self.hub.source_sha256(path)? == id.source_sha256).then_some(level));
        }
        Ok(None)
    }

    pub fn schedule_raw_window(
        &self,
        library_paths: Vec<PathBuf>,
        active_index: usize,
        foreground: Arc<std::sync::atomic::AtomicUsize>,
        cancel_flag: Arc<std::sync::atomic::AtomicBool>,
    ) {
        let Some(raw_coord) = self.hub.raw_coordinator().cloned() else {
            return;
        };
        let window = pm_engine::raw_decode_cache::RawDecodeCoordinator::compute_sliding_window(
            active_index,
            &library_paths,
        );
        use std::sync::atomic::Ordering;
        if window.is_empty() || cancel_flag.load(Ordering::Acquire) {
            return;
        }
        let hub = Arc::clone(&self.hub);
        let _ = std::thread::Builder::new()
            .name("pm-bg-raw-window".into())
            .spawn(move || {
                let stop = || cancel_flag.load(Ordering::Acquire) || foreground.load(Ordering::Acquire) > 0;
                for (index, (prio, path)) in window.into_iter().enumerate() {
                    while foreground.load(Ordering::Acquire) > 0 {
                        if cancel_flag.load(Ordering::Acquire) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                    if cancel_flag.load(Ordering::Acquire) {
                        return;
                    }
                    // Retain the closest neighbor in the same bounded LRU used by foreground opens.
                    let sha = if index == 0 && prio == DecodePriority::NearestNeighbor {
                        let Ok(canonical) = path.canonicalize() else { continue };
                        let Ok(stamp) = crate::source_stamp(&canonical) else { continue };
                        let Ok((entry, _)) = raw_coord.load_or_decode_default(&canonical, prio, true) else { continue };
                        if cancel_flag.load(Ordering::Acquire) { return; }
                        let version = crate::session_state::SourceVersion { stamp, sha256: entry.source_sha256 };
                        hub.decoded_cache.lock().unwrap_or_else(|e| e.into_inner()).insert(
                            canonical, version, Arc::clone(&entry.image), entry.raw_meta.clone(),
                        );
                        entry.source_sha256
                    } else {
                        let Ok(Some(sha)) = raw_coord.prefetch_raw(&path, prio, stop) else { continue };
                        sha
                    };
                    let _ = hub.thumbnail_for_source(&path, Some(sha), 256, stop);
                }
            });
    }

    // Aliases share analysis bytes, not the project's path and target epoch.
    fn prep_photo_id(path: &Path, source: &[u8; 32]) -> String {
        let key = crate::execution::ArtifactKey::new(
            "project/prep-photo", 1,
            &[path.as_os_str().as_encoded_bytes(), source, pm_engine::decode::SOURCE_DECODER_REVISION.as_bytes()],
        );
        pm_ai::portrait_trace::hex(key.0)
    }

    fn prepared_raw_stamp(&self, path: &Path, source: [u8; 32], check: &dyn Fn() -> Result<()>) -> Result<Option<StrongStamp>> {
        if pm_engine::decode::source_decoder_route(path) != "libraw" {
            return Ok(None);
        }
        self.hub.raw_coordinator().context("RAW 缓存目录不可用")?
            .verify_prepared_raw(source, check)
            .map(|stamp| Some(strong_stamp(stamp)))
            .context("RAW 缓存未完整写入，请检查磁盘空间和缓存目录后重试")
    }

    pub fn prepare_single_photo(
        &self,
        path: &Path,
        include_analysis: bool,
        project_epoch: i64,
        target_epoch: i64,
    ) -> Result<()> {
        let catalog = (include_analysis && self.config.models_dir.is_some()).then(|| {
            crate::runtime::analysis_models::retire_idle_analysis_models(&self.hub.gpu_coordinator());
            crate::ModelCatalogSnapshot::capture()
        }).transpose()?;
        let source_stat = stat_file(path)?;
        let entry = self.hub.decode_source(path, DecodePriority::WindowNeighbor)?;
        let source_sha = entry.source_sha256;
        let (_, thumb_ready) = self.hub.thumbnail_for_source(path, Some(source_sha), 256, || false)?;
        anyhow::ensure!(thumb_ready, "缩略图缓存写入失败");
        if let Some(catalog) = &catalog {
            use pm_ai::portrait_trace as trace;
            let _trace = trace::enter(trace::start(Some(source_sha)));
            trace::event("background_prepare", || serde_json::json!({"project_epoch":project_epoch, "target_epoch":target_epoch}));
            self.hub.store().context("项目缓存目录不可用")?;
            let cancel = crate::CancellationToken::default();
            let job = crate::PreparedAnalysisJob::background(
                self, path, &entry, &cancel, cancel.capture(), catalog.clone(), pm_ai::analyzer::AnalysisScope::Full,
            )?;
            crate::Session::run_prepared_analysis(job)?.persist_required()?;
        }
        anyhow::ensure!(stat_file(path)? == source_stat, "准备期间原片已变化，请重试");
        let raw_stamp = self.prepared_raw_stamp(path, source_sha, &|| Ok(()))?;
        anyhow::ensure!(stat_file(path)? == source_stat, "准备期间原片已变化，请重试");
        let state_json = serde_json::json!({
            "rawReady": true,
            "rawStamp": raw_stamp,
            "thumbReady": thumb_ready,
            "analysisReady": catalog.is_some(),
            "path": path.display().to_string(),
        })
        .to_string();
        if let Some(store) = self.hub.store() {
            store.upsert_prep_manifest(project_epoch, &Self::prep_photo_id(path, &source_sha), target_epoch, &state_json)?;
        }
        Ok(())
    }

    pub fn load_project_prep_state(&self, project_epoch: i64, path: &Path) -> Option<(i64, String)> {
        let source_sha = self.hub.source_sha256(path).ok()?;
        let (epoch, json) = self.hub.load_prep_state(project_epoch, &Self::prep_photo_id(path, &source_sha))?;
        let state: serde_json::Value = serde_json::from_str(&json).ok()?;
        if state.get("path")?.as_str()? != path.to_string_lossy()
            || !state.get("rawReady")?.as_bool()? || !state.get("thumbReady")?.as_bool()? {
            return None;
        }
        if pm_engine::decode::source_decoder_route(path) == "libraw" {
            let saved: StrongStamp = serde_json::from_value(state.get("rawStamp")?.clone()).ok()?;
            let store = self.hub.store()?;
            let key = pm_engine::raw_decode_cache::RawDecodeKey::for_libraw(source_sha).blob_key();
            let _lease = store.acquire_read_lease(&key).ok()??;
            let file = store.root().join(CacheStore::rel_path_for(CachePartition::RawFixedDecode, &key));
            if strong_stamp(stat_file(&file).ok()?) != saved { return None; }
        }
        if state.get("analysisReady")?.as_bool()? {
            let store = self.hub.store()?;
            let active = store.analysis_revision(&source_sha, false).ok()?.0;
            let scope = pm_ai::analyzer::AnalysisScope::Full;
            let key = self.verified_analysis_key(path, source_sha, scope, active)?;
            self.hub.stored_analysis_digest(&key)?;
            if self.verified_analysis_key(path, source_sha, scope, active)? != key
                || store.analysis_revision(&source_sha, false).ok()?.0 != active
            {
                return None;
            }
        }
        (self.hub.source_sha256(path).ok()? == source_sha).then_some((epoch, json))
    }
}
