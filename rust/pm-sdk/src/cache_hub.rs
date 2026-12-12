//! Unified Session cache coordinator owning `pm_cache::{CacheStore, SpoolBudget}`,
//! `RawDecodeCoordinator`, `RamLruBudgets`, `GlobalGpuBudgetCoordinator`, and stamped
//! SHA-256 digest caches for source files, ONNX models, and `.dcp` profiles.

use anyhow::{Context, Result};
use pm_cache::{
    stat_file, stream_file_sha256, CachePartition, CacheStore, PinLevel, PutBlobRequest, RamLruBudgets,
    SourceFileStat, SpoolBudget,
};
use pm_engine::raw_decode_cache::RawDecodeCoordinator;
use pm_render_contract::gpu_budget::{GpuBudgetCoordinator, PhysicalDeviceKey};
use pm_render_contract::GpuIdentity;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, Weak};
#[cfg(test)]
use std::time::SystemTime;

pub(crate) fn system_total_ram_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    if let Ok(text) = fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|tok| tok.parse::<u64>().ok())
                {
                    return kb.saturating_mul(1024);
                }
            }
        }
    }
    // Conservative 8 GiB fallback if host memory info cannot be queried.
    8 * 1024 * 1024 * 1024
}

pub(crate) fn physical_device_key_from_identity(identity: &GpuIdentity) -> PhysicalDeviceKey {
    PhysicalDeviceKey {
        adapter_name: identity.name.clone(),
        backend: identity.backend.clone(),
        pci_bus_id: None,
        uuid: (!identity.uuid.is_empty()).then(|| identity.uuid.clone()),
        device_index: (identity.device_index >= 0).then_some(identity.device_index),
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RequestCacheTimings {
    pub key_build_ms: f64,
    /// Store lookup, verified decompression, f32 restoration and region assembly; excludes key work.
    pub restore_ms: f64,
    /// Foreground enqueue time only; compression/publication and queue wait are separate worker stats.
    pub persist_ms: f64,
}

#[derive(Clone, Copy)]
pub(crate) enum RequestCachePhase {
    Key,
    Restore,
    Persist,
}

type StrongStamp = (String, u64, u64, u64, i64, i64);

fn strong_stamp(stat: SourceFileStat) -> StrongStamp {
    (stat.canonical_path, stat.volume_id, stat.file_id, stat.byte_len, stat.mtime_ns, stat.ctime_ns)
}

#[derive(serde::Serialize, serde::Deserialize)]
struct VerifiedDigestManifest {
    role: String,
    stamps: Vec<Option<StrongStamp>>,
    digests: Vec<Option<[u8; 32]>>,
}

pub(crate) struct SessionCacheHub {
    cache_root: Option<PathBuf>,
    store: Option<Arc<CacheStore>>,
    sparse_persistence: Option<crate::retouch::SparseDeltaPersistence>,
    spool_budget: Arc<SpoolBudget>,
    raw_coordinator: Option<Arc<RawDecodeCoordinator>>,
    ram_budgets: RamLruBudgets,
    gpu_coordinator: Mutex<Arc<crate::runtime::GlobalGpuBudgetCoordinator>>,
    model_digests: Mutex<HashMap<PathBuf, (SourceFileStat, Option<SourceFileStat>, [u8; 32], Option<[u8; 32]>)>>,
    modelset_digests: Mutex<HashMap<PathBuf, (Vec<Option<SourceFileStat>>, [u8; 32])>>,
    dcp_digests: Mutex<HashMap<PathBuf, (SourceFileStat, [u8; 32])>>,
    source_digests: Mutex<HashMap<PathBuf, (SourceFileStat, [u8; 32])>>,
    analysis_component_digests: Mutex<HashMap<(String, [u8; 32]), [u8; 32]>>,
    live_analysis_digest: Mutex<Option<(Weak<pm_ai::analyzer::PhotoAnalysis>, [u8; 32])>>,
    request_cache_timings: Mutex<RequestCacheTimings>,
    retouch_preprocess: Arc<crate::retouch::model_pool::RetouchPreprocessCache>,
}

impl SessionCacheHub {
    pub fn new(cache_dir: Option<&Path>) -> Self {
        let spool_budget = SpoolBudget::global();
        let ram_budgets = RamLruBudgets::for_total_ram_bytes(system_total_ram_bytes());

        let (cache_root, store, spool_dir) = if let Some(dir) = cache_dir {
            let store_root = dir.join("pm-cache");
            let spool_dir = store_root.join("spools");
            let opened = CacheStore::open(&store_root).ok().map(Arc::new);
            if opened.is_some() {
                let _ = fs::create_dir_all(&spool_dir);
            }
            (Some(store_root), opened, spool_dir)
        } else {
            (None, None, std::env::temp_dir().join("pixelmaster-spool"))
        };

        let raw_coordinator = store.as_ref().map(|s| {
            Arc::new(RawDecodeCoordinator::new(
                Arc::clone(s),
                Arc::clone(&spool_budget),
                spool_dir.clone(),
            ))
        });

        let lock_dir = cache_root
            .as_ref()
            .map(|r| r.join(CachePartition::IndexAndControl.subdir()));
        let gpu_coordinator = Mutex::new(crate::runtime::global_gpu_coordinator(
            PhysicalDeviceKey::default(),
            lock_dir,
        ));

        let sparse_persistence = store.as_ref().and_then(|store| {
            crate::retouch::SparseDeltaPersistence::new(Arc::clone(store))
                .map_err(|error| eprintln!("[pm-sdk] requestCache: {error:#}"))
                .ok()
        });
        Self {
            cache_root,
            store,
            sparse_persistence,
            spool_budget,
            raw_coordinator,
            ram_budgets,
            gpu_coordinator,
            model_digests: Mutex::new(HashMap::new()),
            modelset_digests: Mutex::new(HashMap::new()),
            dcp_digests: Mutex::new(HashMap::new()),
            source_digests: Mutex::new(HashMap::new()),
            analysis_component_digests: Mutex::new(HashMap::new()),
            live_analysis_digest: Mutex::new(None),
            request_cache_timings: Mutex::new(RequestCacheTimings::default()),
            retouch_preprocess: Arc::new(crate::retouch::model_pool::RetouchPreprocessCache::new(
                ram_budgets.semantic_lru_bytes,
            )),
        }
    }

    #[cfg(test)]
    pub(crate) fn replace_store_for_test(&mut self, store: Arc<CacheStore>) {
        self.sparse_persistence = Some(crate::retouch::SparseDeltaPersistence::new(Arc::clone(&store)).unwrap());
        self.raw_coordinator = Some(Arc::new(RawDecodeCoordinator::new(
            Arc::clone(&store), Arc::clone(&self.spool_budget), store.root().join("spools"),
        )));
        self.store = Some(store);
    }

    pub fn store(&self) -> Option<&Arc<CacheStore>> {
        self.store.as_ref()
    }

    pub(crate) fn sparse_persistence(&self) -> Option<&crate::retouch::SparseDeltaPersistence> {
        self.sparse_persistence.as_ref()
    }

    /// Cumulative async work can cross render boundaries; never sum it into foreground wall time.
    pub(crate) fn request_cache_write_stats(&self) -> crate::retouch::RequestCacheWriteStats {
        self.sparse_persistence.as_ref().map(|writer| writer.stats()).unwrap_or_default()
    }

    pub fn raw_coordinator(&self) -> Option<&Arc<RawDecodeCoordinator>> {
        self.raw_coordinator.as_ref()
    }

    pub fn spool_budget(&self) -> &Arc<SpoolBudget> {
        &self.spool_budget
    }

    pub(crate) fn retouch_preprocess(&self) -> &Arc<crate::retouch::model_pool::RetouchPreprocessCache> {
        &self.retouch_preprocess
    }

    pub const fn ram_budgets(&self) -> RamLruBudgets {
        self.ram_budgets
    }

    pub fn gpu_coordinator(&self) -> Arc<crate::runtime::GlobalGpuBudgetCoordinator> {
        Arc::clone(&self.gpu_coordinator.lock().unwrap_or_else(|p| p.into_inner()))
    }

    pub fn update_gpu_device_identity(&self, identity: &GpuIdentity) {
        let key = physical_device_key_from_identity(identity);
        let lock_dir = self
            .cache_root
            .as_ref()
            .map(|r| r.join(CachePartition::IndexAndControl.subdir()));
        let coord = crate::runtime::global_gpu_coordinator(key, lock_dir);
        *self.gpu_coordinator.lock().unwrap_or_else(|p| p.into_inner()) = coord;
    }

    pub fn source_sha256(&self, path: &Path) -> Result<[u8; 32]> {
        let stamp = stat_file(path)?;
        let key_path = fs::canonicalize(path)?;
        if let Some((cached_stamp, digest)) = self
            .source_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key_path)
            .cloned()
        {
            if cached_stamp == stamp {
                return Ok(digest);
            }
        }
        let digest = stream_file_sha256(&key_path)?;
        anyhow::ensure!(stat_file(path)? == stamp, "source changed while hashing");
        let mut guard = self.source_digests.lock().unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 1024 {
            guard.clear();
        }
        guard.insert(key_path, (stamp, digest));
        Ok(digest)
    }

    pub fn dcp_sha256(&self, path: &Path) -> Result<[u8; 32]> {
        let stamp = stat_file(path)?;
        let key_path = fs::canonicalize(path)?;
        if let Some((cached_stamp, digest)) = self
            .dcp_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key_path)
            .cloned()
        {
            if cached_stamp == stamp {
                return Ok(digest);
            }
        }
        let digest = stream_file_sha256(&key_path)?;
        anyhow::ensure!(stat_file(path)? == stamp, "DCP changed while hashing");
        let mut guard = self.dcp_digests.lock().unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 256 {
            guard.clear();
        }
        guard.insert(key_path, (stamp, digest));
        Ok(digest)
    }

    /// Compute `(actual_model_sha256, external_weights_sha256)` strictly from disk bytes,
    /// cached by file identity, length, mtime and ctime, without constructing an ONNX Runtime session.
    pub fn model_digests(&self, model_path: &Path) -> Result<([u8; 32], Option<[u8; 32]>)> {
        let stamp = stat_file(model_path)?;
        let key_path = fs::canonicalize(model_path)?;
        let ext_path = external_weights_candidate(model_path);
        let ext_present_stamp = ext_path.as_deref().map(stat_file).transpose()?;

        if let Some((cached_stamp, cached_ext_stamp, model_sha, ext_sha)) = self
            .model_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key_path)
            .cloned()
        {
            if cached_stamp == stamp && cached_ext_stamp == ext_present_stamp {
                return Ok((model_sha, ext_sha));
            }
        }

        if let Some(digests) = self.model_digests_verified(model_path) {
            return Ok(digests);
        }
        let model_sha = stream_file_sha256(model_path)?;
        let ext_sha = match ext_path {
            Some(ref p) if p.is_file() => Some(stream_file_sha256(p)?),
            _ => None,
        };
        anyhow::ensure!(
            stat_file(model_path)? == stamp
                && external_weights_candidate(model_path).as_deref().map(stat_file).transpose()? == ext_present_stamp,
            "model files changed while computing cache identity"
        );
        let mut guard = self.model_digests.lock().unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 256 {
            guard.clear();
        }
        self.persist_verified_digests("model", &key_path,
            vec![Some(strong_stamp(stamp.clone())), ext_present_stamp.clone().map(strong_stamp)],
            vec![Some(model_sha), ext_sha]);
        guard.insert(key_path, (stamp, ext_present_stamp, model_sha, ext_sha));
        Ok((model_sha, ext_sha))
    }

    fn digest_blob_key(role: &str, path: &Path) -> String {
        let digest = pm_cache::sha256_bytes(path.to_string_lossy().as_bytes());
        format!("verified-{role}-v1-{}", digest.iter().map(|b| format!("{b:02x}")).collect::<String>())
    }

    fn persist_verified_digests(&self, role: &str, path: &Path, stamps: Vec<Option<StrongStamp>>, digests: Vec<Option<[u8; 32]>>) {
        let Some(store) = self.store() else { return; };
        let manifest = VerifiedDigestManifest { role: role.into(), stamps, digests };
        let Ok(bytes) = serde_json::to_vec(&manifest) else { return; };
        let _ = store.put_blob(PutBlobRequest {
            blob_key: &Self::digest_blob_key(role, path), partition: CachePartition::IndexAndControl,
            manifest_bytes: &bytes, payload: &[], pin_level: PinLevel::SoftProject, epoch: 1,
        });
    }

    fn verified_digests(&self, role: &str, path: &Path, stamps: Vec<Option<StrongStamp>>) -> Option<Vec<Option<[u8; 32]>>> {
        // Non-Unix SourceFileStat has no inode/ctime identity: never trust persisted digests there.
        if !cfg!(unix) { return None; }
        let blob = self.store()?.get_blob(&Self::digest_blob_key(role, path), 64 * 1024).ok()??;
        let manifest: VerifiedDigestManifest = serde_json::from_slice(&blob.manifest_bytes).ok()?;
        (manifest.role == role && manifest.stamps == stamps).then_some(manifest.digests)
    }

    /// Cold display lookup may reuse verified bytes, but must never hash multi-GB weights.
    pub(crate) fn model_digests_verified(&self, path: &Path) -> Option<([u8; 32], Option<[u8; 32]>)> {
        let stamp = stat_file(path).ok()?;
        let canonical = fs::canonicalize(path).ok()?;
        let external = external_weights_candidate(path).as_deref().map(stat_file).transpose().ok()?;
        if let Some((s, e, model, weights)) = self.model_digests.lock().unwrap_or_else(|p| p.into_inner()).get(&canonical) {
            if s == &stamp && e == &external { return Some((*model, *weights)); }
        }
        let digests = self.verified_digests("model", &canonical,
            vec![Some(strong_stamp(stamp.clone())), external.clone().map(strong_stamp)])?;
        if digests.len() != 2 || digests[1].is_some() != external.is_some() { return None; }
        let pair = (digests[0]?, digests[1]);
        self.model_digests.lock().unwrap_or_else(|p| p.into_inner())
            .insert(canonical, (stamp, external, pair.0, pair.1));
        Some(pair)
    }

    fn modelset_digest_verified(&self, path: &Path) -> Option<[u8; 32]> {
        let canonical = fs::canonicalize(path).ok()?;
        let stamps = pm_ai::analysis_cache::modelset_file_stamps(&canonical)?;
        if let Some((saved, digest)) = self.modelset_digests.lock().unwrap_or_else(|p| p.into_inner()).get(&canonical) {
            if saved == &stamps { return Some(*digest); }
        }
        let digests = self.verified_digests("analysis-modelset", &canonical,
            stamps.iter().cloned().map(|s| s.map(strong_stamp)).collect())?;
        if digests.len() != 1 { return None; }
        let digest = digests[0]?;
        self.modelset_digests.lock().unwrap_or_else(|p| p.into_inner()).insert(canonical, (stamps, digest));
        Some(digest)
    }

    pub(crate) fn active_retouch_model_digests(&self, params: &pm_engine::AdjustParams, dir: Option<&Path>, hash_missing: bool)
        -> Result<Option<std::collections::BTreeMap<&'static str, ([u8; 32], Option<[u8; 32]>)>>> {
        let degrees = crate::retouch::degrees_with_dir(params, dir);
        let mut models = std::collections::BTreeMap::new();
        for (degree, spec) in degrees.iter().zip(crate::retouch::STAGE_SPECS.iter()) {
            if *degree == 0.0 || models.contains_key(spec.preset.key()) { continue; }
            let Some(dir) = dir else { anyhow::bail!("active retouch model {} requires retouchModelsDir", spec.preset.key()); };
            let path = pm_ai::model_paths::resolve_retouch_paths(dir, spec.preset.key()).model;
            let digests = if hash_missing { Some(self.model_digests(&path)
                .with_context(|| format!("active retouch model {}: {}", spec.preset.key(), path.display()))?) }
                else { self.model_digests_verified(&path) };
            let Some(digests) = digests else { return Ok(None); };
            models.insert(spec.preset.key(), digests);
        }
        Ok(Some(models))
    }

    /// Non-blocking model identity for ephemeral RAM preview keys using Unix strong file stat stamps
    /// without foreground SHA-256 hashing of multi-MB ONNX weights; invariant before/after verification.
    pub(crate) fn active_retouch_model_identity_fast(&self, params: &pm_engine::AdjustParams, dir: Option<&Path>)
        -> Result<Vec<(&'static str, (StrongStamp, Option<StrongStamp>))>> {
        let degrees = crate::retouch::degrees_with_dir(params, dir);
        let mut out = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (degree, spec) in degrees.iter().zip(crate::retouch::STAGE_SPECS.iter()) {
            if *degree == 0.0 || !seen.insert(spec.preset.key()) { continue; }
            let Some(dir) = dir else { anyhow::bail!("active retouch model {} requires retouchModelsDir", spec.preset.key()); };
            let path = pm_ai::model_paths::resolve_retouch_paths(dir, spec.preset.key()).model;
            let stamp = stat_file(&path)
                .with_context(|| format!("active retouch model {}: {}", spec.preset.key(), path.display()))?;
            let ext = external_weights_candidate(&path).as_deref().map(stat_file).transpose()?;
            out.push((spec.preset.key(), (strong_stamp(stamp), ext.map(strong_stamp))));
        }
        Ok(out)
    }

    pub(crate) fn effect_render_dependency_digest(&self, recipe: &crate::Recipe, config: &crate::SdkConfig, hash_missing: bool) -> Result<Option<[u8; 32]>> {
        let Some(models) = self.active_retouch_model_digests(&recipe.params, config.retouch_models_dir.as_deref(), hash_missing).ok().flatten()
            else { return Ok(None); };
        let dcp = match recipe.dcp_profile_path.as_deref() {
            Some(path) => match self.dcp_sha256(path) { Ok(sha) => Some(sha), Err(_) => return Ok(None) },
            None => None,
        };
        Ok(Some(pm_cache::sha256_bytes(&serde_json::to_vec(&(models, dcp))?)))
    }

    pub fn modelset_digest_cached(&self, models_dir: &Path) -> Option<[u8; 32]> {
        let key_path = fs::canonicalize(models_dir).unwrap_or_else(|_| models_dir.to_path_buf());
        let stamps = pm_ai::analysis_cache::modelset_file_stamps(&key_path)?;
        if let Some((cached_stamps, digest)) = self
            .modelset_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key_path)
        {
            if cached_stamps == &stamps {
                return Some(*digest);
            }
        }
        if let Some(digest) = self.modelset_digest_verified(&key_path) {
            return Some(digest);
        }
        let digest = pm_ai::analysis_cache::modelset_key(&key_path)?;
        if pm_ai::analysis_cache::modelset_file_stamps(&key_path)? != stamps {
            return None;
        }
        let mut guard = self
            .modelset_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 32 {
            guard.clear();
        }
        self.persist_verified_digests("analysis-modelset", &key_path,
            stamps.iter().cloned().map(|s| s.map(strong_stamp)).collect(), vec![Some(digest)]);
        guard.insert(key_path, (stamps, digest));
        Some(digest)
    }

    pub fn analysis_cache_key_cached(
        &self,
        path: &Path,
        models_dir: &Path,
    ) -> Option<pm_ai::analysis_cache::AnalysisCacheKey> {
        let photo_sha = self.source_sha256(path).ok()?;
        let modelset = self.modelset_digest_cached(models_dir)?;
        pm_ai::analysis_cache::AnalysisCacheKey::from_digests(path, photo_sha, modelset)
    }

    /// Weak ownership keeps the version identity alive without retaining analysis buffers.
    pub fn analysis_component_digest_cached(
        &self,
        analysis: &Arc<pm_ai::analyzer::PhotoAnalysis>,
    ) -> [u8; 32] {
        let version = Arc::downgrade(analysis);
        if let Some((cached_version, digest)) = self
            .live_analysis_digest
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
        {
            if Weak::ptr_eq(cached_version, &version) {
                return *digest;
            }
        }
        let digest = compute_analysis_component_digest(analysis);
        *self.live_analysis_digest.lock().unwrap_or_else(|p| p.into_inner()) =
            Some((version, digest));
        digest
    }

    pub(crate) fn record_request_cache_timing(&self, phase: RequestCachePhase, elapsed_ms: f64) {
        let mut timings = self.request_cache_timings.lock().unwrap_or_else(|p| p.into_inner());
        match phase {
            RequestCachePhase::Key => timings.key_build_ms += elapsed_ms,
            RequestCachePhase::Restore => timings.restore_ms += elapsed_ms,
            RequestCachePhase::Persist => timings.persist_ms += elapsed_ms,
        }
    }

    pub(crate) fn request_cache_timings(&self) -> RequestCacheTimings {
        *self.request_cache_timings.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Drain at render start and end so timings never include another request.
    pub(crate) fn take_request_cache_timings(&self) -> RequestCacheTimings {
        std::mem::take(&mut *self.request_cache_timings.lock().unwrap_or_else(|p| p.into_inner()))
    }

    pub fn cached_analysis_component_digest(
        &self,
        blob_key: &str,
        source_sha256: [u8; 32],
    ) -> Option<[u8; 32]> {
        self.analysis_component_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&(blob_key.to_string(), source_sha256))
            .copied()
    }

    pub fn cache_analysis_component_digest(
        &self,
        blob_key: String,
        source_sha256: [u8; 32],
        digest: [u8; 32],
    ) {
        let mut guard = self
            .analysis_component_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 1024 {
            guard.clear();
        }
        guard.insert((blob_key, source_sha256), digest);
    }

    /// Record final-target preparation status in SQLite WAL manifest so `"准备整个项目"`
    /// can resume cleanly after interruption or app restart.
    pub fn record_prep_state(
        &self,
        project_epoch: i64,
        photo_id: &str,
        target_epoch: i64,
        state_json: &str,
    ) {
        let Some(store) = &self.store else {
            return;
        };
        let _ = store.upsert_prep_manifest(project_epoch, photo_id, target_epoch, state_json);
    }

    pub fn load_prep_state(&self, project_epoch: i64, photo_id: &str) -> Option<(i64, String)> {
        self.store
            .as_ref()
            .and_then(|s| s.load_prep_manifest(project_epoch, photo_id).ok().flatten())
    }

    /// Persist canonical thumbnail JPEG into `OriginalPyramidAndThumbs` so cold launches never decode RAW again.
    pub fn store_thumbnail_blob(&self, source_sha256: [u8; 32], max_edge: u32, jpeg_bytes: &[u8]) {
        let Some(store) = &self.store else {
            return;
        };
        let key_hex: String = source_sha256.iter().map(|b| format!("{b:02x}")).collect();
        let blob_key = format!("thumb-{key_hex}-{max_edge}");
        let manifest = serde_json::json!({
            "role": "ThumbnailJpeg",
            "source_sha256": key_hex,
            "max_edge": max_edge,
        })
        .to_string();
        let _ = store.put_blob(PutBlobRequest {
            blob_key: &blob_key,
            partition: CachePartition::OriginalPyramidAndThumbs,
            manifest_bytes: manifest.as_bytes(),
            payload: jpeg_bytes,
            pin_level: PinLevel::SoftProject,
            epoch: 1,
        });
    }

    pub fn load_thumbnail_blob(&self, source_sha256: [u8; 32], max_edge: u32) -> Option<Vec<u8>> {
        let store = self.store.as_ref()?;
        let key_hex: String = source_sha256.iter().map(|b| format!("{b:02x}")).collect();
        let blob_key = format!("thumb-{key_hex}-{max_edge}");
        store
            .get_blob(&blob_key, 16 * 1024 * 1024)
            .ok()
            .flatten()
            .map(|b| b.payload)
    }
}

pub(crate) fn external_weights_candidate(model_path: &Path) -> Option<PathBuf> {
    let fname = model_path.file_name()?.to_str()?;
    let data = model_path.with_file_name(format!("{fname}.data"));
    data.is_file().then_some(data)
}

#[derive(Clone)]
pub struct BackgroundCacheHandle {
    pub(crate) hub: Arc<SessionCacheHub>,
    pub(crate) config: crate::SdkConfig,
}

impl BackgroundCacheHandle {
    pub fn read_thumbnail_cached(&self, path: &Path, max_edge: u32) -> Result<Vec<u8>> {
        let edge = max_edge.max(64);
        if let Ok(source_sha) = self.hub.source_sha256(path) {
            if let Some(hit) = self.hub.load_thumbnail_blob(source_sha, edge) {
                return Ok(hit);
            }
            let bytes = pm_engine::thumbnail(path, edge)?;
            self.hub.store_thumbnail_blob(source_sha, edge, &bytes);
            return Ok(bytes);
        }
        pm_engine::thumbnail(path, edge)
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
        if has_auxiliary_state || custom_mask_digest != [0; 32] || recipe.params.ai_denoise_amount > 0.0 {
            return Ok(None);
        }
        let Some(store) = self.hub.store() else {
            return Ok(None);
        };
        let Some(render_dependency_digest) = self.hub.effect_render_dependency_digest(recipe, &self.config, false)? else {
            return Ok(None);
        };
        let source_sha256 = self.hub.source_sha256(path)?;
        let final_recipe_digest = crate::retouch::sync_prebake::SyncEpochGuard::recipe_digest(recipe)?;
        let analysis_component_digest = self
            .config
            .models_dir
            .as_ref()
            .and_then(|models| {
                let modelset = self.hub.modelset_digest_verified(models)?;
                let key = pm_ai::analysis_cache::AnalysisCacheKey::from_digests(path, source_sha256, modelset)?;
                let blob_key = pm_ai::analysis_cache::store_blob_key(&key);
                if let Some(hit) = self
                    .hub
                    .cached_analysis_component_digest(&blob_key, source_sha256)
                {
                    return Some(hit);
                }
                let analysis = pm_ai::analysis_cache::read_from_store(store, &key).or_else(|| {
                    self.config
                        .cache_dir
                        .as_ref()
                        .and_then(|d| pm_ai::analysis_cache::read_in(&key, d))
                })?;
                let digest = compute_analysis_component_digest(&analysis);
                self.hub
                    .cache_analysis_component_digest(blob_key, source_sha256, digest);
                Some(digest)
            });
        let needs_analysis = crate::retouch::sync_prebake::derive_sync_execution_plan(recipe, false, false, self.config.retouch_models_dir.as_deref()).needs_analysis;
        if needs_analysis && analysis_component_digest.is_none() { return Ok(None); }
        let analysis_component_digest = analysis_component_digest.unwrap_or([0; 32]);
        let id = crate::retouch::effect_pyramid::EffectPyramidIdentity {
            source_sha256,
            final_recipe_digest,
            analysis_component_digest,
            custom_mask_digest,
            target_epoch,
            render_dependency_digest,
        };
        crate::retouch::effect_pyramid::load_best_effect_pyramid_level(store, &id, requested_edge)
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
        if window.is_empty() {
            return;
        }
        let hub = Arc::clone(&self.hub);
        let _ = std::thread::Builder::new()
            .name("pm-bg-raw-window".into())
            .spawn(move || {
                for (prio, path) in window {
                    while foreground.load(std::sync::atomic::Ordering::Acquire) > 0 {
                        if cancel_flag.load(std::sync::atomic::Ordering::Acquire) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(25));
                    }
                    if cancel_flag.load(std::sync::atomic::Ordering::Acquire) {
                        return;
                    }
                    if let Ok((decoded, _)) = raw_coord.load_or_decode_default(&path, prio, true) {
                        if let Ok(thumb) = pm_engine::thumbnail(&path, 256) {
                            hub.store_thumbnail_blob(decoded.source_sha256, 256, &thumb);
                        }
                    }
                }
            });
    }

    pub fn prepare_single_photo(
        &self,
        path: &Path,
        include_analysis: bool,
        project_epoch: i64,
        target_epoch: i64,
    ) -> Result<()> {
        let source_sha = self.hub.source_sha256(path)?;
        let decoded = if let Some(raw_coord) = self.hub.raw_coordinator() {
            let (entry, _) = raw_coord.load_or_decode_default(
                path,
                pm_engine::raw_decode_cache::DecodePriority::WindowNeighbor,
                true,
            )?;
            Arc::clone(&entry.image)
        } else {
            let (img, _) = pm_engine::decode::decode_file_with_meta(path)?;
            Arc::new(img)
        };
        if let Ok(thumb) = pm_engine::thumbnail(path, 256) {
            self.hub.store_thumbnail_blob(source_sha, 256, &thumb);
        }
        let mut analysis_ready = false;
        if include_analysis {
            if let Some(models) = &self.config.models_dir {
                if let Some(key) = self.hub.analysis_cache_key_cached(path, models) {
                    let cached = self
                        .hub
                        .store()
                        .and_then(|s| pm_ai::analysis_cache::read_from_store(s, &key))
                        .or_else(|| {
                            self.config
                                .cache_dir
                                .as_ref()
                                .and_then(|d| pm_ai::analysis_cache::read_in(&key, d))
                        });
                    if cached.is_some() {
                        analysis_ready = true;
                    } else {
                        if let Some(library) = &self.config.ort_library {
                            pm_ai::session::configure_ort_library(library)?;
                        }
                        let provider = crate::runtime::analysis_models::SharedAnalysisModels::new(
                            models.clone(), self.config.backend == crate::Backend::Cpu,
                            self.hub.clone(), pm_render_contract::gpu_budget::GpuPriority::BackgroundPrep, None,
                        );
                        let fresh_res = pm_ai::analyzer::NativePhotoAnalyzer::with_provider(models, provider)
                            .analyze(&decoded);
                        let _ = crate::runtime::analysis_models::unload_idle_analysis_models(
                            &self.hub.gpu_coordinator(),
                        );
                        let fresh = fresh_res?;
                        if let Some(store) = self.hub.store() {
                            let _ = pm_ai::analysis_cache::write_to_store(
                                store,
                                &key,
                                &fresh,
                                PinLevel::SoftProject,
                            );
                        }
                        if let Some(dir) = &self.config.cache_dir {
                            pm_ai::analysis_cache::write_in(&key, &fresh, dir);
                        }
                        analysis_ready = true;
                    }
                }
            }
        }
        let hex_id: String = source_sha.iter().map(|b| format!("{b:02x}")).collect();
        let state_json = serde_json::json!({
            "rawReady": true,
            "thumbReady": true,
            "analysisReady": analysis_ready,
            "path": path.display().to_string(),
        })
        .to_string();
        self.hub
            .record_prep_state(project_epoch, &hex_id, target_epoch, &state_json);
        Ok(())
    }

    pub fn load_project_prep_state(&self, project_epoch: i64, path: &Path) -> Option<(i64, String)> {
        let source_sha = self.hub.source_sha256(path).ok()?;
        let hex_id: String = source_sha.iter().map(|b| format!("{b:02x}")).collect();
        self.hub.load_prep_state(project_epoch, &hex_id)
    }

    pub fn gpu_budget_snapshot(&self) -> pm_render_contract::gpu_budget::GpuBudgetSnapshot {
        self.hub.gpu_coordinator().snapshot()
    }
}

fn feed_opt_bytes(hasher: &mut sha2::Sha256, bytes: Option<&[u8]>) {
    use sha2::Digest;
    match bytes {
        None => hasher.update([0u8]),
        Some(slice) => {
            hasher.update([1u8]);
            hasher.update((slice.len() as u64).to_le_bytes());
            hasher.update(slice);
        }
    }
}

fn feed_quantized_flow(hasher: &mut sha2::Sha256, values: &[f32]) {
    use sha2::Digest;
    const FLOW_QUANT_SCALE: f32 = 128.0;
    hasher.update((values.len() as u64).to_le_bytes());
    let mut buf = Vec::with_capacity(values.len() * 2);
    for &v in values {
        let q = (v * FLOW_QUANT_SCALE)
            .round()
            .clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    hasher.update(&buf);
}

fn feed_flow_list(
    hasher: &mut sha2::Sha256,
    flows: &[Option<pm_ai::face_flow::FaceFlowField>],
    with_subtle: bool,
) {
    use sha2::Digest;
    hasher.update((flows.len() as u32).to_le_bytes());
    for flow_opt in flows {
        match flow_opt {
            None => hasher.update([0u8]),
            Some(flow) => {
                hasher.update([1u8]);
                hasher.update(flow.width.to_le_bytes());
                hasher.update(flow.height.to_le_bytes());
                for v in flow.flow_from_source {
                    hasher.update(v.to_bits().to_le_bytes());
                }
                for v in flow.source_from_flow_rot {
                    hasher.update(v.to_bits().to_le_bytes());
                }
                feed_quantized_flow(hasher, &flow.primary_xy);
                if with_subtle {
                    feed_quantized_flow(hasher, &flow.subtle_xy);
                }
            }
        }
    }
}

fn feed_body_field(hasher: &mut sha2::Sha256, field: &pm_ai::body_shaping_v1::BodyShapingFlowField) {
    use sha2::Digest;
    hasher.update(field.width.to_le_bytes());
    hasher.update(field.height.to_le_bytes());
    hasher.update(field.condition.to_le_bytes());
    for v in &field.flow_from_source {
        hasher.update(v.to_bits().to_le_bytes());
    }
    for v in &field.source_from_flow {
        hasher.update(v.to_bits().to_le_bytes());
    }
    hasher.update((field.interleaved_xy.len() as u64).to_le_bytes());
    for v in &field.interleaved_xy {
        hasher.update(v.to_bits().to_le_bytes());
    }
}

/// Canonical persistence-invariant digest of `PhotoAnalysis`:
/// matches identically before AND after `PMAIC11` (`analysis_cache`) disk serialization,
/// including i16 flow quantization and empty preview canonicalization, eliminating false misses
/// across Session 1 (analyze in RAM) and Session 2 (restored from `PMAIC11` after restart).
pub(crate) fn compute_analysis_component_digest(
    analysis: &pm_ai::analyzer::PhotoAnalysis,
) -> [u8; 32] {
    use sha2::Digest;
    let mut hasher = sha2::Sha256::new();
    hasher.update(pm_ai::analyzer::MODEL_REVISION.as_bytes());
    hasher.update([0u8]);
    hasher.update(pm_ai::analysis_cache::MODELSET_SALT);

    if let Ok(ctx_json) = serde_json::to_vec(&analysis.context) {
        hasher.update((ctx_json.len() as u64).to_le_bytes());
        hasher.update(&ctx_json);
    }

    hasher.update(analysis.source_width.to_le_bytes());
    hasher.update(analysis.source_height.to_le_bytes());
    hasher.update(analysis.proxy_width.to_le_bytes());
    hasher.update(analysis.proxy_height.to_le_bytes());
    hasher.update(analysis.person_count.to_le_bytes());
    for s in analysis.slot_faces {
        hasher.update(s.to_le_bytes());
    }

    feed_opt_bytes(&mut hasher, analysis.face_mask_rgba.as_deref());
    feed_opt_bytes(&mut hasher, analysis.local_tone_bank.as_deref());

    hasher.update((analysis.retouch_patches.len() as u32).to_le_bytes());
    for patch in &analysis.retouch_patches {
        for c in patch.source_rect {
            hasher.update(c.to_le_bytes());
        }
        hasher.update((patch.rgba.len() as u64).to_le_bytes());
        hasher.update(&patch.rgba);
    }

    for preview in &analysis.person_previews {
        let bytes = preview.as_deref().unwrap_or(&[]);
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }

    feed_flow_list(&mut hasher, &analysis.face_flows, true);
    feed_flow_list(&mut hasher, &analysis.face_smooth_flows, false);
    feed_flow_list(&mut hasher, &analysis.body_slim_flows, false);

    hasher.update((analysis.body_shaping_materials.len() as u32).to_le_bytes());
    for m in &analysis.body_shaping_materials {
        hasher.update((m.pose_index as u32).to_le_bytes());
        for v in m.source_bbox {
            hasher.update(v.to_bits().to_le_bytes());
        }
        for v in m.proxy_bbox {
            hasher.update(v.to_bits().to_le_bytes());
        }
        let cond_tag = match m.normal_condition {
            None => 0u8,
            Some(0) => 1u8,
            Some(1) => 2u8,
            Some(_) => 255u8,
        };
        hasher.update([cond_tag]);
        match &m.base_fields {
            None => hasher.update([0u8]),
            Some(fields) => {
                hasher.update([1u8]);
                for f in fields {
                    feed_body_field(&mut hasher, f);
                }
            }
        }
        hasher.update((m.feedback_scopes.len() as u32).to_le_bytes());
        for fb in &m.feedback_scopes {
            hasher.update((fb.key.pose_indices.len() as u32).to_le_bytes());
            for &pi in &fb.key.pose_indices {
                hasher.update((pi as u32).to_le_bytes());
            }
            hasher.update(&fb.key.condition_codes);
            hasher.update(fb.key.source_rgb_sha256.as_bytes());
            hasher.update(fb.stage_rgb_sha256.as_bytes());
            feed_body_field(&mut hasher, &fb.field);
        }
        match &m.local_mask {
            None => hasher.update([0u8]),
            Some(mask) => {
                hasher.update([1u8]);
                hasher.update(mask.width.to_le_bytes());
                hasher.update(mask.height.to_le_bytes());
                hasher.update(mask.source_width.to_le_bytes());
                hasher.update(mask.source_height.to_le_bytes());
                for v in mask.roi_origin {
                    hasher.update(v.to_bits().to_le_bytes());
                }
                for v in mask.source_from_mask {
                    hasher.update(v.to_bits().to_le_bytes());
                }
                hasher.update((mask.encoded_labels.len() as u64).to_le_bytes());
                hasher.update(&mask.encoded_labels);
            }
        }
    }

    hasher.finalize().into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn analysis() -> Arc<pm_ai::analyzer::PhotoAnalysis> {
        Arc::new(pm_ai::analyzer::PhotoAnalysis {
            context: Default::default(),
            source_width: 32,
            source_height: 24,
            proxy_width: 32,
            proxy_height: 24,
            person_count: 0,
            face_mask_rgba: None,
            local_tone_bank: Some(vec![7; 32 * 24 * 68]),
            retouch_patches: Vec::new(),
            slot_faces: [-1; 4],
            person_previews: std::array::from_fn(|_| None),
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        })
    }

    #[test]
    fn analysis_digest_reuses_only_the_immutable_version_without_retaining_buffers() {
        let hub = SessionCacheHub::new(None);
        let mut analysis = analysis();
        let original = compute_analysis_component_digest(&analysis);
        assert_eq!(hub.analysis_component_digest_cached(&analysis), original);
        assert_eq!(hub.analysis_component_digest_cached(&Arc::clone(&analysis)), original);
        assert_eq!(Arc::strong_count(&analysis), 1, "digest cache must not retain large buffers");
        let previous_version = Arc::downgrade(&analysis);
        Arc::make_mut(&mut analysis).local_tone_bank.as_mut().unwrap()[0] ^= 1;
        let changed = hub.analysis_component_digest_cached(&analysis);
        assert_ne!(changed, original);
        assert_eq!(changed, compute_analysis_component_digest(&analysis));
        assert!(previous_version.upgrade().is_none(), "mutation dissociates the cached version");
        let weak = Arc::downgrade(&analysis);
        drop(analysis);
        assert!(weak.upgrade().is_none());
        let replacement = self::analysis();
        assert_eq!(hub.analysis_component_digest_cached(&replacement), original);
    }

    #[test]
    fn modelset_digest_reuses_only_matching_file_versions() -> anyhow::Result<()> {
        let qa = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../ml/qa/ui_preview_performance/20261210_slider_latency_v1/sdk_contracts");
        fs::create_dir_all(&qa)?;
        let directory = tempfile::tempdir_in(qa)?;
        let model = directory.path().join("scrfd_2.5g_bnkps.onnx");
        fs::write(&model, b"version-a")?;
        let hub = SessionCacheHub::new(None);
        let first = hub.modelset_digest_cached(directory.path()).unwrap();
        assert_eq!(hub.modelset_digest_cached(directory.path()), Some(first));
        fs::write(&model, b"version-b")?;
        fs::File::options().write(true).open(&model)?.set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(2))?;
        let second = hub.modelset_digest_cached(directory.path()).unwrap();
        assert_ne!(second, first);
        fs::remove_file(model)?;
        assert_ne!(hub.modelset_digest_cached(directory.path()), Some(second));
        Ok(())
    }

    #[test]
    fn model_digest_reuse_checks_both_model_and_external_weight_stamps() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.onnx");
        let external = dir.path().join("model.onnx.data");
        fs::write(&model, b"model-a").unwrap();
        fs::write(&external, b"weights-a").unwrap();
        let hub = SessionCacheHub::new(None);
        let first = hub.model_digests(&model).unwrap();
        assert_eq!(first, (pm_cache::sha256_bytes(b"model-a"), Some(pm_cache::sha256_bytes(b"weights-a"))));
        assert_eq!(hub.model_digests(&model).unwrap(), first);
        fs::write(&external, b"weights-b").unwrap();
        fs::File::options().write(true).open(&external).unwrap()
            .set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1)).unwrap();
        let changed_external = hub.model_digests(&model).unwrap();
        assert_eq!(changed_external.0, first.0);
        assert_ne!(changed_external.1, first.1);
        #[cfg(unix)]
        {
            let modified = fs::metadata(&external).unwrap().modified().unwrap();
            fs::write(&external, b"weights-c").unwrap();
            fs::File::options().write(true).open(&external).unwrap().set_modified(modified).unwrap();
            assert_eq!(hub.model_digests(&model).unwrap().1, Some(pm_cache::sha256_bytes(b"weights-c")), "ctime detects same-length edits even when mtime is restored");
        }
        let external_before_model_change = hub.model_digests(&model).unwrap().1;
        fs::write(&model, b"model-b").unwrap();
        fs::File::options().write(true).open(&model).unwrap()
            .set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(2)).unwrap();
        let changed_model = hub.model_digests(&model).unwrap();
        assert_ne!(changed_model.0, first.0);
        assert_eq!(changed_model.1, external_before_model_change);
        fs::remove_file(&external).unwrap();
        assert_eq!(hub.model_digests(&model).unwrap(), (changed_model.0, None));
        fs::write(&external, b"weights-new").unwrap();
        assert_eq!(hub.model_digests(&model).unwrap().1, Some(pm_cache::sha256_bytes(b"weights-new")));
    }
}

#[cfg(test)]
#[path = "cache_hub_effect_tests.rs"]
mod effect_dependency_tests;

#[allow(dead_code)]
fn _check_gpu_budget_trait_link(c: &dyn GpuBudgetCoordinator) {
    let _ = c.snapshot();
}

#[derive(Debug)]
struct SpoolExternalAdapter(Arc<SpoolBudget>);

impl pm_render_contract::gpu_budget::ExternalDiskBudget for SpoolExternalAdapter {
    fn try_reserve_spool(
        &self,
        bytes: u64,
        label: &str,
    ) -> std::result::Result<Box<dyn Send + Sync>, String> {
        let lease = self
            .0
            .try_reserve(bytes, label)
            .map_err(|e| format!("{e:#}"))?;
        Ok(Box::new(lease))
    }
}

pub(crate) fn spool_external_adapter(
    budget: &Arc<SpoolBudget>,
) -> Arc<dyn pm_render_contract::gpu_budget::ExternalDiskBudget> {
    Arc::new(SpoolExternalAdapter(Arc::clone(budget)))
}
