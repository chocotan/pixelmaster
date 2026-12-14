//! Unified Session cache coordinator owning `pm_cache::{CacheStore, SpoolBudget}`,
//! `RawDecodeCoordinator`, `RamLruBudgets`, `GlobalGpuBudgetCoordinator`,
//! verified source identities and stamped SHA-256 digests for ONNX models and `.dcp` profiles.

use anyhow::{Context, Result};
use pm_cache::{
    stat_file, stream_file_sha256, CachePartition, CacheStore, PinLevel, PutBlobRequest, RamLruBudgets,
    SourceFileStat, SpoolBudget,
};
use pm_engine::raw_decode_cache::{DecodePriority, DecodedWithMeta, RawDecodeCoordinator};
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

pub(crate) fn validate_base_models(models: &Path) -> Result<()> {
    use pm_ai::analysis_models::AnalysisModelKind::{BodyParser, FaceParser, Landmark, Pose, Scrfd};
    for kind in [Scrfd, Landmark, Pose, BodyParser, FaceParser] {
        kind.resolve_required_for_explicit_feature(models)
            .with_context(|| format!("局部识别模型缺失或校验失败：{}", kind.filename()))?;
    }
    Ok(())
}

pub(crate) fn has_usable_masks(analysis: &pm_ai::analyzer::PhotoAnalysis) -> bool {
    let pixels = (analysis.proxy_width as usize).checked_mul(analysis.proxy_height as usize);
    let usable = |mask: Option<&[u8]>, channels: usize| {
        mask.is_some_and(|bytes| {
            pixels.and_then(|n| n.checked_mul(channels)) == Some(bytes.len())
                && bytes.iter().any(|&value| value != 0)
        })
    };
    usable(analysis.local_tone_bank.as_deref(), pm_ai::body_parser::LOCAL_TONE_CHANNELS)
        || usable(analysis.face_mask_rgba.as_deref(), 4)
}

pub(crate) struct SessionCacheHub {
    cache_root: Option<PathBuf>,
    store: Option<Arc<CacheStore>>,
    sparse_persistence: Option<crate::retouch::SparseDeltaPersistence>,
    spool_budget: Arc<SpoolBudget>,
    raw_coordinator: Option<Arc<RawDecodeCoordinator>>,
    pub(crate) decoded_cache: Mutex<crate::DecodedLruCache>,
    ram_budgets: RamLruBudgets,
    gpu_coordinator: Mutex<Arc<crate::runtime::GlobalGpuBudgetCoordinator>>,
    model_digests: Mutex<HashMap<PathBuf, (SourceFileStat, Option<SourceFileStat>, [u8; 32], Option<[u8; 32]>)>>,
    modelset_digests: Mutex<HashMap<(PathBuf, pm_ai::analyzer::AnalysisScope, [u8; 32]), (Vec<Option<SourceFileStat>>, [u8; 32])>>,
    dcp_digests: Mutex<HashMap<PathBuf, (SourceFileStat, [u8; 32])>>,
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
            (None, None, std::env::temp_dir().join("pixelmaster-native-spool"))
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
            decoded_cache: Mutex::new(crate::DecodedLruCache::new(ram_budgets.decode_lru_bytes)),
            ram_budgets,
            gpu_coordinator,
            model_digests: Mutex::new(HashMap::new()),
            modelset_digests: Mutex::new(HashMap::new()),
            dcp_digests: Mutex::new(HashMap::new()),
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
        if let Some(coord) = self.raw_coordinator() {
            return coord.source_sha256(path);
        }
        pm_cache::source_token::verified_file_sha256(path, &stat_file(path)?)
    }

    pub(crate) fn decode_source(&self, path: &Path, priority: DecodePriority) -> Result<Arc<DecodedWithMeta>> {
        if let Some(coord) = self.raw_coordinator() {
            return coord.load_or_decode_default(path, priority, true).map(|(entry, _)| entry);
        }
        // Even without a persistent store, hash and decode the same immutable bytes.
        let spool = tempfile::tempdir()?;
        let token = pm_cache::capture_verified_source_snapshot(path, spool.path(), &self.spool_budget)?;
        let (image, raw_meta) = pm_engine::decode::decode_file_with_meta_and_route(token.snapshot_path(), path)?;
        anyhow::ensure!(stat_file(path)? == token.stat, "source changed during decode; reopen the photo");
        Ok(Arc::new(DecodedWithMeta {
            image: Arc::new(image),
            raw_meta,
            source_sha256: token.source_sha256,
        }))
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

    fn modelset_role(binding: [u8; 32]) -> String {
        format!("analysis-modelset-v3-{}", pm_ai::portrait_trace::hex(binding))
    }

    #[cfg(test)]
    pub(crate) fn modelset_digest_verified(&self, path: &Path) -> Option<[u8; 32]> {
        self.modelset_digest_verified_for_scope(path, pm_ai::analyzer::AnalysisScope::Full)
    }

    pub(crate) fn modelset_digest_verified_for_scope(
        &self,
        path: &Path,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Option<[u8; 32]> {
        let canonical = fs::canonicalize(path).ok()?;
        let stamps = pm_ai::analysis_cache::modelset_file_stamps_for_scope(&canonical, scope)?;
        let binding = crate::ModelCatalogSnapshot::capture().ok()?.fingerprint(scope);
        let cache_key = (canonical.clone(), scope, binding);
        if let Some((saved, digest)) = self.modelset_digests.lock().unwrap_or_else(|p| p.into_inner()).get(&cache_key) {
            if saved == &stamps { return Some(*digest); }
        }
        let digests = self.verified_digests(&Self::modelset_role(binding), &canonical,
            stamps.iter().cloned().map(|s| s.map(strong_stamp)).collect())?;
        if digests.len() != 1 { return None; }
        let digest = digests[0]?;
        self.modelset_digests.lock().unwrap_or_else(|p| p.into_inner()).insert(cache_key, (stamps, digest));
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

    #[cfg(test)]
    pub fn modelset_digest_cached(&self, models_dir: &Path) -> Option<[u8; 32]> {
        self.modelset_digest_cached_for_scope(models_dir, pm_ai::analyzer::AnalysisScope::Full)
    }

    pub fn modelset_digest_cached_for_scope(
        &self,
        models_dir: &Path,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Option<[u8; 32]> {
        let key_path = fs::canonicalize(models_dir).unwrap_or_else(|_| models_dir.to_path_buf());
        let stamps = pm_ai::analysis_cache::modelset_file_stamps_for_scope(&key_path, scope)?;
        let binding = crate::ModelCatalogSnapshot::capture().ok()?.fingerprint(scope);
        let cache_key = (key_path.clone(), scope, binding);
        if let Some((cached_stamps, digest)) = self
            .modelset_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&cache_key)
        {
            if cached_stamps == &stamps {
                return Some(*digest);
            }
        }
        if let Some(digest) = self.modelset_digest_verified_for_scope(&key_path, scope) {
            return Some(digest);
        }
        if scope == pm_ai::analyzer::AnalysisScope::Base {
            validate_base_models(&key_path).ok()?;
        }
        let (digest, file_hashes) =
            pm_ai::analysis_cache::modelset_key_with_file_hashes_for_scope(&key_path, scope)?;
        if pm_ai::analysis_cache::modelset_file_stamps_for_scope(&key_path, scope)? != stamps {
            return None;
        }
        // Seed per-file model digests from the single verified pass so SharedAnalysisModels::with_model
        // does not re-hash multi-hundred-MB ONNX weights.
        {
            let mut mguard = self.model_digests.lock().unwrap_or_else(|p| p.into_inner());
            if mguard.len() >= 256 {
                mguard.clear();
            }
            for (model_path, model_stat, model_sha) in file_hashes {
                if external_weights_candidate(&model_path).is_none() {
                    self.persist_verified_digests(
                        "model",
                        &model_path,
                        vec![Some(strong_stamp(model_stat.clone())), None],
                        vec![Some(model_sha), None],
                    );
                    mguard.insert(model_path, (model_stat, None, model_sha, None));
                }
            }
        }
        let mut guard = self
            .modelset_digests
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 64 {
            guard.clear();
        }
        self.persist_verified_digests(&Self::modelset_role(binding), &key_path,
            stamps.iter().cloned().map(|s| s.map(strong_stamp)).collect(), vec![Some(digest)]);
        guard.insert(cache_key, (stamps, digest));
        Some(digest)
    }

    pub fn analysis_cache_key_cached(
        &self,
        path: &Path,
        photo_sha: [u8; 32],
        models_dir: &Path,
    ) -> Option<pm_ai::analysis_cache::AnalysisCacheKey> {
        self.analysis_cache_key_cached_for_scope(
            path,
            photo_sha,
            models_dir,
            pm_ai::analyzer::AnalysisScope::Full,
        )
    }

    pub fn analysis_cache_key_cached_for_scope(
        &self,
        path: &Path,
        photo_sha: [u8; 32],
        models_dir: &Path,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Option<pm_ai::analysis_cache::AnalysisCacheKey> {
        let modelset = self.modelset_digest_cached_for_scope(models_dir, scope)?;
        pm_ai::analysis_cache::AnalysisCacheKey::from_digests_with_scope(
            path, photo_sha, modelset, scope,
        )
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

    /// Return the JPEG and whether it is available in the persistent store.
    fn thumbnail_for_source(
        &self,
        path: &Path,
        known_sha256: Option<[u8; 32]>,
        max_edge: u32,
        stop: impl Fn() -> bool,
    ) -> Result<(Vec<u8>, bool)> {
        const MAX_BYTES: u64 = 16 * 1024 * 1024;
        anyhow::ensure!(!stop(), "thumbnail cancelled");
        let Some(store) = &self.store else {
            return Ok((pm_engine::thumbnail(path, max_edge)?, false));
        };
        let source_sha256 = match known_sha256 {
            Some(sha) => sha,
            None => self.source_sha256(path)?,
        };
        let key_hex: String = source_sha256.iter().map(|b| format!("{b:02x}")).collect();
        let route = pm_engine::source_decoder_route(path);
        let blob_key = format!("thumb-v2-{route}-{key_hex}-{max_edge}");
        let manifest = serde_json::to_vec(&serde_json::json!({
            "role": "ThumbnailJpeg",
            "source_sha256": key_hex,
            "decoder_route": route,
            "decoder_revision": pm_engine::decode::SOURCE_DECODER_REVISION,
            "max_edge": max_edge,
        }))?;
        let valid_jpeg = |bytes: &[u8]| {
            image::ImageReader::with_format(std::io::Cursor::new(bytes), image::ImageFormat::Jpeg)
                .into_dimensions()
                .is_ok_and(|(w, h)| w > 0 && h > 0 && w.max(h) <= max_edge)
        };
        if let Ok(Some(blob)) = store.get_blob(&blob_key, MAX_BYTES) {
            if blob.manifest_bytes == manifest && valid_jpeg(&blob.payload) {
                return Ok((blob.payload, true));
            }
        }
        anyhow::ensure!(!stop(), "thumbnail cancelled");
        let stat = stat_file(path)?;
        let jpeg = pm_engine::thumbnail(path, max_edge)?;
        anyhow::ensure!(!stop(), "thumbnail cancelled");
        anyhow::ensure!(
            pm_cache::source_token::verified_file_sha256(path, &stat)? == source_sha256,
            "source changed during thumbnail generation"
        );
        anyhow::ensure!(valid_jpeg(&jpeg), "invalid thumbnail JPEG");
        let stored = jpeg.len() as u64 <= MAX_BYTES
            && store.put_blob_with_check(PutBlobRequest {
                blob_key: &blob_key,
                partition: CachePartition::OriginalPyramidAndThumbs,
                manifest_bytes: &manifest,
                payload: &jpeg,
                pin_level: PinLevel::SoftProject,
                epoch: 1,
            }, &|| {
                anyhow::ensure!(!stop(), "thumbnail cancelled");
                Ok(())
            }).is_ok();
        Ok((jpeg, stored))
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
    /// Warm the same thumbnail and Base analysis used by desktop editing. A cache hit
    /// must match the current source and model digests, not just a project progress row.
    pub fn prepare_local_photo(&self, path: &Path, edge: u32, cancel: &crate::CancellationToken) -> Result<bool> {
        let stamp = cancel.capture();
        let _lease = cancel.enter(Some(stamp.clone()))?;
        self.hub.store().context("项目缓存目录不可用")?;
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
        let job = crate::PreparedAnalysisJob::background(self, path, &entry, cancel, stamp.clone(), catalog)?;
        let outcome = crate::Session::run_prepared_analysis(job)?;
        cancel.check_stamp(&stamp)?;
        outcome.persist_required()?;
        cancel.check_stamp(&stamp)?;
        anyhow::ensure!(stat_file(path)? == source_stat, "准备期间原片已变化，请重试");
        Ok(outcome.from_cache)
    }

    pub fn read_thumbnail_cached(&self, path: &Path, max_edge: u32) -> Result<Vec<u8>> {
        self.hub
            .thumbnail_for_source(path, None, max_edge.max(64), || false)
            .map(|(jpeg, _)| jpeg)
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

        let Some(store) = self.hub.store() else { return Ok(None); };
        let body_active = crate::masks::liquify_params_from_adjust(&recipe.params).body_active();
        let source = || {
            let source_sha256 = self.hub.source_sha256(path)?;
            let scopes: &[pm_ai::analyzer::AnalysisScope] = if body_active {
                &[pm_ai::analyzer::AnalysisScope::Full]
            } else {
                &[
                    pm_ai::analyzer::AnalysisScope::Full,
                    pm_ai::analyzer::AnalysisScope::Base,
                ]
            };
            let analysis = self.config.models_dir.as_ref().and_then(|models| {
                for &scope in scopes {
                    let Some(modelset) = self.hub.modelset_digest_verified_for_scope(models, scope)
                    else {
                        continue;
                    };
                    let Some(key) = pm_ai::analysis_cache::AnalysisCacheKey::from_digests_with_scope(
                        path,
                        source_sha256,
                        modelset,
                        scope,
                    ) else {
                        continue;
                    };
                    let blob_key = pm_ai::analysis_cache::store_blob_key(&key);
                    if let Some(hit) = self
                        .hub
                        .cached_analysis_component_digest(&blob_key, source_sha256)
                    {
                        return Some(hit);
                    }
                    let Some(analysis) =
                        pm_ai::analysis_cache::read_from_store(store, &key).or_else(|| {
                            self.config
                                .cache_dir
                                .as_ref()
                                .and_then(|d| pm_ai::analysis_cache::read_in(&key, d))
                        })
                    else {
                        continue;
                    };
                    let digest = compute_analysis_component_digest(&analysis);
                    self.hub
                        .cache_analysis_component_digest(blob_key, source_sha256, digest);
                    return Some(digest);
                }
                None
            });
            Ok((source_sha256, analysis))
        };
        let Some(id) = EffectPyramidIdentity::resolve(
            &self.hub, &self.config, recipe, target_epoch, custom_mask_digest, has_auxiliary_state, source,
        )? else { return Ok(None); };
        load_best_effect_pyramid_level(store, &id, requested_edge)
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

    pub fn prepare_single_photo(
        &self,
        path: &Path,
        include_analysis: bool,
        project_epoch: i64,
        target_epoch: i64,
    ) -> Result<()> {
        let entry = self.hub.decode_source(path, DecodePriority::WindowNeighbor)?;
        let source_sha = entry.source_sha256;
        let (_, thumb_ready) = self.hub.thumbnail_for_source(path, Some(source_sha), 256, || false)?;
        let mut analysis_ready = false;
        if include_analysis {
            use pm_ai::portrait_trace as trace;
            let _trace = trace::enter(trace::start(Some(source_sha)));
            trace::event("background_prepare", || serde_json::json!({"project_epoch":project_epoch, "target_epoch":target_epoch}));
            if let Some(models) = &self.config.models_dir {
                if let Some(key) = self.hub.analysis_cache_key_cached(path, source_sha, models) {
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
                    trace::event("analysis_cache", || serde_json::json!({"from_cache":cached.is_some()}));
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
                        let (fresh, _, _) = provider.analyze(&entry.image)?;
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
            "thumbReady": thumb_ready,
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
