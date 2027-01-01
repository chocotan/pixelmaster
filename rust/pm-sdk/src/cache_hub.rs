//! Unified Session cache coordinator owning `pm_cache::{CacheStore, SpoolBudget}`,
//! `RawDecodeCoordinator`, `RamLruBudgets`, `GlobalGpuBudgetCoordinator`,
//! verified source identities, `FileStamp` metadata digests for ONNX models, and byte SHA-256
//! digests for `.dcp` profiles.

mod analysis_digest;
mod device;
mod file_identity;
mod model_digest;
mod preparation;
mod thumbnail;

pub(crate) use analysis_digest::compute_analysis_component_digest;
pub(crate) use model_digest::{external_weights_candidate, validate_base_models};
pub(crate) use pm_ai::analysis_cache::has_usable_masks;

use analysis_digest::LiveAnalysisDigest;
use device::{GpuBinding, Renderer};
use file_identity::StrongStamp;
use pm_cache::{CacheStore, FileStamp, RamLruBudgets, SourceFileStat, SpoolBudget};
#[cfg(test)]
use pm_cache::{CachePartition, PinLevel, PutBlobRequest};
use pm_engine::raw_decode_cache::RawDecodeCoordinator;
use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
#[cfg(test)]
use std::time::SystemTime;

pub(crate) fn system_total_ram_bytes() -> u64 {
    #[cfg(any(target_os = "linux", windows))]
    if let Some(bytes) = pm_render_contract::memory::total_ram() {
        return bytes as u64;
    }
    #[cfg(target_os = "macos")]
    if let Some(bytes) = crate::runtime::gpu_budget::macos_physical_ram_bytes() {
        return bytes;
    }
    // Conservative 8 GiB fallback if host memory info cannot be queried.
    8 * 1024 * 1024 * 1024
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

pub(crate) struct SessionCacheHub {
    cache_root: Option<PathBuf>,
    store: Option<Arc<CacheStore>>,
    sparse_persistence: Option<crate::retouch::SparseDeltaPersistence>,
    spool_budget: Arc<SpoolBudget>,
    raw_coordinator: Option<Arc<RawDecodeCoordinator>>,
    pub(crate) decoded_cache: Mutex<crate::DecodedLruCache>,
    ram_budgets: RamLruBudgets,
    gpu: Mutex<GpuBinding>,
    pending_renderer: Mutex<Option<Renderer>>,
    model_digests: Mutex<HashMap<PathBuf, (FileStamp, Option<FileStamp>, [u8; 32], Option<[u8; 32]>)>>,
    fast_model_digests: Mutex<HashMap<PathBuf, (StrongStamp, Option<StrongStamp>, [u8; 32], Option<[u8; 32]>)>>,
    modelset_digests: Mutex<HashMap<(PathBuf, pm_ai::analyzer::AnalysisScope, [u8; 32]), (Vec<Option<FileStamp>>, [u8; 32])>>,
    dcp_digests: Mutex<HashMap<PathBuf, (SourceFileStat, [u8; 32])>>,
    analysis_component_digests: Mutex<HashMap<String, (SourceFileStat, [u8; 32])>>,
    live_analysis_digest: Mutex<pm_cache::WeakOwnerCache<pm_ai::analyzer::PhotoAnalysis, LiveAnalysisDigest>>,
    request_cache_timings: Mutex<RequestCacheTimings>,
    retouch_preprocess: Arc<crate::retouch::model_pool::RetouchPreprocessCache>,
}

impl SessionCacheHub {
    pub fn new(cache_dir: Option<&Path>) -> Self {
        let spool_budget = SpoolBudget::global();
        let (cache_root, store, spool_dir) = if let Some(dir) = cache_dir {
            let store_root = dir.join("pm-cache");
            let spool_dir = store_root.join("spools");
            let opened = CacheStore::open(&store_root)
                .inspect_err(|e| eprintln!("[pm-sdk] cache {}: {e:#}", store_root.display()))
                .ok()
                .map(Arc::new);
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

        Self::with_storage(cache_root, store, raw_coordinator)
    }

    fn with_storage(
        cache_root: Option<PathBuf>,
        store: Option<Arc<CacheStore>>,
        raw_coordinator: Option<Arc<RawDecodeCoordinator>>,
    ) -> Self {
        let ram_budgets = RamLruBudgets::for_total_ram_bytes(system_total_ram_bytes());
        let gpu = Mutex::new(Self::unbound_gpu(cache_root.as_deref()));
        let sparse_persistence = store.as_ref().and_then(|store| {
            crate::retouch::SparseDeltaPersistence::new(Arc::clone(store))
                .map_err(|error| eprintln!("[pm-sdk] requestCache: {error:#}"))
                .ok()
        });
        Self {
            cache_root,
            store,
            sparse_persistence,
            spool_budget: SpoolBudget::global(),
            raw_coordinator,
            decoded_cache: Mutex::new(crate::DecodedLruCache::new(ram_budgets.decode_lru_bytes)),
            ram_budgets,
            gpu,
            pending_renderer: Mutex::new(None),
            model_digests: Mutex::new(HashMap::new()),
            fast_model_digests: Mutex::new(HashMap::new()),
            modelset_digests: Mutex::new(HashMap::new()),
            dcp_digests: Mutex::new(HashMap::new()),
            analysis_component_digests: Mutex::new(HashMap::new()),
            live_analysis_digest: Mutex::new(pm_cache::WeakOwnerCache::new(4)),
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
    #[cfg(test)]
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

    #[cfg(test)]
    pub(crate) fn modelset_digest_verified(&self, path: &Path) -> Option<[u8; 32]> {
        self.modelset_digest_verified_for_scope(path, pm_ai::analyzer::AnalysisScope::Full)
    }

    #[cfg(test)]
    pub fn modelset_digest_cached(&self, models_dir: &Path) -> Option<[u8; 32]> {
        self.modelset_digest_cached_for_scope(models_dir, pm_ai::analyzer::AnalysisScope::Full)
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
}

#[derive(Clone)]
pub struct BackgroundCacheHandle {
    pub(crate) hub: Arc<SessionCacheHub>,
    pub(crate) config: crate::SdkConfig,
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
            hat_mask: None,
            fine_masks: Default::default(),
            retouch_patches: Vec::new(),
            slot_faces: [-1; 4],
            person_previews: std::array::from_fn(|_| None),
            face_smooth_flows: Vec::new(),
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
        assert_ne!(first.0, [0; 32]);
        assert!(first.1.is_some_and(|d| d != [0; 32]));
        assert_ne!(Some(first.0), first.1);
        assert_eq!(hub.model_digests(&model).unwrap(), first);
        fs::write(&external, b"weights-b").unwrap();
        fs::File::options().write(true).open(&external).unwrap()
            .set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1)).unwrap();
        let changed_external = hub.model_digests(&model).unwrap();
        assert_eq!(changed_external.0, first.0);
        assert_ne!(changed_external.1, first.1);
        assert!(changed_external.1.is_some_and(|d| d != [0; 32]));
        #[cfg(unix)]
        {
            let modified = fs::metadata(&external).unwrap().modified().unwrap();
            fs::write(&external, b"weights-c").unwrap();
            fs::File::options().write(true).open(&external).unwrap().set_modified(modified).unwrap();
            let restored_mtime = hub.model_digests(&model).unwrap();
            assert_eq!(restored_mtime.0, first.0);
            assert_ne!(
                restored_mtime.1,
                changed_external.1,
                "ctime detects same-length edits even when mtime is restored"
            );
            assert!(restored_mtime.1.is_some_and(|d| d != [0; 32]));
        }
        let external_before_model_change = hub.model_digests(&model).unwrap().1;
        fs::write(&model, b"model-b").unwrap();
        fs::File::options().write(true).open(&model).unwrap()
            .set_modified(SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(2)).unwrap();
        let changed_model = hub.model_digests(&model).unwrap();
        assert_ne!(changed_model.0, first.0);
        assert_ne!(changed_model.0, [0; 32]);
        assert_eq!(changed_model.1, external_before_model_change);
        fs::remove_file(&external).unwrap();
        assert_eq!(hub.model_digests(&model).unwrap(), (changed_model.0, None));
        fs::write(&external, b"weights-new").unwrap();
        let recreated = hub.model_digests(&model).unwrap();
        assert_eq!(recreated.0, changed_model.0);
        assert!(recreated.1.is_some_and(|d| d != [0; 32]));
        assert_ne!(recreated.1, external_before_model_change);
        assert_eq!(hub.model_digests(&model).unwrap(), recreated);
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
