//! Process-wide photo generations and Base materials. Delivery credentials stay local.
use super::*;
use crate::execution::{
    analysis_resident_bytes, AnalysisMaterial, ArtifactKey, ArtifactRequest, CacheAccess,
    CacheManager, CoordinateSpace, MaterialContract, MaterialError, MaterialFormat, MaterialKind,
    MaterialQuality, ProducedMaterial, ProductionContext, RequestCancellation, RequiredLocation,
};
use crate::session_state::{AnalysisRevision, AnalysisVersion};
use anyhow::ensure;
use std::sync::{Mutex, OnceLock};

type Revisions = HashMap<(Option<PathBuf>, [u8; 32]), Arc<AnalysisRevision>>;
static ACTIVE: OnceLock<Mutex<Revisions>> = OnceLock::new();

// Snapshot before queueing, without opening models or configuring ORT.
pub(super) fn revision(
    root: &Option<PathBuf>,
    store: Option<&pm_cache::CacheStore>,
    source: [u8; 32],
    force: bool,
) -> Result<(Arc<AnalysisRevision>, u64)> {
    let mut active = ACTIVE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // A store-backed revision can be reloaded after the last subscriber leaves.
    active.retain(|(dir, _), r| {
        Arc::strong_count(r) > 1
            || (r.current.load(Ordering::Acquire) != 0 && (store.is_none() || dir != root))
    });
    let revision = active.entry((root.clone(), source)).or_default().clone();
    drop(active);
    if let Some(store) = store {
        let (current, issued) = store.analysis_revision(&source, force)?;
        revision.issued.fetch_max(issued, Ordering::AcqRel);
        revision.current.fetch_max(current, Ordering::AcqRel);
        if force {
            return Ok((revision, issued));
        }
    }
    let generation = if force {
        // A cancelled material may outlive its revision in the process-wide RAM cache.
        static NEXT: AtomicU64 = AtomicU64::new(1 << 63);
        let issued = NEXT.fetch_add(1, Ordering::Relaxed);
        revision.issued.fetch_max(issued, Ordering::AcqRel);
        issued
    } else {
        revision.current.load(Ordering::Acquire)
    };
    Ok((revision, generation))
}

impl BackgroundCacheHandle {
    /// Probe a committed result without decoding a photo or loading an inference session.
    pub(crate) fn verified_analysis_key(
        &self,
        path: &Path,
        source: [u8; 32],
        scope: AnalysisScope,
        generation: u64,
    ) -> Option<AnalysisCacheKey> {
        let models = self.config.models_dir.as_deref()?;
        let catalog = ModelCatalogSnapshot::capture().ok()?;
        catalog.validate_analysis(scope).ok()?;
        let legacy = legacy_inventory(self.config.backend, models, scope);
        let _guard = (!legacy).then(|| catalog.enter());
        let model_id = self.hub.modelset_digest_verified_for_scope(models, scope)?;
        self.hub.ensure_analysis_device(&self.config).ok()?;
        let (device, device_generation) = runtime_device(self.config.backend, &self.hub);
        let runtime = (!legacy)
            .then(|| runtime_contract(path, &device, &self.hub, self.config.ort_library.as_deref()))
            .transpose()
            .ok()?;
        let id = persistent_id(scope, model_id, runtime, device_generation, generation);
        AnalysisCacheKey::from_digests_with_scope(path, source, id, scope)
    }

    pub fn analysis_revisions(&self) -> Result<AnalysisRevisions> {
        let root = self.config.cache_dir.clone();
        let active = if let Some(store) = self.hub.store() {
            store.active_analysis_revisions()?
        } else {
            ACTIVE
                .get_or_init(Default::default)
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .filter(|((dir, _), _)| dir == &root)
                .map(|((_, sha), r)| (*sha, r.current.load(Ordering::Acquire)))
                .collect()
        };
        Ok(AnalysisRevisions { root, active })
    }
}

impl Session {
    /// Bind only the current export document. The next source open clears this pin.
    pub fn pin_export_analysis(&mut self, revisions: &AnalysisRevisions) -> Result<()> {
        ensure!(
            self.config.pipeline_cache_slot == Some(PipelineCacheSlotKind::Worker)
                && revisions.root == self.config.cache_dir
                && self.doc.analysis.is_none(),
            "expected a freshly opened export source and matching cache root"
        );
        let source = self.doc.source_sha256.context("missing export source")?;
        let generation = revisions.active.get(&source).copied().unwrap_or_default();
        self.doc.export_generation = Some(generation);
        if std::env::var_os("PM_DESKTOP_TRACE").is_some() {
            eprintln!("[export] pin analysis generation={generation}");
        }
        Ok(())
    }
}

impl AnalysisRevision {
    fn valid(&self, generation: u64, refresh: bool, pinned: bool) -> bool {
        pinned
            || self.current.load(Ordering::Acquire) == generation
            || (refresh && self.issued.load(Ordering::Acquire) == generation)
    }
}

fn runtime_device(backend: Backend, hub: &cache_hub::SessionCacheHub) -> (String, u64) {
    let gpu = hub.gpu_coordinator();
    let device = if backend == Backend::Cpu || pm_ai::session::pm_ai_cpu_enabled() {
        "cpu".into()
    } else {
        gpu.device_key().canonical_uuid_or_key()
    };
    (device, gpu.device_generation())
}

fn runtime_contract(
    path: &Path,
    device: &str,
    hub: &cache_hub::SessionCacheHub,
    library: Option<&Path>,
) -> Result<[u8; 32]> {
    let decoder = super::super::materials::decoder_identity(path);
    let cpu = device == "cpu";
    let runtime = pm_ai::session::probe_ort_fingerprint(library)?;
    let mut cpu_only = cpu;
    #[cfg(all(target_os = "linux", feature = "wgpu-backend"))]
    if !cpu {
        let renderer = hub
            .renderer_identity()
            .context("missing analysis renderer")?;
        cpu_only = pm_ai::session::probe_render_device(&renderer)?.is_none();
    }
    #[cfg(not(all(target_os = "linux", feature = "wgpu-backend")))]
    let _ = hub;
    let policy = format!(
        "{:?}:{:?}:{}",
        AnalysisModelKind::Scrfd.providers(cpu_only),
        AnalysisModelKind::FaceParser.cuda_policy(),
        AnalysisModelKind::Scrfd.intra_threads("cpu")
    );
    let contract = ArtifactKey::new(
        "base/runtime",
        if cpu { 1 } else { 2 },
        &[
            &decoder,
            runtime.as_bytes(),
            device.as_bytes(),
            policy.as_bytes(),
            pm_ai::analyzer::MODEL_REVISION.as_bytes(),
        ],
    );
    Ok(contract.0)
}

fn legacy_inventory(backend: Backend, models: &Path, scope: AnalysisScope) -> bool {
    backend == Backend::Cpu
        && scope == AnalysisScope::Full
        && analysis_cache::modelset_file_stamps_for_scope(models, scope)
            .is_some_and(|files| files.iter().all(Option::is_none))
}

fn persistent_id(
    scope: AnalysisScope,
    model_id: [u8; 32],
    runtime: Option<[u8; 32]>,
    device_generation: u64,
    generation: u64,
) -> [u8; 32] {
    let id = match runtime {
        None => model_id, // Legacy CPU inventory only.
        Some(runtime) if scope == AnalysisScope::Base => {
            ArtifactKey::new("base/persistent", 1, &[&model_id, &runtime]).0
        }
        Some(runtime) => {
            ArtifactKey::new(
                "full/persistent",
                1,
                &[&model_id, &runtime, &device_generation.to_le_bytes()],
            )
            .0
        }
    };
    if generation == 0 {
        id
    } else {
        ArtifactKey::new("analysis/refreshed", 1, &[&id, &generation.to_le_bytes()]).0
    }
}

impl AnalysisVersion {
    pub(in crate::session) fn observe_committed(
        &self,
        store: Option<&pm_cache::CacheStore>,
        source: [u8; 32],
    ) -> Result<()> {
        if !self.pinned {
            if let Some(store) = store {
                let (active, issued) = store.analysis_revision(&source, false)?;
                self.revision.current.fetch_max(active, Ordering::AcqRel);
                self.revision.issued.fetch_max(issued, Ordering::AcqRel);
            }
        }
        Ok(())
    }

    pub(super) fn current(&self) -> bool {
        self.revision
            .valid(self.generation, self.refresh, self.pinned)
    }

    fn same_device(&self, backend: Backend, hub: &cache_hub::SessionCacheHub) -> bool {
        let (device, generation) = runtime_device(backend, hub);
        self.device == device && self.device_generation == generation
    }

    pub(super) fn matches(
        &self,
        path: &Path,
        backend: Backend,
        hub: &cache_hub::SessionCacheHub,
    ) -> bool {
        self.current()
            && self.same_device(backend, hub)
            && (self.legacy
                || runtime_contract(path, &self.device, hub, self.ort_library.as_deref())
                    .is_ok_and(|runtime| runtime == self.runtime))
    }
}

impl Session {
    pub(in crate::session) fn analysis_satisfies(&self, required: AnalysisScope) -> bool {
        let Some(analysis) = &self.doc.analysis else {
            return false;
        };
        let scope = self.doc.analysis_scope.unwrap_or(AnalysisScope::Full);
        if !scope.satisfies(required) {
            return false;
        }
        let Some(version) = &self.doc.analysis_version else {
            return self.config.models_dir.is_none() && self.doc.analysis_scope.is_none();
        };
        let (Some(source), Some(contract)) = (self.doc.source_sha256, &self.doc.analysis_contract)
        else {
            return false;
        };
        (required != AnalysisScope::Base
            || (version.usable_masks
                && !version.legacy
                && (scope == required || !version.transient)))
            && self.config.models_dir.as_ref() == Some(&version.models)
            && self.config.ort_library == version.ort_library
            && version.current()
            && version.same_device(self.config.backend, &self.cache_hub)
            && ModelCatalogSnapshot::capture().is_ok_and(|c| {
                c.validate_analysis(scope).is_ok() && c.fingerprint(scope) == version.catalog
            })
            && contract.bind(source, analysis.clone()).is_ok()
    }
}

#[derive(Clone)]
pub(crate) struct Publication {
    pub(super) document_epoch: u64,
    pub(super) version: AnalysisVersion,
    pub(super) model_id: [u8; 32],
    key: AnalysisCacheKey,
    needs_masks: bool,
    catalog: Option<ModelCatalogSnapshot>,
    backend: Backend,
    hub: Arc<cache_hub::SessionCacheHub>,
    pub(super) interest: Option<(CancellationToken, OperationStamp)>,
}

impl Publication {
    // Store blobs are content-addressed, loose files additionally depend on the photo path.
    fn persistence_id(&self, store: bool, path: &Path) -> [u8; 32] {
        let id = self.key.modelset_digest();
        if store {
            id
        } else {
            ArtifactKey::new(
                "analysis/file",
                1,
                &[&id, path.as_os_str().as_encoded_bytes()],
            )
            .0
        }
    }

    pub(super) fn read(&self, job: &PreparedAnalysisJob) -> Option<PhotoAnalysis> {
        let v = &self.version;
        if job.force || !v.current() || (job.cache_store.is_none() && !v.legacy) {
            return None;
        }
        let stored = job
            .cache_store
            .as_deref()
            .and_then(|store| analysis_cache::read_from_store(store, &self.key));
        let from_store = stored.is_some();
        let analysis = stored.or_else(|| {
            if v.generation != 0 && job.cache_store.is_some() {
                return None;
            }
            job.cache_dir
                .as_ref()
                .and_then(|dir| analysis_cache::read_in(&self.key, dir))
        })?;
        if analysis.source_width != job.decoded.width
            || analysis.source_height != job.decoded.height
            || analysis.context.model != pm_ai::analyzer::MODEL_REVISION
            || (self.needs_masks && (v.legacy || !cache_hub::has_usable_masks(&analysis)))
        {
            return None;
        }
        if !v.legacy {
            let mut persisted = v
                .revision
                .persisted
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if !v.current() {
                return None;
            }
            persisted.insert(self.persistence_id(from_store, &job.path));
        }
        v.current().then_some(analysis)
    }

    fn validate_inputs(&self, outcome: &PreparedAnalysisOutcome) -> Result<()> {
        let _guard = self.catalog.as_ref().map(ModelCatalogSnapshot::enter);
        ensure!(
            self.version.matches(&outcome.path, self.backend, &self.hub)
                && source_stamp(&outcome.path)? == outcome.version.stamp
                && self.hub.source_sha256(&outcome.path)? == outcome.version.sha256
                && self
                    .hub
                    .modelset_digest_verified_for_scope(&self.version.models, outcome.scope)
                    == Some(self.model_id),
            "source, runtime or models changed before analysis publication"
        );
        Ok(())
    }

    pub(super) fn validate(&self, outcome: &PreparedAnalysisOutcome) -> Result<()> {
        if let Some((token, stamp)) = &self.interest {
            token.check_stamp(stamp)?;
        }
        self.version
            .observe_committed(outcome.cache_store.as_deref(), outcome.version.sha256)?;
        ensure!(
            self.version.current(),
            "analysis superseded by re-identification"
        );
        self.validate_inputs(outcome)
    }

    pub(super) fn persist(&self, outcome: &PreparedAnalysisOutcome, required: bool) -> Result<()> {
        let mut persisted = self
            .version
            .revision
            .persisted
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.version
            .observe_committed(outcome.cache_store.as_deref(), outcome.version.sha256)?;
        if self.version.generation != self.version.revision.current.load(Ordering::Acquire)
            || self.version.transient
        {
            ensure!(
                !required,
                "analysis superseded or used a fallback provider; retry preparation"
            );
            return Ok(());
        }
        let id = self.persistence_id(outcome.cache_store.is_some(), &outcome.path);
        let known = persisted.contains(&id)
            || (self.version.legacy && outcome.scope == AnalysisScope::Full && outcome.from_cache);
        if known && !required {
            return Ok(());
        }
        self.validate_inputs(outcome)?;
        if let Some(store) = &outcome.cache_store {
            // A lease alone proves neither integrity nor that the photo can be restored.
            let restorable = || {
                analysis_cache::read_from_store(store, &self.key).is_some_and(|saved| {
                    saved.source_width == outcome.analysis.source_width
                        && saved.source_height == outcome.analysis.source_height
                        && (!self.needs_masks || cache_hub::has_usable_masks(&saved))
                })
            };
            // The RAM cache can outlive the revision's in-process persistence hint.
            // Check the committed blob before reserving more disk for project preparation.
            if !restorable() {
                analysis_cache::publish_to_store(
                    store,
                    &self.key,
                    &outcome.analysis,
                    pm_cache::PinLevel::SoftProject,
                    self.version.generation,
                )?;
                ensure!(!required || restorable(), "项目缓存无法恢复，请重试");
            }
            if required {
                ensure!(
                    store.analysis_revision(&outcome.version.sha256, false)?.0
                        == self.version.generation,
                    "analysis superseded during preparation"
                );
            }
            persisted.insert(id);
        } else if required {
            bail!("项目缓存目录不可用");
        } else if let Some(root) = outcome.cache_dir.as_ref().filter(|_| self.version.legacy) {
            let file = analysis_cache::cache_file_in(&self.key, root);
            let previous = pm_cache::stat_file(&file).ok();
            analysis_cache::write_in(&self.key, &outcome.analysis, root);
            // write_in is best effort; only authorize reads after an actual replacement.
            if pm_cache::stat_file(&file).is_ok_and(|stat| Some(stat) != previous) {
                persisted.insert(id);
            }
        }
        Ok(())
    }
}

impl PreparedAnalysisJob {
    pub fn with_interest(mut self, token: CancellationToken) -> Self {
        self.interest = Some((token.clone(), token.capture()));
        self
    }

    pub(super) fn check(&self) -> Result<()> {
        self.cancel.check_stamp(&self.stamp_token)?;
        ensure!(
            self.revision
                .0
                .valid(self.revision.1, self.force, self.pinned),
            "analysis superseded by re-identification"
        );
        if let Some((token, stamp)) = &self.interest {
            token.check_stamp(stamp)?;
        }
        Ok(())
    }

    pub(crate) fn background(
        handle: &BackgroundCacheHandle,
        path: &Path,
        entry: &pm_engine::raw_decode_cache::DecodedWithMeta,
        cancel: &CancellationToken,
        stamp_token: OperationStamp,
        catalog: ModelCatalogSnapshot,
        scope: AnalysisScope,
    ) -> Result<Self> {
        catalog.validate_analysis(scope)?;
        handle.hub.ensure_analysis_device(&handle.config)?;
        Ok(Self {
            trace: trace::start(Some(entry.source_sha256)),
            catalog,
            revision: revision(
                &handle.config.cache_dir,
                handle.hub.store().map(Arc::as_ref),
                entry.source_sha256,
                false,
            )?,
            pinned: false,
            document_epoch: 0,
            interest: None,
            priority: GpuPriority::BackgroundPrep,
            path: path.to_owned(),
            version: SourceVersion {
                stamp: source_stamp(path)?,
                sha256: entry.source_sha256,
            },
            models: handle.config.models()?.to_owned(),
            cache_dir: handle.config.cache_dir.clone(),
            cache_store: handle.hub.store().cloned(),
            cache_hub: handle.hub.clone(),
            backend: handle.config.backend,
            ort_library: handle.config.ort_library.clone(),
            decoded: entry.image.clone(),
            force: false,
            scope,
            body_demand: BodyShapingDemand::default(),
            base_analysis: None,
            cancel: cancel.clone(),
            stamp_token,
        })
    }

    pub(super) fn publication(&self, scope: AnalysisScope) -> Result<Publication> {
        self.catalog.validate_analysis(scope)?;
        // Standalone CPU inventories can read a legacy Full without selecting an ORT library.
        let legacy = self.scope == scope && legacy_inventory(self.backend, &self.models, scope);
        let catalog = (!legacy).then(|| self.catalog.clone());
        let _guard = catalog.as_ref().map(ModelCatalogSnapshot::enter);
        // Don't hash body weights just to probe a possible Full hit for Base.
        let model_id = if self.scope == AnalysisScope::Base && scope == AnalysisScope::Full {
            self.cache_hub
                .modelset_digest_verified_for_scope(&self.models, scope)
        } else {
            self.cache_hub
                .modelset_digest_cached_for_scope(&self.models, scope)
        }
        .context("无法验证识别模型版本")?;
        let (device, device_generation) = runtime_device(self.backend, &self.cache_hub);
        let runtime = runtime_contract(
            &self.path,
            &device,
            &self.cache_hub,
            if legacy {
                None
            } else {
                self.ort_library.as_deref()
            },
        )?;
        let disk_id = persistent_id(
            scope,
            model_id,
            (!legacy).then_some(runtime),
            device_generation,
            self.revision.1,
        );
        let key = AnalysisCacheKey::from_digests_with_scope(
            &self.path,
            self.version.sha256,
            disk_id,
            scope,
        )
        .context("source metadata unavailable for analysis cache")?;
        Ok(Publication {
            key,
            needs_masks: self.scope == AnalysisScope::Base || scope == AnalysisScope::Base,
            model_id,
            document_epoch: self.document_epoch,
            catalog,
            backend: self.backend,
            hub: self.cache_hub.clone(),
            interest: self.interest.clone(),
            version: AnalysisVersion {
                revision: self.revision.0.clone(),
                generation: self.revision.1,
                pinned: self.pinned,
                refresh: self.force,
                runtime,
                device,
                device_generation,
                catalog: self.catalog.fingerprint(scope),
                models: self.models.clone(),
                ort_library: self.ort_library.clone(),
                usable_masks: false,
                transient: false,
                legacy,
            },
        })
    }

    pub(in crate::session) fn cached_outcome(
        &self,
        scope: AnalysisScope,
    ) -> Result<Option<PreparedAnalysisOutcome>> {
        if self.force || (self.cache_store.is_none() && self.cache_dir.is_none()) {
            return Ok(None);
        }
        let Ok(publication) = self.publication(scope) else {
            return Ok(None);
        };
        let Some(analysis) = publication.read(self) else {
            return Ok(None);
        };
        self.outcome(publication, Arc::new(analysis), true, false)
            .map(Some)
    }

    pub(super) fn outcome(
        &self,
        mut publication: Publication,
        analysis: Arc<PhotoAnalysis>,
        from_cache: bool,
        transient: bool,
    ) -> Result<PreparedAnalysisOutcome> {
        self.check()?;
        publication.version.transient = transient;
        publication.version.usable_masks = cache_hub::has_usable_masks(&analysis);
        self.cache_hub.analysis_component_digest_cached(&analysis);
        pm_ai::warp::prewarm_semantic_guard(&analysis, None, 768);
        let analysis_payload_key = crate::snapshot::analysis_payload_key_for_handle(&analysis);
        self.check()?;
        let result = PreparedAnalysisOutcome {
            path: self.path.clone(),
            version: self.version,
            stamp_token: self.stamp_token.clone(),
            modelset_digest: Some(publication.model_id),
            scope: publication.key.scope(),
            key: Some(publication),
            cache_dir: self.cache_dir.clone(),
            cache_store: self.cache_store.clone(),
            from_cache,
            analysis,
            analysis_payload_key,
            force: self.force,
        };
        result.key.as_ref().unwrap().validate(&result)?;
        Ok(result)
    }

    pub(super) fn configure_inference(&self) -> Result<()> {
        if self.backend != Backend::Cpu && !pm_ai::session::pm_ai_cpu_enabled() {
            if let Some(renderer) = self.cache_hub.renderer_identity() {
                pm_ai::session::configure_render_device(&renderer)?;
            }
        }
        if let Some(library) = &self.ort_library {
            pm_ai::session::configure_ort_library(library)?;
        }
        Ok(())
    }
}

fn shared_materials(hub: &cache_hub::SessionCacheHub) -> &'static CacheManager {
    static MATERIALS: OnceLock<CacheManager> = OnceLock::new();
    MATERIALS.get_or_init(|| CacheManager::new(hub.ram_budgets().semantic_lru_bytes, 16))
}

fn shared_node_cache(
    hub: &cache_hub::SessionCacheHub,
) -> &'static Arc<pm_ai::analyzer::AnalysisNodeCache> {
    static NODES: OnceLock<Arc<pm_ai::analyzer::AnalysisNodeCache>> = OnceLock::new();
    NODES.get_or_init(|| {
        let cap = (hub.ram_budgets().semantic_lru_bytes / 2).clamp(32 << 20, 256 << 20);
        Arc::new(pm_ai::analyzer::AnalysisNodeCache::new(cap))
    })
}

struct StoreNodeBlobAdapter(Arc<pm_cache::CacheStore>);

impl pm_ai::analyzer::AnalysisNodeBlobStore for StoreNodeBlobAdapter {
    fn read_blob(&self, blob_key: &str) -> Option<Vec<u8>> {
        self.0
            .get_blob(blob_key, 256 * 1024 * 1024)
            .ok()?
            .map(|decoded| decoded.payload)
    }

    fn write_blob(&self, blob_key: &str, payload: &[u8]) {
        let _ = self.0.put_blob(pm_cache::PutBlobRequest {
            blob_key,
            partition: pm_cache::CachePartition::BaseCache,
            manifest_bytes: br#"{"schema":1,"kind":"analysis_node"}"#,
            payload,
            pin_level: pm_cache::PinLevel::Normal,
            epoch: 1,
        });
    }
}

fn production_error(error: anyhow::Error, production: &ProductionContext) -> MaterialError {
    if error.downcast_ref::<MaterialError>() == Some(&MaterialError::Cancelled)
        || production.check_cancelled().is_err()
    {
        MaterialError::Cancelled
    } else {
        MaterialError::ProducerFailed(format!("{error:#}"))
    }
}

struct AcquiredBase {
    publication: Publication,
    request_key: ArtifactKey,
    analysis: Arc<PhotoAnalysis>,
    access: CacheAccess,
    disk: bool,
    produced_here: bool,
    transient: bool,
}

impl PreparedAnalysisJob {
    fn shared_request(&self, scope: AnalysisScope, publication: &Publication) -> ArtifactRequest {
        let source_id = self.version.sha256;
        let root = self
            .cache_dir
            .as_deref()
            .unwrap_or(Path::new(""))
            .as_os_str()
            .as_encoded_bytes();
        let (photo_ns, photo_ver, shared_ns) = match scope {
            AnalysisScope::Base => ("base/photo", 2, "base/shared"),
            AnalysisScope::Full => ("full/photo", 1, "full/shared"),
        };
        let identity = ArtifactKey::new(
            photo_ns,
            photo_ver,
            &[root, &source_id, &publication.key.modelset_digest()],
        );
        let extent = [self.decoded.width, self.decoded.height];
        ArtifactRequest {
            key: ArtifactKey::new(
                shared_ns,
                2,
                &[
                    &identity.0,
                    &publication.version.catalog,
                    &publication.version.device_generation.to_le_bytes(),
                    &publication.version.generation.to_le_bytes(),
                    &extent[0].to_le_bytes(),
                    &extent[1].to_le_bytes(),
                ],
            ),
            contract: MaterialContract {
                kind: MaterialKind::CombinedAnalysis,
                version: 1,
                source_id,
                coordinates: CoordinateSpace::Source,
                canvas: extent,
                origin: [0, 0],
                extent,
                format: MaterialFormat::CombinedPhotoAnalysis,
                quality: MaterialQuality::Exact,
                complete: true,
            },
            location: RequiredLocation::Host,
        }
    }

    /// Probe an already committed Full analysis (in-process ready RAM first, then disk) to
    /// satisfy a Base request without joining an in-flight Full and forming a Base<->Full cycle.
    pub(super) fn cached_full_outcome(&self) -> Result<Option<PreparedAnalysisOutcome>> {
        if self.force {
            return Ok(None);
        }
        let Ok(publication) = self.publication(AnalysisScope::Full) else {
            return Ok(None);
        };
        let request = self.shared_request(AnalysisScope::Full, &publication);
        if !publication.version.legacy {
            if let Ok(Some(acquired)) =
                shared_materials(&self.cache_hub).get_ready::<AnalysisMaterial>(&request)
            {
                let transient = acquired.lease.descriptor().producer == "fallback";
                let analysis = acquired.lease.material().analysis.clone();
                drop(acquired.lease);
                if !transient
                    && publication.version.current()
                    && analysis.source_width == self.decoded.width
                    && analysis.source_height == self.decoded.height
                    && analysis.context.model == pm_ai::analyzer::MODEL_REVISION
                    && (!publication.needs_masks || cache_hub::has_usable_masks(&analysis))
                {
                    let result = self.outcome(publication, analysis, true, false)?;
                    trace::event("analysis_ready", || {
                        serde_json::json!({
                            "key": trace::hex(request.key.0),
                            "scope": "Full",
                            "requested_scope": format!("{:?}", self.scope),
                            "access": "Hit",
                            "disk": false,
                            "from_cache": true,
                            "role": format!("{:?}", self.priority),
                            "payload": result.analysis_payload_key,
                        })
                    });
                    return Ok(Some(result));
                }
            }
        }
        if self.cache_store.is_none() && self.cache_dir.is_none() {
            return Ok(None);
        }
        let Some(analysis) = publication.read(self) else {
            return Ok(None);
        };
        let result = self.outcome(publication, Arc::new(analysis), true, false)?;
        trace::event("analysis_ready", || {
            serde_json::json!({
                "key": trace::hex(request.key.0),
                "scope": "Full",
                "requested_scope": format!("{:?}", self.scope),
                "access": "Hit",
                "disk": true,
                "from_cache": true,
                "role": format!("{:?}", self.priority),
                "payload": result.analysis_payload_key,
            })
        });
        Ok(Some(result))
    }

    fn node_cache_binding(
        &self,
        publication: &Publication,
    ) -> Option<(
        Arc<pm_ai::analyzer::AnalysisNodeCache>,
        pm_ai::analyzer::AnalysisNodeCacheContext,
    )> {
        if publication.version.legacy {
            return None;
        }
        let runtime_fingerprint =
            pm_ai::session::probe_ort_fingerprint(self.ort_library.as_deref()).ok()?;
        let root = self
            .cache_dir
            .as_deref()
            .unwrap_or(Path::new(""))
            .as_os_str()
            .as_encoded_bytes();
        let decoder = super::super::materials::decoder_identity(&self.path);
        let encoding = [u8::from(self.decoded.is_linear())];
        let source_identity = ArtifactKey::new(
            "analysis/node-source",
            1,
            &[
                root,
                &self.version.sha256,
                &decoder,
                &self.decoded.width.to_le_bytes(),
                &self.decoded.height.to_le_bytes(),
                &encoding,
            ],
        )
        .0;
        let cpu = publication.version.device == "cpu";
        let mut cpu_only = cpu;
        #[cfg(all(target_os = "linux", feature = "wgpu-backend"))]
        if !cpu {
            if let Some(renderer) = self.cache_hub.renderer_identity() {
                cpu_only = pm_ai::session::probe_render_device(&renderer)
                    .ok()
                    .flatten()
                    .is_none();
            }
        }
        let blob_store = self
            .cache_store
            .as_ref()
            .map(|store| Arc::new(StoreNodeBlobAdapter(Arc::clone(store))) as Arc<dyn pm_ai::analyzer::AnalysisNodeBlobStore>);
        Some((
            Arc::clone(shared_node_cache(&self.cache_hub)),
            pm_ai::analyzer::AnalysisNodeCacheContext {
                source_identity,
                device_identity: publication.version.device.clone(),
                device_generation: publication.version.device_generation,
                runtime_fingerprint,
                cpu_only,
                refresh_generation: publication.version.generation,
                allow_read: !self.force,
                allow_write: publication.version.current(),
                blob_store,
            },
        ))
    }

    fn produce_base(
        &self,
        production: &ProductionContext,
        publication: &Publication,
    ) -> Result<(PhotoAnalysis, bool)> {
        let model_id = publication.model_id;
        // A caller's thread-local ORT cancellation must not kill another subscriber's work.
        let _scope = pm_ai::inference_cancellation::InferenceCancellation::default().enter();
        production.check_cancelled()?;
        self.configure_inference()?;
        let provider = runtime::analysis_models::SharedAnalysisModels::shared(
            self.models.clone(),
            self.backend == Backend::Cpu,
            self.cache_hub.clone(),
            production,
            self.node_cache_binding(publication),
        );
        let (analysis, _, _) = provider
            .clone()
            .analyze_with_scope(&self.decoded, AnalysisScope::Base)?;
        ensure!(
            self.cache_hub
                .modelset_digest_verified_for_scope(&self.models, AnalysisScope::Base)
                == Some(model_id)
                && self.cache_hub.source_sha256(&self.path)? == self.version.sha256,
            "source or models changed during analysis"
        );
        Ok((analysis, provider.fell_back()))
    }

    /// Acquire or produce compatible shared Base material over the single process-wide
    /// `CacheManager`. Delivery checks (such as usable masks for local Base) belong to the caller.
    fn acquire_base_material(
        &self,
        publication: Publication,
        subscriber: &RequestCancellation,
    ) -> Result<AcquiredBase, MaterialError> {
        let model_id = publication.model_id;
        let source_id = self.version.sha256;
        let generation = publication.version.generation;
        let request = self.shared_request(AnalysisScope::Base, &publication);
        let cache = shared_materials(&self.cache_hub);
        trace::event("base_request", || {
            serde_json::json!({
                "key": trace::hex(request.key.0),
                "role": format!("{:?}", self.priority),
                "requested_scope": format!("{:?}", self.scope),
                "force": self.force,
                "generation": generation,
                "catalog": trace::hex(self.catalog.fingerprint(AnalysisScope::Base)),
                "modelset": trace::hex(model_id),
            })
        });
        let mut disk = false;
        let mut produced_here = false;
        let acquired = cache.acquire(&request, subscriber, |production| {
            produced_here = true;
            let cached = publication.read(self);
            disk = cached.is_some();
            let (analysis, fallback) = if let Some(a) = cached {
                (a, false)
            } else {
                trace::event("base_produce", || {
                    serde_json::json!({"key": trace::hex(request.key.0), "generation": generation})
                });
                self.produce_base(production, &publication)
                    .map_err(|e| production_error(e, production))?
            };
            let analysis = Arc::new(analysis);
            if fallback || !publication.version.current() {
                production.prevent_reuse();
            }
            let content_digest = self.cache_hub.analysis_component_digest_cached(&analysis);
            Ok(ProducedMaterial {
                value: AnalysisMaterial {
                    source_id,
                    model_id,
                    preprocess_id: publication.version.runtime,
                    quality: MaterialQuality::Exact,
                    content_digest,
                    resident_bytes: analysis_resident_bytes(&analysis),
                    analysis,
                },
                contract: request.contract.clone(),
                producer: if fallback {
                    "fallback"
                } else if disk {
                    "disk"
                } else {
                    "base"
                },
            })
        })?;
        let transient = acquired.lease.descriptor().producer == "fallback";
        let access = acquired.access;
        let analysis = acquired.lease.material().analysis.clone();
        drop(acquired.lease);
        Ok(AcquiredBase {
            publication,
            request_key: request.key,
            analysis,
            access,
            disk,
            produced_here,
            transient,
        })
    }

    pub(super) fn run_base(self) -> Result<PreparedAnalysisOutcome> {
        let started = Instant::now();
        let publication = self.publication(AnalysisScope::Base)?;
        let request_key = self.shared_request(AnalysisScope::Base, &publication).key;
        let subscriber = RequestCancellation::new(self.cancel.clone(), self.stamp_token.clone())
            .subscriber(self.interest.clone(), self.priority);
        let acquired = self.acquire_base_material(publication, &subscriber);
        if let Err(error) = self.check() {
            trace::event("base_cancel", || {
                serde_json::json!({
                    "key": trace::hex(request_key.0),
                    "role": format!("{:?}", self.priority),
                })
            });
            return Err(error);
        }
        let base = acquired?;
        // A non-resident lease may be Borrowed even for a waiter. Only the producer owns a fallback.
        ensure!(
            !base.transient || base.produced_here,
            "shared analysis used a fallback provider; retry locally"
        );
        ensure!(
            cache_hub::has_usable_masks(&base.analysis),
            "局部识别未生成可用蒙版"
        );
        let from_cache =
            base.disk || matches!(base.access, CacheAccess::Hit | CacheAccess::Shared);
        let result = self.outcome(base.publication, base.analysis, from_cache, base.transient)?;
        trace::event("analysis_ready", || {
            serde_json::json!({
                "key": trace::hex(base.request_key.0),
                "scope": "Base",
                "access": format!("{:?}", base.access),
                "disk": base.disk,
                "from_cache": from_cache,
                "role": format!("{:?}", self.priority),
                "payload": result.analysis_payload_key,
                "total_ms": started.elapsed().as_secs_f64() * 1000.0,
            })
        });
        Ok(result)
    }

    fn compatible_installed_base(&self, full: &Publication) -> Option<Arc<PhotoAnalysis>> {
        if self.force {
            return None;
        }
        let (analysis, v, model) = self.base_analysis.as_ref()?;
        let compatible = !v.transient
            && !v.legacy
            && v.current()
            && Arc::ptr_eq(&v.revision, &self.revision.0)
            && v.generation == self.revision.1
            && v.runtime == full.version.runtime
            && v.device == full.version.device
            && v.device_generation == full.version.device_generation
            && v.catalog == self.catalog.fingerprint(AnalysisScope::Base)
            && analysis.source_width == self.decoded.width
            && analysis.source_height == self.decoded.height
            && analysis.context.model == pm_ai::analyzer::MODEL_REVISION
            && self
                .cache_hub
                .modelset_digest_verified_for_scope(&self.models, AnalysisScope::Base)
                == Some(*model);
        compatible.then(|| analysis.clone())
    }

    pub(super) fn run_full(
        self,
        publication: Publication,
        started: Instant,
    ) -> Result<PreparedAnalysisOutcome> {
        let key_ms = started.elapsed().as_secs_f64() * 1000.0;
        let model_id = publication.model_id;
        let source_id = self.version.sha256;
        let generation = publication.version.generation;
        let request = self.shared_request(AnalysisScope::Full, &publication);
        let subscriber = RequestCancellation::new(self.cancel.clone(), self.stamp_token.clone())
            .subscriber(self.interest.clone(), self.priority);
        let cache = shared_materials(&self.cache_hub);
        trace::event("full_request", || {
            serde_json::json!({
                "key": trace::hex(request.key.0),
                "role": format!("{:?}", self.priority),
                "force": self.force,
                "generation": generation,
                "catalog": trace::hex(self.catalog.fingerprint(AnalysisScope::Full)),
                "modelset": trace::hex(model_id),
            })
        });
        let mut disk = false;
        let mut produced_here = false;
        let mut cache_ms = 0.0;
        let mut analysis_ms = 0.0;
        let mut unload_ms = 0.0;
        let mut base_source = "ram_hit";
        let mut base_demote_key = None;
        let acquired = cache.acquire(&request, &subscriber, |production| {
            produced_here = true;
            let cache_started = Instant::now();
            let cached = publication.read(&self);
            cache_ms = cache_started.elapsed().as_secs_f64() * 1000.0;
            disk = cached.is_some();
            trace::event("analysis_cache", || {
                serde_json::json!({
                    "from_cache": disk,
                    "force": self.force,
                    "scope": "Full",
                    "key_ms": key_ms,
                    "cache_ms": cache_ms,
                    "modelset_sha256": trace::hex(model_id),
                })
            });
            let (analysis, fallback) = if let Some(saved) = cached {
                base_source = "full_disk";
                (saved, false)
            } else {
                production.check_cancelled()?;
                let (base_analysis, base_transient) =
                    if let Some(installed) = self.compatible_installed_base(&publication) {
                        base_source = "installed";
                        trace::event("full_base_reuse", || {
                            serde_json::json!({
                                "key": trace::hex(request.key.0),
                                "source": base_source,
                                "generation": generation,
                            })
                        });
                        (installed, false)
                    } else {
                        let base_pub = self
                            .publication(AnalysisScope::Base)
                            .map_err(|e| production_error(e, production))?;
                        if base_pub.version.runtime != publication.version.runtime
                            || base_pub.version.device != publication.version.device
                            || base_pub.version.device_generation
                                != publication.version.device_generation
                            || base_pub.version.generation != publication.version.generation
                        {
                            return Err(MaterialError::ProducerFailed(
                                "analysis runtime or device changed before base reuse".into(),
                            ));
                        }
                        // Waiting on Base holds no GPU model lease; shared interest & priority propagate.
                        let base_subscriber =
                            RequestCancellation::from_production(production.clone());
                        let base = self.acquire_base_material(base_pub, &base_subscriber)?;
                        if base.transient && !base.produced_here {
                            return Err(MaterialError::ProducerFailed(
                                "shared analysis used a fallback provider; retry locally".into(),
                            ));
                        }
                        if base.analysis.source_width != self.decoded.width
                            || base.analysis.source_height != self.decoded.height
                            || base.analysis.context.model != pm_ai::analyzer::MODEL_REVISION
                        {
                            return Err(MaterialError::ContractMismatch(
                                "shared base analysis extent/revision mismatch",
                            ));
                        }
                        base_source = if base.disk {
                            "base_disk"
                        } else {
                            match base.access {
                                CacheAccess::Hit => "base_ram",
                                CacheAccess::Shared => "base_shared",
                                CacheAccess::Produced | CacheAccess::Borrowed => "base_produced",
                            }
                        };
                        if !base.transient {
                            base_demote_key = Some(base.request_key);
                        }
                        trace::event("full_base_reuse", || {
                            serde_json::json!({
                                "key": trace::hex(request.key.0),
                                "base_key": trace::hex(base.request_key.0),
                                "source": base_source,
                                "base_access": format!("{:?}", base.access),
                                "base_disk": base.disk,
                                "base_transient": base.transient,
                                "generation": generation,
                            })
                        });
                        (base.analysis, base.transient)
                    };
                let _scope = pm_ai::inference_cancellation::InferenceCancellation::default().enter();
                production.check_cancelled()?;
                self.configure_inference()
                    .map_err(|e| production_error(e, production))?;
                let provider = runtime::analysis_models::SharedAnalysisModels::shared(
                    self.models.clone(),
                    self.backend == Backend::Cpu,
                    self.cache_hub.clone(),
                    production,
                    self.node_cache_binding(&publication),
                );
                let (upgraded, ms, ums) = provider
                    .clone()
                    .complete_body_shaping(&self.decoded, &base_analysis)
                    .map_err(|e| production_error(e, production))?;
                // Drop Base reference before cache retention runs `make_room`.
                drop(base_analysis);
                if self
                    .cache_hub
                    .modelset_digest_verified_for_scope(&self.models, AnalysisScope::Full)
                    != Some(model_id)
                    || self.cache_hub.source_sha256(&self.path).ok() != Some(source_id)
                {
                    return Err(MaterialError::ProducerFailed(
                        "source or models changed during analysis".into(),
                    ));
                }
                analysis_ms = ms;
                unload_ms = ums;
                (upgraded, base_transient || provider.fell_back())
            };
            let analysis = Arc::new(analysis);
            if fallback || !publication.version.current() {
                production.prevent_reuse();
            }
            let content_digest = self.cache_hub.analysis_component_digest_cached(&analysis);
            Ok(ProducedMaterial {
                value: AnalysisMaterial {
                    source_id,
                    model_id,
                    preprocess_id: publication.version.runtime,
                    quality: MaterialQuality::Exact,
                    content_digest,
                    resident_bytes: analysis_resident_bytes(&analysis),
                    analysis,
                },
                contract: request.contract.clone(),
                producer: if fallback {
                    "fallback"
                } else if disk {
                    "disk"
                } else {
                    "full"
                },
            })
        });
        if let Err(error) = self.check() {
            trace::event("full_cancel", || {
                serde_json::json!({
                    "key": trace::hex(request.key.0),
                    "role": format!("{:?}", self.priority),
                })
            });
            return Err(error);
        }
        let acquired = acquired?;
        let transient = acquired.lease.descriptor().producer == "fallback";
        ensure!(
            !transient || produced_here,
            "shared analysis used a fallback provider; retry locally"
        );
        let retained = !acquired.lease.is_borrowed();
        let access = acquired.access;
        let analysis = acquired.lease.material().analysis.clone();
        drop(acquired.lease);
        if retained && !transient && cache_hub::has_usable_masks(&analysis) {
            if let Some(base_key) = base_demote_key {
                cache.demote_lru(base_key);
            }
        }
        if self.body_demand.requires_explicit_models() {
            validate_explicit_body_shaping_demand(&self.models, self.body_demand, Some(&analysis))?;
        }
        let from_cache = disk || matches!(access, CacheAccess::Hit | CacheAccess::Shared);
        let outcome = self.outcome(publication, analysis, from_cache, transient)?;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        trace::event("analysis_ready", || {
            serde_json::json!({
                "key": trace::hex(request.key.0),
                "payload": outcome.analysis_payload_key,
                "access": format!("{:?}", access),
                "disk": disk,
                "from_cache": from_cache,
                "base_source": base_source,
                "role": format!("{:?}", self.priority),
                "scope": "Full",
                "key_ms": key_ms,
                "cache_ms": cache_ms,
                "analysis_ms": analysis_ms,
                "unload_ms": unload_ms,
                "total_ms": total_ms,
            })
        });
        eprintln!(
            "[pm-sdk] analysis phases scope=Full key_ms={key_ms:.2} cache_ms={cache_ms:.2} analysis_ms={analysis_ms:.2} unload_ms={unload_ms:.2} total_ms={total_ms:.2} from_cache={from_cache} base_source={base_source}"
        );
        Ok(outcome)
    }
}
