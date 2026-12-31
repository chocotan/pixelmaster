use crate::cache_hub;
use crate::execution::ArtifactKey;
use crate::session::materials::decoder_identity;
use crate::session_state::{AnalysisRevision, AnalysisVersion};
use crate::{
    AnalysisRevisions, Backend, BackgroundCacheHandle, ModelCatalogSnapshot, PipelineCacheSlotKind,
    Session,
};
use anyhow::{ensure, Context, Result};
use pm_ai::analysis_cache::{self, AnalysisCacheKey};
use pm_ai::analysis_models::AnalysisModelKind;
use pm_ai::analyzer::AnalysisScope;
use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

type Revisions = HashMap<(Option<PathBuf>, [u8; 32]), Arc<AnalysisRevision>>;
static ACTIVE: OnceLock<Mutex<Revisions>> = OnceLock::new();

// Snapshot before queueing, without opening models or configuring ORT.
pub(in crate::session::analysis) fn revision(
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
    pub(super) fn valid(&self, generation: u64, refresh: bool, pinned: bool) -> bool {
        pinned
            || self.current.load(Ordering::Acquire) == generation
            || (refresh && self.issued.load(Ordering::Acquire) == generation)
    }
}

pub(super) fn runtime_device(backend: Backend, hub: &cache_hub::SessionCacheHub) -> (String, u64) {
    let gpu = hub.gpu_coordinator();
    let device = if backend == Backend::Cpu || pm_ai::session::pm_ai_cpu_enabled() {
        "cpu".into()
    } else {
        gpu.device_key().canonical_uuid_or_key()
    };
    (device, gpu.device_generation())
}

pub(super) fn runtime_contract(
    path: &Path,
    device: &str,
    hub: &cache_hub::SessionCacheHub,
    library: Option<&Path>,
) -> Result<[u8; 32]> {
    let decoder = decoder_identity(path);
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

pub(super) fn legacy_inventory(backend: Backend, models: &Path, scope: AnalysisScope) -> bool {
    backend == Backend::Cpu
        && scope == AnalysisScope::Full
        && analysis_cache::modelset_file_stamps_for_scope(models, scope)
            .is_some_and(|files| files.iter().all(Option::is_none))
}

pub(super) fn persistent_id(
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

    pub(in crate::session::analysis) fn current(&self) -> bool {
        self.revision
            .valid(self.generation, self.refresh, self.pinned)
    }

    pub(super) fn same_device(&self, backend: Backend, hub: &cache_hub::SessionCacheHub) -> bool {
        let (device, generation) = runtime_device(backend, hub);
        self.device == device && self.device_generation == generation
    }

    pub(in crate::session::analysis) fn matches(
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
                && (self.doc.export_generation.is_none() || !version.transient)))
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
