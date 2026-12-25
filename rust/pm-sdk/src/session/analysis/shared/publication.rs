use super::revision::{legacy_inventory, persistent_id, runtime_contract, runtime_device};
use crate::cache_hub;
use crate::execution::ArtifactKey;
use crate::session::analysis::{PreparedAnalysisJob, PreparedAnalysisOutcome};
use crate::session::source_stamp;
use crate::session_state::AnalysisVersion;
use crate::{Backend, CancellationToken, ModelCatalogSnapshot, OperationStamp};
use anyhow::{bail, ensure, Context, Result};
use pm_ai::analysis_cache::{self, AnalysisCacheKey};
use pm_ai::analyzer::{AnalysisScope, PhotoAnalysis};
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use crate::AnalysisTimings;

#[derive(Clone)]
pub(crate) struct Publication {
    pub(in crate::session::analysis) timings: AnalysisTimings,
    pub(in crate::session::analysis) document_epoch: u64,
    pub(in crate::session::analysis) version: AnalysisVersion,
    pub(in crate::session::analysis) model_id: [u8; 32],
    pub(super) key: AnalysisCacheKey,
    pub(super) needs_masks: bool,
    catalog: Option<ModelCatalogSnapshot>,
    backend: Backend,
    hub: Arc<cache_hub::SessionCacheHub>,
    pub(in crate::session::analysis) interest: Option<(CancellationToken, OperationStamp)>,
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

    pub(in crate::session::analysis) fn read(
        &self,
        job: &PreparedAnalysisJob,
    ) -> Option<PhotoAnalysis> {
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

    pub(in crate::session::analysis) fn validate(
        &self,
        outcome: &PreparedAnalysisOutcome,
    ) -> Result<()> {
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

    pub(in crate::session::analysis) fn persist(
        &self,
        outcome: &PreparedAnalysisOutcome,
        required: bool,
    ) -> Result<()> {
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
    pub(in crate::session::analysis) fn publication(
        &self,
        scope: AnalysisScope,
    ) -> Result<Publication> {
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
            timings: AnalysisTimings::default(),
            key,
            needs_masks: self.scope == AnalysisScope::Base || scope == AnalysisScope::Base,
            model_id,
            document_epoch: self.document_epoch,
            catalog,
            backend: self.backend,
            hub: self.cache_hub.clone(),
            interest: self.interest.clone(),
            version: AnalysisVersion {
                shared_key: None,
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

    pub(in crate::session::analysis) fn outcome(
        &self,
        mut publication: Publication,
        analysis: Arc<PhotoAnalysis>,
        from_cache: bool,
        transient: bool,
    ) -> Result<PreparedAnalysisOutcome> {
        self.check()?;
        publication.version.transient = transient;
        publication.version.usable_masks = cache_hub::has_usable_masks(&analysis);
        if !self.pinned && !transient && !publication.version.legacy && publication.version.usable_masks {
            publication.version.shared_key = Some(self.shared_request(publication.key.scope(), &publication).key);
        }
        let started = Instant::now();
        let (_, fold) = self.cache_hub.analysis_digests_cached(&analysis, None);
        publication.timings.digest_ms += started.elapsed().as_secs_f64() * 1000.0;
        let analysis_payload_key = crate::snapshot::cached_analysis_payload_key(&analysis).unwrap_or_else(|| {
            let started = Instant::now();
            pm_ai::warp::register_analysis_warp_identity(&analysis);
            publication.timings.prewarm_ms = started.elapsed().as_secs_f64() * 1000.0;
            let started = Instant::now();
            let key = match fold {
                Some(_) => crate::snapshot::analysis_payload_key_with_bank_fold(&analysis, fold),
                None => crate::snapshot::analysis_payload_key_for_handle(&analysis),
            };
            publication.timings.payload_key_ms = started.elapsed().as_secs_f64() * 1000.0;
            key
        });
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

    pub(super) fn compatible_installed_base(&self, full: &Publication) -> Option<Arc<PhotoAnalysis>> {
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
}
