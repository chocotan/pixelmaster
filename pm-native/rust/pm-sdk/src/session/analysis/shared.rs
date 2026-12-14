//! Process-wide Base materials. Session state and delivery credentials stay local.
use super::*;
use crate::execution::{
    analysis_resident_bytes, AnalysisMaterial, ArtifactKey, ArtifactRequest, CacheAccess,
    CacheManager, CoordinateSpace, MaterialContract, MaterialError, MaterialFormat, MaterialKind,
    MaterialQuality, ProducedMaterial, ProductionContext, RequestCancellation, RequiredLocation,
};
use anyhow::ensure;
use std::sync::{Mutex, OnceLock, Weak};

// Serialize only competing publications for the same photo, never model execution.
struct Revision {
    current: u64,
    refreshed: bool,
    persisted: bool,
    material: Weak<PhotoAnalysis>,
}

fn revision(key: ArtifactKey, force: bool) -> (Arc<Mutex<Revision>>, u64) {
    static ACTIVE: OnceLock<Mutex<HashMap<ArtifactKey, Arc<Mutex<Revision>>>>> = OnceLock::new();
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut active = ACTIVE
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // Keep generations while a result is resident, not just while its caller is alive.
    active.retain(|_, entry| Arc::strong_count(entry) > 1 ||
        entry.try_lock().map_or(true, |r| r.material.strong_count() != 0));
    let revision = active.entry(key).or_insert_with(|| Arc::new(Mutex::new(Revision {
        current: 0, refreshed: false, persisted: false, material: Weak::new(),
    }))).clone();
    drop(active);
    let mut r = revision.lock().unwrap_or_else(|e| e.into_inner());
    if force || r.current == 0 {
        r.current = NEXT.fetch_add(1, Ordering::Relaxed);
        r.refreshed = force;
        r.persisted = false;
    }
    let generation = r.current;
    drop(r);
    (revision, generation)
}

#[derive(Clone)]
struct Ticket {
    revision: Arc<Mutex<Revision>>,
    generation: u64,
    catalog: ModelCatalogSnapshot,
    models: PathBuf,
    hub: Arc<cache_hub::SessionCacheHub>,
    interest: Option<(CancellationToken, OperationStamp)>,
    transient: bool,
    export: bool,
}

#[derive(Clone)]
pub(crate) struct Publication {
    pub(super) document_epoch: u64,
    key: AnalysisCacheKey,
    ticket: Option<Ticket>,
}

impl Publication {
    pub(super) fn full(key: AnalysisCacheKey, document_epoch: u64) -> Self {
        Self {
            key,
            document_epoch,
            ticket: None,
        }
    }

    pub(super) fn validate(&self, outcome: &PreparedAnalysisOutcome) -> Result<()> {
        if let Some(ticket) = &self.ticket {
            if let Some((token, stamp)) = &ticket.interest {
                token.check_stamp(stamp)?;
            }
            let _guard = ticket.catalog.enter();
            ensure!(
                ticket.export || ticket
                    .revision
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .current
                    == ticket.generation,
                "analysis superseded by re-identification"
            );
            ensure!(
                source_stamp(&outcome.path)? == outcome.version.stamp
                    && ticket.hub.source_sha256(&outcome.path)? == outcome.version.sha256
                    && ticket
                        .hub
                        .modelset_digest_verified_for_scope(&ticket.models, outcome.scope)
                        == outcome.modelset_digest,
                "source or models changed before analysis publication"
            );
        }
        Ok(())
    }

    pub(super) fn persist(&self, outcome: &PreparedAnalysisOutcome, required: bool) -> Result<()> {
        if self.ticket.is_none() && outcome.from_cache {
            return Ok(());
        }
        let mut write = self
            .ticket
            .as_ref()
            .map(|t| t.revision.lock().unwrap_or_else(|e| e.into_inner()));
        if let (Some(ticket), Some(state)) = (&self.ticket, &write) {
            if state.current != ticket.generation || ticket.transient {
                ensure!(!required, "analysis superseded or used a fallback provider; retry preparation");
                return Ok(());
            }
            if state.persisted && (!required || outcome.cache_store.as_ref().is_some_and(|store| {
                store.acquire_read_lease(&analysis_cache::store_blob_key(&self.key)).ok().flatten().is_some()
            })) {
                return Ok(());
            }
            let _guard = ticket.catalog.enter();
            ensure!(
                ticket
                    .hub
                    .modelset_digest_verified_for_scope(&ticket.models, outcome.scope)
                    == outcome.modelset_digest
                    && ticket.hub.source_sha256(&outcome.path)? == outcome.version.sha256
                    && source_stamp(&outcome.path)? == outcome.version.stamp,
                "analysis inputs changed before persistence"
            );
        }
        if let Some(store) = &outcome.cache_store {
            analysis_cache::write_to_store(
                store,
                &self.key,
                &outcome.analysis,
                pm_cache::PinLevel::SoftProject,
            )?;
            if let Some(state) = &mut write {
                state.persisted = true;
            }
        } else if required {
            bail!("项目缓存目录不可用");
        }
        if !required && (self.ticket.is_none() || outcome.cache_store.is_none()) {
            if let Some(root) = &outcome.cache_dir {
                analysis_cache::write_in(&self.key, &outcome.analysis, root);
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
    ) -> Result<Self> {
        Ok(Self {
            trace: trace::start(Some(entry.source_sha256)),
            catalog: Some(catalog),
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
            render_device: None,
            ort_library: handle.config.ort_library.clone(),
            decoded: entry.image.clone(),
            force: false,
            scope: AnalysisScope::Base,
            body_demand: BodyShapingDemand::default(),
            base_analysis: None,
            cancel: cancel.clone(),
            stamp_token,
        })
    }

    fn base_key(&self, scope: AnalysisScope) -> Option<AnalysisCacheKey> {
        self.cache_hub.analysis_cache_key_cached_for_scope(
            &self.path,
            self.version.sha256,
            &self.models,
            scope,
        )
    }

    fn produce_base(
        &self,
        production: &ProductionContext,
        key: &AnalysisCacheKey,
    ) -> Result<(PhotoAnalysis, bool)> {
        // A caller's thread-local ORT cancellation must not kill another subscriber's work.
        let _scope = pm_ai::inference_cancellation::InferenceCancellation::default().enter();
        production.check_cancelled()?;
        let provider = runtime::analysis_models::SharedAnalysisModels::shared(
            self.models.clone(),
            self.backend == Backend::Cpu,
            self.cache_hub.clone(),
            production,
        );
        let (analysis, _, _) = provider.clone().analyze_with_scope(&self.decoded, AnalysisScope::Base)?;
        ensure!(
            cache_hub::has_usable_masks(&analysis),
            "局部识别未生成可用蒙版"
        );
        ensure!(
            self.base_key(AnalysisScope::Base).as_ref() == Some(key)
                && self.cache_hub.source_sha256(&self.path)? == self.version.sha256,
            "source or models changed during analysis"
        );
        Ok((analysis, provider.fell_back()))
    }

    pub(super) fn run_base(self) -> Result<PreparedAnalysisOutcome> {
        static MATERIALS: OnceLock<CacheManager> = OnceLock::new();
        let started = Instant::now();
        let catalog = self
            .catalog
            .as_ref()
            .context("missing Base model catalog")?;
        let key = self
            .base_key(AnalysisScope::Base)
            .context("无法验证局部识别模型或原片版本")?;
        let model_id = key.modelset_digest();
        let source_id = self.version.sha256;
        let decoder = super::super::materials::decoder_identity(&self.path);
        let root = self
            .cache_dir
            .as_deref()
            .unwrap_or(Path::new(""))
            .as_os_str()
            .as_encoded_bytes();
        let cpu = self.backend == Backend::Cpu || pm_ai::session::pm_ai_cpu_enabled();
        if let Some(device) = &self.render_device {
            pm_ai::session::configure_render_device(device)?;
        }
        if let Some(library) = &self.ort_library {
            pm_ai::session::configure_ort_library(library)?;
        }
        let gpu = self.cache_hub.gpu_coordinator();
        let device = if cpu {
            "cpu".into()
        } else {
            gpu.device_key().canonical_uuid_or_key()
        };
        let runtime = pm_ai::session::ort_runtime_fingerprint();
        let policy = format!("{:?}:{:?}:{}", AnalysisModelKind::Scrfd.providers(cpu),
            AnalysisModelKind::FaceParser.cuda_policy(), AnalysisModelKind::Scrfd.intra_threads("cpu"));
        let contract = ArtifactKey::new(
            "base/runtime",
            1,
            &[
                &decoder,
                runtime.as_bytes(),
                device.as_bytes(),
                policy.as_bytes(),
                pm_ai::analyzer::MODEL_REVISION.as_bytes(),
            ],
        );
        let disk_id = ArtifactKey::new("base/persistent", 1, &[&model_id, &contract.0]);
        let disk_key = AnalysisCacheKey::from_digests_with_scope(&self.path, source_id, disk_id.0, AnalysisScope::Base)
            .context("source metadata unavailable for Base cache")?;
        let identity = ArtifactKey::new("base/photo", 2, &[root, &source_id, &disk_id.0]);
        let (revision, generation) = revision(identity, self.force);
        let extent = [self.decoded.width, self.decoded.height];
        let request = ArtifactRequest {
            key: ArtifactKey::new(
                "base/shared",
                1,
                &[&identity.0, &gpu.device_generation().to_le_bytes(), &generation.to_le_bytes()],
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
        };
        let subscriber = RequestCancellation::new(self.cancel.clone(), self.stamp_token.clone())
            .subscriber(self.interest.clone(), self.priority);
        let cache = MATERIALS
            .get_or_init(|| CacheManager::new(self.cache_hub.ram_budgets().semantic_lru_bytes, 8));
        let usable = |a: &PhotoAnalysis| {
            [a.source_width, a.source_height] == extent
                && a.context.model == pm_ai::analyzer::MODEL_REVISION
                && cache_hub::has_usable_masks(a)
        };
        trace::event("base_request", || {
            serde_json::json!({"key":trace::hex(request.key.0),
            "role":format!("{:?}",self.priority), "force":self.force,"generation":generation,
            "catalog":trace::hex(catalog.fingerprint(AnalysisScope::Base)),"modelset":trace::hex(model_id)})
        });
        let mut disk = false;
        let acquired = cache.acquire(&request, &subscriber, |production| {
            let can_read = {
                let rev = revision.lock().unwrap_or_else(|e| e.into_inner());
                !self.force && (!rev.refreshed || rev.persisted)
            };
            let cached = if can_read {
                match &self.cache_store {
                    Some(store) => analysis_cache::read_from_store(store, &disk_key),
                    None => self.cache_dir.as_ref().and_then(|dir| analysis_cache::read_in(&disk_key, dir)),
                }
                    .filter(usable)
            } else {
                None
            };
            disk = cached.is_some();
            let (analysis, fallback) = if let Some(a) = cached {
                (a, false)
            } else {
                trace::event(
                    "base_produce",
                    || serde_json::json!({"key":trace::hex(request.key.0),"generation":generation}),
                );
                self.produce_base(production, &key)
                    .map_err(|e| MaterialError::ProducerFailed(format!("{e:#}")))?
            };
            let analysis = Arc::new(analysis);
            {
                let mut rev = revision.lock().unwrap_or_else(|e| e.into_inner());
                if fallback || rev.current != generation {
                    production.prevent_reuse();
                } else {
                    rev.persisted = disk;
                    rev.material = Arc::downgrade(&analysis);
                }
            }
            let content_digest = self.cache_hub.analysis_component_digest_cached(&analysis);
            Ok(ProducedMaterial {
                value: AnalysisMaterial {
                    source_id,
                    model_id,
                    preprocess_id: contract.0,
                    quality: MaterialQuality::Exact,
                    content_digest,
                    resident_bytes: analysis_resident_bytes(&analysis),
                    analysis,
                },
                contract: request.contract.clone(),
                producer: if fallback { "fallback" } else if disk { "disk" } else { "base" },
            })
        });
        if let Err(error) = self.check() {
            trace::event(
                "base_cancel",
                || serde_json::json!({"key":trace::hex(request.key.0),"role":format!("{:?}",self.priority)}),
            );
            return Err(error);
        }
        let acquired = acquired?;
        let analysis = acquired.lease.material().analysis.clone();
        let from_cache = disk || matches!(acquired.access, CacheAccess::Hit | CacheAccess::Shared);
        ensure!(
            self.base_key(AnalysisScope::Base).as_ref() == Some(&key),
            "analysis inputs changed"
        );
        self.cache_hub.analysis_component_digest_cached(&analysis);
        pm_ai::warp::prewarm_semantic_guard(&analysis, None, 768);
        let analysis_payload_key = crate::snapshot::analysis_payload_key_for_handle(&analysis);
        self.check()?;
        let publication = Publication {
            key: disk_key,
            document_epoch: self.document_epoch,
            ticket: Some(Ticket {
                revision,
                generation,
                catalog: catalog.clone(),
                models: self.models,
                hub: self.cache_hub,
                interest: self.interest,
                transient: acquired.lease.descriptor().producer == "fallback",
                export: self.priority == GpuPriority::ExportActive,
            }),
        };
        let result = PreparedAnalysisOutcome {
            path: self.path,
            version: self.version,
            stamp_token: self.stamp_token,
            key: Some(publication),
            cache_dir: self.cache_dir,
            cache_store: self.cache_store,
            from_cache,
            analysis,
            analysis_payload_key,
            modelset_digest: Some(model_id),
            scope: AnalysisScope::Base,
            force: self.force,
        };
        result.key.as_ref().unwrap().validate(&result)?;
        trace::event("analysis_ready", || {
            serde_json::json!({"key":trace::hex(request.key.0),"scope":"Base",
            "access":format!("{:?}",acquired.access), "disk":disk,"from_cache":from_cache,
            "role":format!("{:?}",self.priority),"payload":result.analysis_payload_key,
            "total_ms":started.elapsed().as_secs_f64()*1000.0})
        });
        Ok(result)
    }
}
