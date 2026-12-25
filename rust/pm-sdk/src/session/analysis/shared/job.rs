use super::blob_adapter::{production_error, shared_materials};
use super::publication::Publication;
use crate::AnalysisTimings;
use super::revision::revision;
use crate::cache_hub;
use crate::execution::{
    analysis_resident_bytes, AnalysisMaterial, CacheAccess, MaterialError, MaterialQuality,
    ProducedMaterial, RequestCancellation,
};
use crate::runtime;
use crate::session::analysis::{
    validate_explicit_body_shaping_demand, BodyShapingDemand, PreparedAnalysisJob,
    PreparedAnalysisOutcome,
};
use crate::session::source_stamp;
use crate::session_state::SourceVersion;
use crate::{
    Backend, BackgroundCacheHandle, CancellationToken, ModelCatalogSnapshot, OperationStamp,
};
use anyhow::{ensure, Result};
use pm_ai::analyzer::{AnalysisInput, AnalysisScope};
use pm_ai::portrait_trace as trace;
use pm_render_contract::gpu_budget::GpuPriority;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

impl PreparedAnalysisJob {
    pub fn with_interest(mut self, token: CancellationToken) -> Self {
        self.interest = Some((token.clone(), token.capture()));
        self
    }

    pub(in crate::session::analysis) fn check(&self) -> Result<()> {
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

    pub(in crate::session::analysis) fn configure_inference(&self) -> Result<()> {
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

    pub(in crate::session::analysis) fn run_base(self) -> Result<PreparedAnalysisOutcome> {
        let started = Instant::now();
        let publication = self.publication(AnalysisScope::Base)?;
        let request_key = self.shared_request(AnalysisScope::Base, &publication).key;
        let subscriber = RequestCancellation::new(self.cancel.clone(), self.stamp_token.clone())
            .subscriber(self.interest.clone(), self.priority);
        let acquired = self.acquire_base_material(publication, &subscriber, &mut AnalysisInput::new(&self.decoded));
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
        let phases = result.key.as_ref().unwrap().timings;
        trace::event("analysis_ready", || {
            serde_json::json!({
                "base_ms": phases.base_ms,
                "base_unload_ms": phases.base_unload_ms,
                "base_acquire_ms": phases.base_acquire_ms,
                "digest_ms": phases.digest_ms,
                "prewarm_ms": phases.prewarm_ms,
                "payload_key_ms": phases.payload_key_ms,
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

    pub(in crate::session::analysis) fn run_full(
        self,
        mut publication: Publication,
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
            let mut cloned_from = None;
            let (analysis, fallback) = if let Some(saved) = cached {
                base_source = "full_disk";
                (saved, false)
            } else {
                production.check_cancelled()?;
                let mut input = AnalysisInput::new(&self.decoded);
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
                        let base = self.acquire_base_material(base_pub, &base_subscriber, &mut input)?;
                        publication.timings = base.publication.timings;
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
                let (upgraded, reused_base, ms, ums) = provider
                    .clone()
                    .run_analysis_op(&mut input, Some(&base_analysis), AnalysisScope::Full)
                    .map_err(|e| production_error(e, production))?;
                cloned_from = reused_base.then_some(base_analysis);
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
            let digest_started = Instant::now();
            let (content_digest, _) = self.cache_hub.analysis_digests_cached(&analysis, cloned_from.as_ref());
            publication.timings.digest_ms += digest_started.elapsed().as_secs_f64() * 1000.0;
            // Release Base before cache retention runs make_room.
            drop(cloned_from);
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
        let AnalysisTimings { base_ms, base_unload_ms, base_acquire_ms, digest_ms, prewarm_ms, payload_key_ms, .. } =
            outcome.key.as_ref().unwrap().timings;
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
                "full_ms": analysis_ms,
                "base_ms": base_ms,
                "base_acquire_ms": base_acquire_ms,
                "base_unload_ms": base_unload_ms,
                "digest_ms": digest_ms,
                "prewarm_ms": prewarm_ms,
                "payload_key_ms": payload_key_ms,
                "unload_ms": unload_ms,
                "total_ms": total_ms,
            })
        });
        eprintln!(
            "[pm-sdk] analysis phases scope=Full key_ms={key_ms:.2} cache_ms={cache_ms:.2} analysis_ms={analysis_ms:.2} unload_ms={unload_ms:.2} total_ms={total_ms:.2} from_cache={from_cache} base_source={base_source} base_ms={base_ms:.2} base_unload_ms={base_unload_ms:.2} base_acquire_ms={base_acquire_ms:.2} full_ms={analysis_ms:.2} digest_ms={digest_ms:.2} prewarm_ms={prewarm_ms:.2} payload_key_ms={payload_key_ms:.2}"
        );
        Ok(outcome)
    }
}
