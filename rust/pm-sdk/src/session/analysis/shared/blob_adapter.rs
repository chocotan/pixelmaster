use super::publication::Publication;
use crate::cache_hub;
use crate::execution::{
    analysis_resident_bytes, AnalysisMaterial, ArtifactKey, ArtifactRequest, CacheAccess,
    CacheManager, CoordinateSpace, MaterialContract, MaterialError, MaterialFormat, MaterialKind,
    MaterialQuality, ProducedMaterial, ProductionContext, RequestCancellation, RequiredLocation,
};
use crate::runtime;
use crate::session::analysis::{PreparedAnalysisJob, PreparedAnalysisOutcome};
use crate::session::materials::decoder_identity;
use crate::Backend;
use anyhow::{ensure, Result};
use pm_ai::analyzer::{AnalysisScope, PhotoAnalysis};
use pm_ai::portrait_trace as trace;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

pub(in crate::session::analysis) fn shared_materials(hub: &cache_hub::SessionCacheHub) -> &'static CacheManager {
    static MATERIALS: OnceLock<CacheManager> = OnceLock::new();
    MATERIALS.get_or_init(|| {
        let max_pending = if pm_ai::session::pm_ai_cpu_enabled() {
            4
        } else {
            16
        };
        CacheManager::new(hub.ram_budgets().semantic_lru_bytes, max_pending)
            .with_backpressure_throttling()
    })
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

pub(super) fn production_error(
    error: anyhow::Error,
    production: &ProductionContext,
) -> MaterialError {
    if error.downcast_ref::<MaterialError>() == Some(&MaterialError::Cancelled)
        || production.check_cancelled().is_err()
    {
        MaterialError::Cancelled
    } else {
        MaterialError::ProducerFailed(format!("{error:#}"))
    }
}

pub(super) struct AcquiredBase {
    pub(super) publication: Publication,
    pub(super) request_key: ArtifactKey,
    pub(super) analysis: Arc<PhotoAnalysis>,
    pub(super) access: CacheAccess,
    pub(super) disk: bool,
    pub(super) produced_here: bool,
    pub(super) transient: bool,
}

impl PreparedAnalysisJob {
    pub(super) fn shared_request(
        &self,
        scope: AnalysisScope,
        publication: &Publication,
    ) -> ArtifactRequest {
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

    /// Never join an in-flight producer. A Base request may reuse Full without a Base↔Full cycle.
    pub(in crate::session::analysis) fn probe_cached_outcome(
        &self,
        scope: AnalysisScope,
        allow_disk: bool,
        stashed: Option<&crate::session_state::StashedAnalysis>,
    ) -> Result<Option<PreparedAnalysisOutcome>> {
        if self.force || !scope.satisfies(self.scope) {
            return Ok(None);
        }
        let Ok(mut publication) = self.publication(scope) else {
            return Ok(None);
        };
        let request = self.shared_request(scope, &publication);
        if !publication.version.legacy {
            let saved = stashed.filter(|(key, _)| *key == request.key);
            let ready = saved.map(|(_, analysis)| analysis.clone()).or_else(|| {
                let hit = shared_materials(&self.cache_hub)
                    .get_ready::<AnalysisMaterial>(&request).ok()??;
                (hit.lease.descriptor().producer != "fallback")
                    .then(|| hit.lease.material().analysis.clone())
            });
            if let Some(analysis) = ready {
                if publication.version.current()
                    && analysis.source_width == self.decoded.width
                    && analysis.source_height == self.decoded.height
                    && analysis.context.model == pm_ai::analyzer::MODEL_REVISION
                    && (!publication.needs_masks || cache_hub::has_usable_masks(&analysis))
                {
                    let result = self.outcome(publication, analysis, true, false)?;
                    trace::event("analysis_ready", || {
                        serde_json::json!({
                            "key": trace::hex(request.key.0),
                            "scope": format!("{scope:?}"),
                            "requested_scope": format!("{:?}", self.scope),
                            "access": "Hit",
                            "stashed": saved.is_some(),
                            "resident_bytes": analysis_resident_bytes(&result.analysis),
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
        if !allow_disk || (self.cache_store.is_none() && self.cache_dir.is_none()) {
            return Ok(None);
        }
        let read = Instant::now();
        let Some(analysis) = publication.read(self) else {
            return Ok(None);
        };
        publication.timings.cache_read_ms = read.elapsed().as_secs_f64() * 1000.;
        let result = self.outcome(publication, Arc::new(analysis), true, false)?;
        trace::event("analysis_ready", || {
            serde_json::json!({
                "key": trace::hex(request.key.0),
                "scope": format!("{scope:?}"),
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

    pub(super) fn node_cache_binding(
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
        let decoder = decoder_identity(&self.path);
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
        let blob_store = self.cache_store.as_ref().map(|store| {
            Arc::new(StoreNodeBlobAdapter(Arc::clone(store)))
                as Arc<dyn pm_ai::analyzer::AnalysisNodeBlobStore>
        });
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
        publication: &mut Publication,
        input: &mut pm_ai::analyzer::AnalysisInput<'_>,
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
        let (analysis, _, ms, unload_ms) = provider
            .clone()
            .run_analysis_op(input, None, AnalysisScope::Base)?;
        publication.timings.base_ms = ms;
        publication.timings.base_unload_ms = unload_ms;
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
    pub(super) fn acquire_base_material(
        &self,
        mut publication: Publication,
        subscriber: &RequestCancellation,
        input: &mut pm_ai::analyzer::AnalysisInput<'_>,
    ) -> Result<AcquiredBase, MaterialError> {
        let started = Instant::now();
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
            let read = Instant::now();
            let cached = publication.read(self);
            publication.timings.cache_read_ms = read.elapsed().as_secs_f64() * 1000.;
            disk = cached.is_some();
            let (analysis, fallback) = if let Some(a) = cached {
                (a, false)
            } else {
                trace::event("base_produce", || {
                    serde_json::json!({"key": trace::hex(request.key.0), "generation": generation})
                });
                self.produce_base(production, &mut publication, input)
                    .map_err(|e| production_error(e, production))?
            };
            let analysis = Arc::new(analysis);
            if fallback || !publication.version.current() {
                production.prevent_reuse();
            }
            let digest_started = Instant::now();
            let content_digest = self.cache_hub.analysis_component_digest_cached(&analysis);
            publication.timings.digest_ms = digest_started.elapsed().as_secs_f64() * 1000.0;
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
        publication.timings.base_acquire_ms = started.elapsed().as_secs_f64() * 1000.0;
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
}
