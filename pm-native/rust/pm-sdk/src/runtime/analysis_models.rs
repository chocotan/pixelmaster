//! Analysis's typed adapter over the same ModelManager used by retouch.

use super::{AcquireSlotOutcome, GlobalGpuBudgetCoordinator, ManagedModel, ModelKey, ModelManager};
use crate::{
    cache_hub::SessionCacheHub, execution::ArtifactKey, CancellationToken, ModelCatalogSnapshot,
    OperationStamp,
};
use anyhow::{ensure, Context, Result};
use pm_ai::analysis_models::{AnalysisModel, AnalysisModelKind, AnalysisModelProvider};
use pm_ai::portrait_trace as trace;
use serde_json::json;
use pm_render_contract::gpu_budget::{
    GpuAdmissionDecision, GpuBudgetCoordinator, GpuConsumerKind, GpuPriority, GpuReservationLease,
    GpuReservationRequest,
};
use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
};

const CPU_RESIDENT_BUDGET: u64 = 1536 * 1024 * 1024;

struct AnalysisSession {
    model: Option<AnalysisModel>,
    trace: Option<Arc<trace::SessionTrace>>,
    actual_ep: &'static str,
}
impl ManagedModel for AnalysisSession {
    const RECLAIM_HOOK_ID: &'static str = "analysis_model_pool";
    fn is_loaded(&self) -> bool {
        self.model.is_some()
    }
    fn is_cpu(&self) -> bool {
        self.matches_provider("cpu")
    }
    fn matches_provider(&self, ep: &str) -> bool {
        self.actual_ep.eq_ignore_ascii_case(ep)
    }
    fn unload(&mut self) {
        let started = trace::timer();
        self.model = None;
        if let Some(session) = self.trace.take() {
            trace::event("unload", || json!({"session_id":session.id, "model":session.kind.filename(), "unload_ms":trace::ms(started)}));
        }
    }
}

fn global_manager() -> Arc<ModelManager<AnalysisSession>> {
    static GLOBAL: OnceLock<Arc<ModelManager<AnalysisSession>>> = OnceLock::new();
    GLOBAL
        .get_or_init(|| Arc::new(ModelManager::default()))
        .clone()
}

pub(crate) fn unload_idle_analysis_models(gpu: &GlobalGpuBudgetCoordinator) -> usize {
    global_manager().unload_idle_models(gpu)
}

pub(crate) struct SharedAnalysisModels {
    directory: PathBuf,
    cpu: bool,
    fell_back: AtomicBool,
    manager: Arc<ModelManager<AnalysisSession>>,
    gpu: Arc<GlobalGpuBudgetCoordinator>,
    priority: GpuPriority,
    cancellation: Option<(CancellationToken, OperationStamp)>,
    production: Option<crate::execution::ProductionContext>,
}
impl SharedAnalysisModels {
    pub(crate) fn new(
        directory: PathBuf,
        cpu: bool,
        hub: Arc<SessionCacheHub>,
        priority: GpuPriority,
        cancellation: Option<(CancellationToken, OperationStamp)>,
    ) -> Arc<Self> {
        Arc::new(Self {
            directory,
            cpu,
            gpu: hub.gpu_coordinator(),
            fell_back: AtomicBool::new(false),
            manager: global_manager(),
            priority,
            cancellation,
            production: None,
        })
    }
    pub(crate) fn shared(directory: PathBuf, cpu: bool, hub: Arc<SessionCacheHub>, production: &crate::execution::ProductionContext) -> Arc<Self> {
        let mut provider = Self::new(directory, cpu, hub, production.priority(), None);
        Arc::get_mut(&mut provider).expect("new analysis provider").production = Some(production.clone());
        provider
    }
    pub(crate) fn fell_back(&self) -> bool {
        self.fell_back.load(Ordering::Acquire)
    }

    pub(crate) fn analyze(
        self: Arc<Self>,
        decoded: &pm_engine::DecodedImage,
    ) -> Result<(pm_ai::analyzer::PhotoAnalysis, f64, f64)> {
        self.analyze_with_scope(decoded, pm_ai::analyzer::AnalysisScope::Full)
    }

    pub(crate) fn analyze_with_scope(
        self: Arc<Self>,
        decoded: &pm_engine::DecodedImage,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Result<(pm_ai::analyzer::PhotoAnalysis, f64, f64)> {
        self.run_analysis_op(decoded, None, scope)
    }

    pub(crate) fn complete_body_shaping(
        self: Arc<Self>,
        decoded: &pm_engine::DecodedImage,
        base: &pm_ai::analyzer::PhotoAnalysis,
    ) -> Result<(pm_ai::analyzer::PhotoAnalysis, f64, f64)> {
        self.run_analysis_op(decoded, Some(base), pm_ai::analyzer::AnalysisScope::Full)
    }

    fn run_analysis_op(
        self: Arc<Self>,
        decoded: &pm_engine::DecodedImage,
        base: Option<&pm_ai::analyzer::PhotoAnalysis>,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Result<(pm_ai::analyzer::PhotoAnalysis, f64, f64)> {
        let _catalog = ModelCatalogSnapshot::capture()?.enter();
        let gpu = self.gpu.clone();
        let mut analyzer = crate::NativePhotoAnalyzer::with_provider(&self.directory, self.clone());
        trace::event("analysis_start", || json!({
            "priority":format!("{:?}",self.priority), "cpu_backend":self.cpu,
            "scope":format!("{:?}", scope), "upgrade_from_base": base.is_some(),
            "pm_ai_cpu":pm_ai::session::pm_ai_cpu_enabled(),
            "cuda_visible_devices":std::env::var("CUDA_VISIBLE_DEVICES").ok(),
            "selected_cuda_ordinal":pm_ai::session::active_cuda_device_id(),
            "budget_device":gpu.device_key().canonical_uuid_or_key(), "width":decoded.width, "height":decoded.height,
        }));
        let started = std::time::Instant::now();
        let result = match base {
            Some(base_analysis) => analyzer.complete_body_shaping(decoded, base_analysis),
            None => analyzer.analyze_with_scope(decoded, scope),
        };
        let analysis_ms = started.elapsed().as_secs_f64() * 1000.0;
        let started = std::time::Instant::now();
        // Keep warmed analysis sessions resident inside `ModelManager` so subsequent photos and
        // re-analyses avoid repeating ORT session creation and CUDA Run-0 cuDNN search; VRAM
        // pressure still evicts idle analysis sessions automatically via `GlobalGpuBudgetCoordinator`'s
        // `analysis_model_pool` reclaim hook. `PM_UNLOAD_ANALYSIS_AFTER_RUN=1` restores immediate unload.
        let unloaded = if std::env::var("PM_UNLOAD_ANALYSIS_AFTER_RUN").as_deref() == Ok("1") {
            unload_idle_analysis_models(&gpu)
        } else {
            0
        };
        let unload_ms = started.elapsed().as_secs_f64() * 1000.0;
        trace::event("analysis_finish", || json!({"analysis_ms":analysis_ms, "unload_ms":unload_ms,
            "scope":format!("{:?}", scope), "upgrade_from_base": base.is_some(),
            "unloaded":unloaded,"fell_back":self.fell_back(),"error":result.as_ref().err().map(|e|format!("{e:#}")),
            "face_count":result.as_ref().ok().map(|a|a.context.faces.len()),
            "slot_faces":result.as_ref().ok().map(|a|a.slot_faces)}));
        let analysis = result?;
        self.check()?;
        Ok((analysis, analysis_ms, unload_ms))
    }

    fn check(&self) -> Result<()> {
        if let Some(production) = &self.production {
            production.check_cancelled()?;
        }
        if let Some((token, stamp)) = &self.cancellation {
            token.check_stamp(stamp)?;
        }
        Ok(())
    }
}

fn model_key(
    kind: AnalysisModelKind,
    sha: [u8; 32],
    external: Option<[u8; 32]>,
    ep: &'static str,
    device: &str,
) -> ModelKey {
    let policy = kind.cuda_policy();
    let mut key = ModelKey::build_with_contract(
        kind.id(),
        sha,
        external,
        ep,
        if ep == "cpu" { "cpu" } else { device },
        "analysis",
        true,
    )
    .with_precision(policy.precision_label(ep));
    let mut options = key.session_options_hash.to_vec();
    options.extend_from_slice(b"analysis-level3-explicit-ep-v2");
    options.push(u8::from(policy.strict_fp32));
    options.extend_from_slice(&(kind.intra_threads(ep) as u64).to_le_bytes());
    options.extend_from_slice(pm_ai::session::ort_runtime_fingerprint().as_bytes());
    if ep == "cuda" {
        options.extend_from_slice(b"cuda:same-as-requested:max-workspace=");
        options.push(u8::from(policy.conv_max_workspace));
        options.extend_from_slice(b":tf32=");
        options.extend_from_slice(policy.tf32_label().as_bytes());
        options.extend_from_slice(b":search=");
        options.extend_from_slice(policy.conv_algo_label().as_bytes());
    }
    key.session_options_hash = pm_cache::sha256_bytes(&options);
    key
}

impl AnalysisModelProvider for SharedAnalysisModels {
    fn parallel_ready(&self) -> bool {
        if self.production.is_none() || std::thread::available_parallelism().is_ok_and(|n| n.get() < 2) {
            return false;
        }
        if self.cpu || pm_ai::session::pm_ai_cpu_enabled() {
            return true;
        }
        let (tier, sample) = self.gpu.resolved_tier();
        !tier.conservative_mode && sample.is_some_and(|s| s.free_bytes > tier.min_physical_free_bytes + (1 << 30))
    }

    fn with_model(
        &self,
        kind: AnalysisModelKind,
        run: &mut dyn FnMut(&mut AnalysisModel) -> Result<()>,
    ) -> Result<()> {
        self.check()?;
        let catalog = ModelCatalogSnapshot::capture()?;
        let _catalog = catalog.enter();
        let strict = kind.strict();
        let resolve = trace::timer();
        let Some(path) = kind.resolve(&self.directory).inspect_err(|e| {
            if !strict {
                self.fell_back.store(true, Ordering::Release);
            }
            trace::event("not_loaded", || json!({"model":kind.id(),"reason":"resolve_error","error":format!("{e:#}")}));
        })? else {
            return Ok(());
        };
        let path = &path;
        // resolve() verified the graph and all named initializers against this pinned release.
        let record = catalog.analysis_record(kind).context("missing analysis model release")?;
        let model_name = record.filename.as_str();
        let artifact = &record.artifact;
        let mut sha = [0; 32];
        ensure!(artifact.sha256.len() == 2 * sha.len(), "invalid graph SHA-256 for {model_name}");
        for (byte, pair) in sha.iter_mut().zip(artifact.sha256.as_bytes().chunks_exact(2)) {
            *byte = u8::from_str_radix(std::str::from_utf8(pair)?, 16)?;
        }
        let external = if artifact.external_data.is_empty() {
            None
        } else {
            Some(pm_cache::sha256_bytes(&serde_json::to_vec(&artifact.external_data)?))
        };
        let model_bytes = artifact.external_data.values().fold(artifact.bytes, |sum, data| {
            sum.saturating_add(data.bytes)
        });
        // Estimates are conservative admission inputs, not measured VRAM peaks.
        let resident_bytes = model_bytes
            .saturating_add(model_bytes / 2)
            .saturating_add(160 * 1024 * 1024);
        let providers = kind.providers(self.cpu);
        trace::event("model", || json!({"model":model_name,"strict":strict, "providers":providers,
            "manifest_id":record.id,"revision":record.source.revision,
            "sha256":artifact.sha256, "external_sha256":external.map(trace::hex),
            "model_bytes":model_bytes, "resolve_ms":trace::ms(resolve)}));
        let mut last_error = None;
        for (index, &ep) in providers.iter().enumerate() {
            let next_ep = providers.get(index + 1);
            self.check()?;
            let cpu = ep == "cpu";
            let mut key = model_key(
                kind,
                sha,
                external,
                ep,
                &self.gpu.device_key().canonical_uuid_or_key(),
            );
            key.session_options_hash = ArtifactKey::new(
                "analysis/session",
                1,
                &[
                    &key.session_options_hash,
                    record.id.as_bytes(),
                    model_name.as_bytes(),
                    record.source.revision.as_bytes(),
                ],
            ).0;
            let _work = crate::runtime::work_admission::admit_model(
                &self.gpu, model_name, resident_bytes.max(256 * 1024 * 1024),
                || self.production.as_ref().map_or(self.priority, |p| p.priority()),
                || self.check(),
            )?;
            let started = trace::timer();
            let acquisition = self.manager.acquire_or_begin_load_checked(
                &key,
                Arc::new(Mutex::new(None)),
                &self.gpu,
                &|| self.check(),
            )?;
            let pool_wait_ms = trace::ms(started);
            let request = GpuReservationRequest {
                consumer: GpuConsumerKind::Analysis,
                priority: self.production.as_ref().map_or(self.priority, |p| p.priority()),
                resident_bytes,
                verified_peak_workspace_bytes: None,
                fallback_workspace_bytes: resident_bytes.max(256 * 1024 * 1024),
                adds_model_session: matches!(&acquisition, AcquireSlotOutcome::LoadOwner(_)),
                allow_cpu_fallback: true,
                label: key.slot_label(),
            };
            let mut request = request;
            if !request.adds_model_session {
                request.resident_bytes = 0;
            }
            let started = trace::timer();
            let admission = if cpu {
                None
            } else {
                Some(match &acquisition {
                    AcquireSlotOutcome::LoadOwner(ticket) => ticket.reserve_gpu_slot(&request),
                    AcquireSlotOutcome::Hit { .. } => self.gpu.try_acquire(&request),
                })
            };
            let budget_ms = trace::ms(started);
            trace::event("admission", || json!({"model":model_name,"attempt_ep":ep,"pool_wait_ms":pool_wait_ms,
                "session_options_sha256":trace::hex(key.session_options_hash),
                "pool":if request.adds_model_session {"load_owner"} else {"hit"},
                "resident_bytes":request.resident_bytes,"fallback_workspace_bytes":request.fallback_workspace_bytes,
                "cpu_budget_bytes":CPU_RESIDENT_BUDGET,"budget_ms":budget_ms,
                "decision":admission.as_ref().map(|d|format!("{d:?}")).unwrap_or_else(||"cpu_no_gpu_request".into())}));
            let _workspace = match admission {
                None => None,
                Some(GpuAdmissionDecision::Granted { reservation_id }) => {
                    Some(GpuReservationLease::new(reservation_id, self.gpu.clone()))
                }
                Some(decision) => {
                    trace::event("fallback", || json!({"model":model_name,"attempt_ep":ep,"next_ep":next_ep,
                        "reason":"budget","decision":format!("{decision:?}")}));
                    last_error = Some(anyhow::anyhow!("analysis budget admission: {decision:?}"));
                    drop(acquisition);
                    continue;
                }
            };
            let (slot, lease) = match acquisition {
                AcquireSlotOutcome::Hit { slot, lease, .. } => (slot, lease),
                AcquireSlotOutcome::LoadOwner(ticket) => {
                    if cpu {
                        self.manager.trim_idle_cpu_to_budget(
                            CPU_RESIDENT_BUDGET.saturating_sub(resident_bytes),
                            &self.gpu,
                        );
                    }
                    let started = trace::timer();
                    // load_for_pool binds exactly one EP or fails; retries get their own key.
                    let loaded = kind.load_for_pool(path, ep);
                    let create_ms = trace::ms(started);
                    trace::event("create", || json!({"model":model_name,"attempt_ep":ep,"create_ms":create_ms,
                        "ok":loaded.is_ok(),"session_id":loaded.as_ref().ok().and_then(|(_,t)|t.as_ref().map(|t|t.id))}));
                    self.check()?;
                    match loaded {
                        Ok((model, trace)) => {
                            ensure!(
                                kind.resolve(&self.directory)?.as_ref() == Some(path),
                                "analysis model changed during load"
                            );
                            let slot = ticket.slot().clone();
                            *slot
                                .lock()
                                .map_err(|_| anyhow::anyhow!("analysis model lock poisoned"))? =
                                Some(AnalysisSession {
                                    model: Some(model),
                                    trace,
                                    actual_ep: ep,
                                });
                            let lease = ticket.finish_running_checked(resident_bytes, cpu)?;
                            (slot, lease)
                        }
                        Err(error) => {
                            trace::event("fallback", || json!({"model":model_name, "attempt_ep":ep, "next_ep":next_ep,
                                "reason":"load_failed", "error":format!("{error:#}")}));
                            last_error = Some(error);
                            continue;
                        }
                    }
                }
            };
            let result = (|| {
                self.check()?;
                let started = trace::timer();
                let mut guard = loop {
                    match slot.try_lock() {
                        Ok(guard) => break guard,
                        Err(std::sync::TryLockError::Poisoned(_)) => {
                            anyhow::bail!("analysis model lock poisoned")
                        }
                        Err(std::sync::TryLockError::WouldBlock) => {
                            self.check()?;
                            std::thread::park_timeout(std::time::Duration::from_millis(10));
                        }
                    }
                };
                self.check()?;
                let lock_wait_ms = trace::ms(started);
                let session = guard.as_mut().context("leased analysis model was unloaded")?;
                let fallback = session.actual_ep != providers[0];
                let model = session.model.as_mut().context("leased analysis model was unloaded")?;
                let _trace_lease = session.trace.as_ref().map(|t| t.lease());
                let started = trace::timer();
                let result = run(model);
                let callback_ms = trace::ms(started);
                if fallback || (!strict && result.is_err()) {
                    self.fell_back.store(true, Ordering::Release);
                }
                trace::event("execute", || json!({"model":model_name, "session_ep":session.actual_ep,
                    "session_id":session.trace.as_ref().map(|t|t.id), "hot_hit":!request.adds_model_session,
                    "lock_wait_ms":lock_wait_ms,"callback_ms":callback_ms, "fallback":fallback,
                    "error":result.as_ref().err().map(|e|format!("{e:#}"))}));
                self.check()?;
                result
            })();
            drop(lease);
            self.manager
                .trim_idle_cpu_to_budget(CPU_RESIDENT_BUDGET, &self.gpu);
            return result;
        }
        self.check()?;
        trace::event("not_loaded", || json!({"model":model_name, "reason":"providers_exhausted",
            "strict":strict,"error":last_error.as_ref().map(|e|format!("{e:#}"))}));
        if strict {
            return Err(last_error.context("no analysis execution provider available")?);
        }
        self.fell_back.store(true, Ordering::Release);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn analysis_clients_share_manager_and_keys_separate_models_devices_providers_and_options() {
        assert!(Arc::ptr_eq(&global_manager(), &global_manager()));
        let kind = AnalysisModelKind::Scrfd;
        let key = model_key(kind, [1; 32], None, "cuda", "GPU-one");
        for changed in [
            model_key(kind, [2; 32], None, "cuda", "GPU-one"),
            model_key(kind, [1; 32], Some([3; 32]), "cuda", "GPU-one"),
            model_key(kind, [1; 32], None, "cuda", "GPU-two"),
            model_key(kind, [1; 32], None, "cpu", "GPU-one"),
            model_key(
                AnalysisModelKind::Landmark142,
                [1; 32],
                None,
                "cuda",
                "GPU-one",
            ),
        ] {
            assert_ne!(key, changed);
            assert_ne!(key.slot_label(), changed.slot_label());
        }
        let mut options = key.clone();
        options.session_options_hash[0] ^= 1;
        assert_ne!(key.slot_label(), options.slot_label());
        assert_eq!(
            model_key(kind, [1; 32], None, "cpu", "GPU-one"),
            model_key(kind, [1; 32], None, "cpu", "GPU-two")
        );
    }
}
