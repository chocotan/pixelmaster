//! Analysis's typed adapter over the same ModelManager used by retouch.

use super::{AcquireSlotOutcome, GlobalGpuBudgetCoordinator, ManagedModel, ModelKey, ModelManager};
use crate::{
    cache_hub::SessionCacheHub, execution::ArtifactKey, CancellationToken, ModelCatalogSnapshot,
    OperationStamp,
};
use anyhow::{ensure, Context, Result};
use pm_ai::analysis_models::{AnalysisModel, AnalysisModelKind, AnalysisModelProvider};
use pm_ai::portrait_trace as trace;
use pm_cache::FileStamp;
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
    kind: AnalysisModelKind,
    catalog: ModelCatalogSnapshot,
    model_path: PathBuf,
    file_stamp: FileStamp,
    external_stamps: Vec<(PathBuf, FileStamp)>,
    model: Option<AnalysisModel>,
    trace: Option<Arc<trace::SessionTrace>>,
    actual_ep: &'static str,
    post_load_arena: Option<pm_ai::session::CudaArenaStats>,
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

pub(crate) fn unload_idle_analysis_models_all() -> usize {
    crate::runtime::all_global_gpu_coordinators()
        .iter()
        .map(|gpu| global_manager().unload_idle_models(gpu))
        .sum()
}

pub(crate) fn unload_stale_device_generation_analysis_models(
    gpu: &GlobalGpuBudgetCoordinator,
) -> usize {
    global_manager().unload_stale_device_generation(gpu)
}

pub(crate) fn retire_idle_analysis_models(gpu: &GlobalGpuBudgetCoordinator) -> usize {
    let Ok(current) = ModelCatalogSnapshot::current_runtime() else {
        return 0;
    };
    let retired = global_manager().unload_idle_matching(gpu, |session| {
        current.retires_analysis(session.kind, &session.catalog)
            || FileStamp::from_path(&session.model_path).ok().as_ref() != Some(&session.file_stamp)
            || session.external_stamps.iter().any(|(ext_path, ext_stamp)| {
                FileStamp::from_path(ext_path).ok().as_ref() != Some(ext_stamp)
            })
    });
    if retired != 0 {
        trace::event("analysis_retire", || json!({"count":retired,
            "catalog":trace::hex(current.catalog_fingerprint())}));
    }
    retired
}

pub(crate) fn retire_idle_analysis_models_all() -> usize {
    crate::runtime::all_global_gpu_coordinators()
        .iter()
        .map(|gpu| retire_idle_analysis_models(gpu))
        .sum()
}

pub(crate) struct SharedAnalysisModels {
    directory: PathBuf,
    cpu: bool,
    fell_back: AtomicBool,
    manager: Arc<ModelManager<AnalysisSession>>,
    gpu: Arc<GlobalGpuBudgetCoordinator>,
    lock_dir: Option<PathBuf>,
    priority: GpuPriority,
    cancellation: Option<(CancellationToken, OperationStamp)>,
    production: Option<crate::execution::ProductionContext>,
    node_cache: Option<(
        Arc<pm_ai::analyzer::AnalysisNodeCache>,
        pm_ai::analyzer::AnalysisNodeCacheContext,
    )>,
}
impl SharedAnalysisModels {
    pub(crate) fn new(
        directory: PathBuf,
        cpu: bool,
        hub: Arc<SessionCacheHub>,
        priority: GpuPriority,
        cancellation: Option<(CancellationToken, OperationStamp)>,
    ) -> Arc<Self> {
        let gpu = hub.gpu_coordinator();
        let lock_dir = hub.gpu_lock_dir();
        Arc::new(Self {
            directory,
            cpu,
            gpu,
            lock_dir,
            fell_back: AtomicBool::new(false),
            manager: global_manager(),
            priority,
            cancellation,
            production: None,
            node_cache: None,
        })
    }
    pub(crate) fn shared(
        directory: PathBuf,
        cpu: bool,
        hub: Arc<SessionCacheHub>,
        production: &crate::execution::ProductionContext,
        node_cache: Option<(
            Arc<pm_ai::analyzer::AnalysisNodeCache>,
            pm_ai::analyzer::AnalysisNodeCacheContext,
        )>,
    ) -> Arc<Self> {
        let mut provider = Self::new(directory, cpu, hub, production.priority(), None);
        let inner = Arc::get_mut(&mut provider).expect("new analysis provider");
        inner.production = Some(production.clone());
        inner.node_cache = node_cache;
        provider
    }
    pub(crate) fn fell_back(&self) -> bool {
        self.fell_back.load(Ordering::Acquire)
    }

    pub(crate) fn analyze_with_scope(
        self: Arc<Self>,
        decoded: &pm_engine::DecodedImage,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Result<(pm_ai::analyzer::PhotoAnalysis, f64, f64)> {
        let mut input = pm_ai::analyzer::AnalysisInput::new(decoded);
        let (analysis, _, ms, unload_ms) = self.run_analysis_op(&mut input, None, scope)?;
        Ok((analysis, ms, unload_ms))
    }

    /// Passerby detection borrows only the person detector, even when pose is absent.
    pub(crate) fn detect_persons_shared(
        &self,
        rgb: &image::RgbImage,
    ) -> Result<Vec<pm_ai::person_detector::PersonBox>> {
        let mut out = None;
        self.with_model(AnalysisModelKind::PersonDetector, &mut |model| {
            let AnalysisModel::PersonDetector(detector) = model else {
                anyhow::bail!("expected person detector");
            };
            out = Some(detector.detect_for_removal(rgb)?);
            Ok(())
        })?;
        out.context("required person detector unavailable")
    }

    pub(crate) fn run_analysis_op(
        self: Arc<Self>,
        input: &mut pm_ai::analyzer::AnalysisInput<'_>,
        base: Option<&pm_ai::analyzer::PhotoAnalysis>,
        scope: pm_ai::analyzer::AnalysisScope,
    ) -> Result<(pm_ai::analyzer::PhotoAnalysis, bool, f64, f64)> {
        let decoded = input.decoded();
        let _catalog = ModelCatalogSnapshot::capture()?.enter();
        let gpu = self.gpu.clone();
        let mut analyzer = crate::NativePhotoAnalyzer::with_provider(&self.directory, self.clone());
        if let Some((cache, ctx)) = &self.node_cache {
            analyzer = analyzer.with_node_cache(Arc::clone(cache), ctx.clone());
        }
        trace::event("analysis_start", || json!({
            "priority":format!("{:?}",self.priority), "cpu_backend":self.cpu,
            "scope":format!("{:?}", scope), "upgrade_from_base": base.is_some(),
            "pm_ai_cpu":pm_ai::session::pm_ai_cpu_enabled(),
            "cuda_visible_devices":std::env::var("CUDA_VISIBLE_DEVICES").ok(),
            "selected_cuda_ordinal":pm_ai::session::active_cuda_device_id(),
            "budget_device":gpu.device_key().canonical_uuid_or_key(), "width":decoded.width, "height":decoded.height,
        }));
        let started = std::time::Instant::now();
        let result = analyzer.run_plan(input, scope, base);
        let analysis_ms = started.elapsed().as_secs_f64() * 1000.0;
        let started = std::time::Instant::now();
        // Base already contains the expensive masks and poses; Full reuses those results.
        let constrained_export = (self.priority == GpuPriority::ExportActive && {
            let (tier, _) = gpu.resolved_tier();
            tier.conservative_mode || tier.total_vram_bytes < 11 << 30
        }) || (gpu.export_active() && gpu.export_vram_plan().proactive_evict);
        let unloaded = if std::env::var("PM_UNLOAD_ANALYSIS_AFTER_RUN").as_deref() == Ok("1")
            || constrained_export
        {
            unload_idle_analysis_models_all().max(unload_idle_analysis_models(&gpu))
        } else {
            let heavy = self.manager.unload_idle_matching(&gpu, |s| {
                !s.is_cpu() && matches!(s.kind, AnalysisModelKind::BodyParser
                    | AnalysisModelKind::PersonDetector | AnalysisModelKind::Pose
                    | AnalysisModelKind::FaceParser)
            });
            heavy + retire_idle_analysis_models_all().max(retire_idle_analysis_models(&gpu))
        };
        let unload_ms = started.elapsed().as_secs_f64() * 1000.0;
        trace::event("analysis_finish", || json!({"analysis_ms":analysis_ms, "unload_ms":unload_ms,
            "scope":format!("{:?}", scope), "upgrade_from_base": base.is_some(),
            "unloaded":unloaded,"fell_back":self.fell_back(),"error":result.as_ref().err().map(|e|format!("{e:#}")),
            "face_count":result.as_ref().ok().map(|(a, _)|a.context.faces.len()),
            "slot_faces":result.as_ref().ok().map(|(a, _)|a.slot_faces().to_vec())}));
        let (analysis, reused_base) = result?;
        self.check()?;
        Ok((analysis, reused_base, analysis_ms, unload_ms))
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

// Enforced per-session CUDA arena ceilings, not calibration samples. The arena can
// retain scratch after Run, so its entire limit stays charged until slot eviction.
fn cuda_arena_limit(kind: AnalysisModelKind) -> usize {
    use AnalysisModelKind::*;
    let mib = match kind {
        BodyParser => 2048,
        // Keep both landmark heads and pose resident through the second body pass.
        Landmark142 | LandmarkExt52 | BodyCondition => 128,
        Pose | PersonDetector | Scrfd | FaceSmoothFlow => 256,
        FaceParser | BodyShaping | BodyShapingLocal => 512,
    };
    mib * 1024 * 1024
}

/// Bounded transient workspace estimate for non-CUDA GPU providers (CoreML / DirectML) that do
/// not expose CUDA BFC arena stats for dynamic peak calibration.
fn non_cuda_workspace_estimate(kind: AnalysisModelKind) -> u64 {
    let mib = match kind {
        AnalysisModelKind::FaceParser | AnalysisModelKind::BodyParser => 384,
        _ => 256,
    };
    mib * 1024 * 1024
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
        options.extend_from_slice(b"cuda:private-arena:v1");
        options.extend_from_slice(&(cuda_arena_limit(kind) as u64).to_le_bytes());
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

// Calibration covers the entire adapter input contract, not just one observed crop.
// SCRFD can use any stride-32 canvas up to 640 on either axis, including its second pass.
fn workspace_shape_bound(kind: AnalysisModelKind) -> &'static str {
    use AnalysisModelKind::*;
    match kind {
        Scrfd => "analysis-v1:1x3x[32:32:640]x[32:32:640]",
        Landmark142 => "analysis-v1:1x3x192x192",
        LandmarkExt52 => "analysis-v1:1x3x128x128",
        PersonDetector => "analysis-v1:1x3x640x640",
        // ONNX profile tracks the inference microbatch, never the logical owner count.
        Pose => {
            const _: () = assert!(pm_ai::pose::POSE_MICROBATCH == 4);
            "analysis-v1:[1:4]x3x256x192"
        },
        BodyParser => "analysis-v1:1x3x1024x768",
        BodyShapingLocal => "analysis-v1:1x3x512x384",
        FaceParser => "analysis-v1:1x3x512x512",
        FaceSmoothFlow => "analysis-v2:1x4x512x512",
        BodyCondition => "analysis-v1:1x3x96x96",
        BodyShaping => "analysis-v1:1x3x256x256+1x14x256x256+1i64",
    }
}

/// Separate host<->device staging transfer bytes for one batch-1 input+output tensor exchange.
fn estimated_transfer_bytes(kind: AnalysisModelKind) -> u64 {
    use AnalysisModelKind::*;
    const MIB: u64 = 1024 * 1024;
    match kind {
        Scrfd | PersonDetector => 6 * MIB,
        Pose => 4 * MIB,
        Landmark142 | LandmarkExt52 | BodyCondition => MIB,
        BodyParser => 48 * MIB,
        FaceParser => 24 * MIB,
        FaceSmoothFlow => 8 * MIB,
        BodyShaping => 6 * MIB,
        BodyShapingLocal => 16 * MIB,
    }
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
                pm_ai::analyzer::mark_current_node_fallback();
            }
            trace::event("not_loaded", || json!({"model":kind.id(),"reason":"resolve_error","error":format!("{e:#}")}));
        })? else {
            return Ok(());
        };
        let path = &path;
        let stamp = FileStamp::from_path(path)
            .with_context(|| format!("stat analysis model {}", path.display()))?;
        let sha = stamp.digest();
        let record = catalog.analysis_record(kind);
        let model_name = record.map_or_else(|| kind.filename(), |r| r.filename.as_str());
        let manifest_id = record.map_or_else(|| kind.id(), |r| r.id.as_str());
        let revision = record.map_or("local", |r| r.source.revision.as_str());
        let mut ext_paths: std::collections::BTreeMap<String, PathBuf> =
            std::collections::BTreeMap::new();
        if let Some(rec) = record {
            for name in rec.artifact.external_data.keys() {
                let candidate = path.with_file_name(name);
                if candidate.is_file() {
                    ext_paths.insert(name.clone(), candidate);
                }
            }
        }
        if let Some(ext) = crate::cache_hub::external_weights_candidate(path) {
            if let Some(name) = ext.file_name().and_then(|s| s.to_str()) {
                ext_paths.entry(name.to_string()).or_insert(ext);
            }
        }
        let mut model_bytes = stamp.byte_len;
        let mut external_stamps = Vec::with_capacity(ext_paths.len());
        let external = if ext_paths.is_empty() {
            None
        } else {
            let mut ext_entries = Vec::with_capacity(ext_paths.len());
            for (name, ext_path) in &ext_paths {
                let ext_stamp = FileStamp::from_path(ext_path).with_context(|| {
                    format!("stat analysis external weights {}", ext_path.display())
                })?;
                model_bytes = model_bytes.saturating_add(ext_stamp.byte_len);
                ext_entries.push((name.as_str(), ext_stamp.digest()));
                external_stamps.push((ext_path.clone(), ext_stamp));
            }
            Some(pm_cache::sha256_bytes(&serde_json::to_vec(&ext_entries)?))
        };
        let host_estimate = model_bytes
            .saturating_add(model_bytes / 2)
            .saturating_add(160 * 1024 * 1024);
        let targets = crate::runtime::ordered_execution_targets(
            Arc::clone(&self.gpu),
            self.lock_dir.clone(),
            self.cpu,
        );
        let first_ep = targets.first().map(|t| t.ep()).unwrap_or("cpu");
        let target_labels: Vec<String> = targets.iter().map(|t| t.display_label()).collect();
        trace::event("model", || json!({"model":model_name,"strict":strict, "providers":target_labels,
            "manifest_id":manifest_id,"revision":revision,
            "sha256":trace::hex(sha), "external_sha256":external.map(trace::hex),
            "model_bytes":model_bytes, "resolve_ms":trace::ms(resolve)}));
        let mut last_error = None;
        let mut deterministic_ep_fallback = false;
        for (index, target) in targets.iter().enumerate() {
            let ep = target.ep();
            let gpu = target.gpu();
            let target_label = target.display_label();
            let next_target = targets.get(index + 1).map(|t| t.display_label());
            let mut device_loss_retried = false;
            let mut exclusive_waits = 0usize;
            loop {
                self.check()?;
                let cpu = target.is_cpu();
                let arena = (ep == "cuda").then(|| {
                    let base = cuda_arena_limit(kind);
                    let max_arena = gpu
                        .resolved_tier()
                        .0
                        .session_resident_cap_bytes
                        .saturating_sub(128 << 20) as usize;
                    let limit = base.min(max_arena.max(1));
                    pm_ai::session::cuda_memory_limit_bytes().map_or(limit, |cap| limit.min(cap))
                });
                // Keep a separate allowance for driver/library allocations outside the ORT arena.
                let resident_bytes = arena.map_or(host_estimate, |limit| limit as u64 + (128 << 20));
                let transfer_bytes = if cpu { 0 } else { estimated_transfer_bytes(kind) };
                let mut key = model_key(
                    kind,
                    sha,
                    external,
                    ep,
                    target.device_uuid(),
                );
                key.session_options_hash = ArtifactKey::new(
                    "analysis/session",
                    1,
                    &[
                        &key.session_options_hash,
                        &(arena.unwrap_or_default() as u64).to_le_bytes(),
                        manifest_id.as_bytes(),
                        model_name.as_bytes(),
                        revision.as_bytes(),
                    ],
                ).0;
                let label = key.slot_label();
                let shape_bound = workspace_shape_bound(kind);
                let generation = gpu.device_generation();
                let verified_peak_workspace_bytes = if cpu {
                    None
                } else {
                    gpu.verified_shape_peak_for_generation(generation, &label, shape_bound)
                };
                let fallback_workspace_bytes = if arena.is_some() {
                    256 << 20
                } else if !cpu {
                    non_cuda_workspace_estimate(kind)
                } else {
                    0
                };
                if !cpu && verified_peak_workspace_bytes.is_none() && fallback_workspace_bytes == 0 {
                    trace::event("fallback", || json!({"model":model_name,"attempt_ep":ep,
                        "device":target_label,"next_ep":next_target,"reason":"unbounded_workspace"}));
                    last_error = Some(anyhow::anyhow!("{model_name}: no workspace bound for {target_label}"));
                    break;
                }
                // Wait before taking a pool ticket; contention is not an EP failure.
                let work = crate::runtime::work_admission::admit_model(
                    gpu, model_name, cpu, verified_peak_workspace_bytes, fallback_workspace_bytes,
                    || self.production.as_ref().map_or((self.priority, None, None), |p| p.scheduling_interest()),
                    || self.check(),
                )?;
                let started = trace::timer();
                let acquisition = match self.manager.acquire_or_begin_load_checked(
                    &key,
                    Arc::new(Mutex::new(None)),
                    gpu,
                    &|| self.check(),
                ) {
                    Ok(acq) => acq,
                    Err(error) if !cpu && (gpu.device_generation() != generation
                        || pm_ai::session::is_cuda_device_loss_message(&format!("{error:#}"))) =>
                    {
                        drop(work);
                        if gpu.device_generation() == generation {
                            gpu.device_lost();
                        }
                        let evicted = self.manager.unload_stale_device_generation(gpu);
                        if !device_loss_retried {
                            device_loss_retried = true;
                            trace::event("device_loss_recovery", || json!({
                                "model": model_name, "phase": "acquire", "device": target_label, "attempt": 1,
                                "old_generation": generation, "new_generation": gpu.device_generation(),
                                "evicted_stale_slots": evicted, "reason": format!("{error:#}"),
                            }));
                            continue;
                        }
                        if let Some(next) = &next_target {
                            eprintln!("[pm-sdk] analysis '{model_name}' {target_label} device lost, degrading to {next}: {error:#}");
                            trace::event("device_loss_fallback", || json!({
                                "model": model_name, "phase": "acquire", "device": target_label, "next_target": next,
                                "old_generation": generation, "new_generation": gpu.device_generation(),
                                "error": format!("{error:#}"),
                            }));
                            last_error = Some(error);
                            break;
                        }
                        trace::event("device_loss_terminal", || json!({
                            "model": model_name, "phase": "acquire", "device": target_label,
                            "old_generation": generation, "new_generation": gpu.device_generation(),
                            "error": format!("{error:#}"),
                        }));
                        return Err(error.context("analysis device lost during recovery retry"));
                    }
                    Err(error) => return Err(error),
                };
                let pool_wait_ms = trace::ms(started);
                if !cpu && gpu.device_generation() != generation {
                    drop(acquisition);
                    drop(work);
                    let evicted = self.manager.unload_stale_device_generation(gpu);
                    if !device_loss_retried {
                        device_loss_retried = true;
                        trace::event("device_loss_recovery", || json!({
                            "model": model_name, "phase": "post_acquire", "device": target_label, "attempt": 1,
                            "old_generation": generation, "new_generation": gpu.device_generation(),
                            "evicted_stale_slots": evicted,
                        }));
                        continue;
                    }
                    if let Some(next) = &next_target {
                        eprintln!("[pm-sdk] analysis '{model_name}' {target_label} device generation lost, degrading to {next}");
                        trace::event("device_loss_fallback", || json!({
                            "model": model_name, "phase": "post_acquire", "device": target_label, "next_target": next,
                            "old_generation": generation, "new_generation": gpu.device_generation(),
                        }));
                        last_error = Some(anyhow::anyhow!("device lost during recovery retry for {model_name} on {target_label}"));
                        break;
                    }
                    trace::event("device_loss_terminal", || json!({
                        "model": model_name, "phase": "post_acquire", "device": target_label,
                        "old_generation": generation, "new_generation": gpu.device_generation(),
                    }));
                    anyhow::bail!("device lost during recovery retry for {model_name}");
                }
                let mut request = GpuReservationRequest {
                    consumer: GpuConsumerKind::Analysis,
                    priority: self.production.as_ref().map_or(self.priority, |p| p.priority()),
                    resident_bytes,
                    verified_peak_workspace_bytes,
                    fallback_workspace_bytes,
                    adds_model_session: matches!(&acquisition, AcquireSlotOutcome::LoadOwner(_)),
                    allow_cpu_fallback: true,
                    label: label.clone(),
                };
                if !request.adds_model_session {
                    request.resident_bytes = 0;
                }
                let started = trace::timer();
                let admission = if cpu {
                    None
                } else {
                    Some(match &acquisition {
                        AcquireSlotOutcome::LoadOwner(ticket) => {
                            ticket.reserve_gpu_slot_with_transfer(&request, transfer_bytes)
                        }
                        AcquireSlotOutcome::Hit { .. } => {
                            gpu.try_acquire_with_transfer(&request, transfer_bytes)
                        }
                    })
                };
                let budget_ms = trace::ms(started);
                trace::event("admission", || json!({"model":model_name,"attempt_ep":ep,"device":target_label,"pool_wait_ms":pool_wait_ms,
                    "session_options_sha256":trace::hex(key.session_options_hash),
                    "slot":request.label,"shape_bound":shape_bound,"verified_peak_workspace_bytes":verified_peak_workspace_bytes,
                    "session_arena_limit":arena,"transfer_bytes":transfer_bytes,"device_generation":generation,
                    "pool":if request.adds_model_session {"load_owner"} else {"hit"},
                    "resident_bytes":request.resident_bytes,"fallback_workspace_bytes":request.fallback_workspace_bytes,
                    "cpu_budget_bytes":CPU_RESIDENT_BUDGET,"budget_ms":budget_ms,
                    "decision":admission.as_ref().map(|d|format!("{d:?}")).unwrap_or_else(||"cpu_no_gpu_request".into())}));
                let workspace = match admission {
                    None => None,
                    Some(GpuAdmissionDecision::Granted { reservation_id }) => {
                        Some(GpuReservationLease::new(reservation_id, gpu.clone()))
                    }
                    Some(decision) => {
                        drop(acquisition);
                        drop(work);
                        let exclusive_contention = !cpu
                            && matches!(
                                &decision,
                                GpuAdmissionDecision::DegradeToCpu { reason }
                                    | GpuAdmissionDecision::Rejected { reason }
                                    if reason.contains("requires exclusive execution")
                            );
                        if exclusive_contention && exclusive_waits < 3
                            && gpu.wait_until_exclusive_clear(
                                std::time::Duration::from_secs(2),
                                || self.check(),
                            )?
                        {
                            exclusive_waits += 1;
                            continue;
                        }
                        if !cpu && gpu.device_generation() != generation && !device_loss_retried {
                            let evicted = self.manager.unload_stale_device_generation(gpu);
                            device_loss_retried = true;
                            trace::event("device_loss_recovery", || json!({
                                "model": model_name, "phase": "admission", "device": target_label, "attempt": 1,
                                "old_generation": generation, "new_generation": gpu.device_generation(),
                                "evicted_stale_slots": evicted,
                            }));
                            continue;
                        }
                        if matches!(decision, GpuAdmissionDecision::DegradeToCpu { .. })
                            && next_target.is_some()
                        {
                            // Budget-planned degradation to CPU ORT executes the exact same
                            // FP32 ONNX graph deterministically; do not poison exact export
                            // with a transient fallback failure when physical VRAM is constrained.
                            deterministic_ep_fallback = true;
                        }
                        if let Some(next) = &next_target {
                            eprintln!(
                                "[pm-sdk] analysis '{model_name}' {target_label} budget rejected, degrading to {next}: {decision:?}"
                            );
                        }
                        trace::event("fallback", || json!({"model":model_name,"attempt_ep":ep,"device":target_label,"next_ep":next_target,
                            "reason":"budget","decision":format!("{decision:?}")}));
                        last_error = Some(anyhow::anyhow!("analysis budget admission on {target_label}: {decision:?}"));
                        break;
                    }
                };
                let cuda_dev = if ep == "cuda" && arena.is_some() {
                    target.cuda_device_id().or_else(pm_ai::session::active_cuda_device_id)
                } else {
                    None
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
                        // load_with_device_and_arena_limit binds exactly one EP/device or fails.
                        let loaded = kind.load_with_device_and_arena_limit(
                            path,
                            ep,
                            target.cuda_device_id(),
                            arena,
                        );
                        let create_ms = trace::ms(started);
                        trace::event("create", || json!({"model":model_name,"attempt_ep":ep,"device":target_label,"create_ms":create_ms,
                            "ok":loaded.is_ok(),"session_id":loaded.as_ref().ok().and_then(|(_,t)|t.as_ref().map(|t|t.id))}));
                        self.check()?;
                        match loaded {
                            Ok((model, trace)) => {
                                let post_stamp = FileStamp::from_path(path).with_context(|| {
                                    format!("stat analysis model {} after load", path.display())
                                })?;
                                let external_unchanged = external_stamps.iter().all(|(ext_path, ext_stamp)| {
                                    FileStamp::from_path(ext_path).ok().as_ref() == Some(ext_stamp)
                                }) && crate::cache_hub::external_weights_candidate(path)
                                    .is_none_or(|ext| external_stamps.iter().any(|(p, _)| p == &ext));
                                ensure!(
                                    post_stamp == stamp && external_unchanged,
                                    "analysis model changed during load"
                                );
                                let post_load_arena =
                                    cuda_dev.and_then(|dev| model.cuda_arena_stats(dev).ok());
                                let slot = ticket.slot().clone();
                                *slot
                                    .lock()
                                    .map_err(|_| anyhow::anyhow!("analysis model lock poisoned"))? =
                                    Some(AnalysisSession {
                                        kind,
                                        catalog: catalog.clone(),
                                        model_path: path.to_path_buf(),
                                        file_stamp: stamp.clone(),
                                        external_stamps: external_stamps.clone(),
                                        model: Some(model),
                                        trace,
                                        actual_ep: ep,
                                        post_load_arena,
                                    });
                                match ticket.finish_running_checked(resident_bytes, cpu) {
                                    Ok(lease) => (slot, lease),
                                    Err(error) if !cpu && gpu.device_generation() != generation => {
                                        drop(workspace);
                                        drop(work);
                                        let evicted = self.manager.unload_stale_device_generation(gpu);
                                        if !device_loss_retried {
                                            device_loss_retried = true;
                                            trace::event("device_loss_recovery", || json!({
                                                "model": model_name, "phase": "publish", "device": target_label, "attempt": 1,
                                                "old_generation": generation, "new_generation": gpu.device_generation(),
                                                "evicted_stale_slots": evicted, "reason": format!("{error:#}"),
                                            }));
                                            continue;
                                        }
                                        if let Some(next) = &next_target {
                                            eprintln!("[pm-sdk] analysis '{model_name}' {target_label} publish lost device, degrading to {next}: {error:#}");
                                            trace::event("device_loss_fallback", || json!({
                                                "model": model_name, "phase": "publish", "device": target_label, "next_target": next,
                                                "old_generation": generation, "new_generation": gpu.device_generation(),
                                                "error": format!("{error:#}"),
                                            }));
                                            last_error = Some(error);
                                            break;
                                        }
                                        trace::event("device_loss_terminal", || json!({
                                            "model": model_name, "phase": "publish", "device": target_label,
                                            "old_generation": generation, "new_generation": gpu.device_generation(),
                                            "error": format!("{error:#}"),
                                        }));
                                        return Err(error.context("analysis device lost during recovery retry"));
                                    }
                                    Err(error) => return Err(error),
                                }
                            }
                            Err(error) => {
                                let is_dev_loss = !cpu
                                    && (gpu.device_generation() != generation
                                        || pm_ai::session::is_cuda_device_loss_message(&format!("{error:#}")));
                                drop(ticket);
                                drop(workspace);
                                drop(work);
                                if is_dev_loss {
                                    if gpu.device_generation() == generation {
                                        gpu.device_lost();
                                    }
                                    let evicted = self.manager.unload_stale_device_generation(gpu);
                                    if !device_loss_retried {
                                        device_loss_retried = true;
                                        trace::event("device_loss_recovery", || json!({
                                            "model": model_name, "phase": "load", "device": target_label, "attempt": 1,
                                            "old_generation": generation, "new_generation": gpu.device_generation(),
                                            "evicted_stale_slots": evicted, "reason": format!("{error:#}"),
                                        }));
                                        continue;
                                    }
                                    if let Some(next) = &next_target {
                                        eprintln!("[pm-sdk] analysis '{model_name}' {target_label} load lost device, degrading to {next}: {error:#}");
                                        trace::event("device_loss_fallback", || json!({
                                            "model": model_name, "phase": "load", "device": target_label, "next_target": next,
                                            "old_generation": generation, "new_generation": gpu.device_generation(),
                                            "error": format!("{error:#}"),
                                        }));
                                        last_error = Some(error);
                                        break;
                                    }
                                    trace::event("device_loss_terminal", || json!({
                                        "model": model_name, "phase": "load", "device": target_label,
                                        "old_generation": generation, "new_generation": gpu.device_generation(),
                                        "error": format!("{error:#}"),
                                    }));
                                    return Err(error.context("analysis CUDA device lost during recovery retry"));
                                }
                                if is_deterministic_ep_load_fallback(
                                    ep,
                                    next_target.is_some(),
                                    &format!("{error:#}"),
                                ) {
                                    // Platform/GPU EP (CoreML/DirectML/CUDA) deterministically rejected this
                                    // ONNX graph/op (non-OOM, non-device-loss); clean CPU FP32 execution is
                                    // deterministic, not transient, so RAM/disk analysis caches stay reusable.
                                    deterministic_ep_fallback = true;
                                }
                                if let Some(next) = &next_target {
                                    eprintln!(
                                        "[pm-sdk] analysis '{model_name}' {target_label} load failed, degrading to {next}: {error:#}"
                                    );
                                }
                                trace::event("fallback", || json!({"model":model_name, "attempt_ep":ep, "device":target_label, "next_ep":next_target,
                                    "reason":"load_failed", "error":format!("{error:#}")}));
                                last_error = Some(error);
                                break;
                            }
                        }
                    }
                };
                let mut observed_device_loss = false;
                let mut observed_gpu_degrade = false;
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
                    let fallback = session.actual_ep != first_ep;
                    let post_load_arena = session.post_load_arena;
                    let session_ep = session.actual_ep;
                    let session_id = session.trace.as_ref().map(|t| t.id);
                    let model = session.model.as_mut().context("leased analysis model was unloaded")?;
                    let before_allocs = cuda_dev
                        .and_then(|dev| model.cuda_arena_stats(dev).ok())
                        .map(|s| s.num_allocs);
                    let _trace_lease = session.trace.as_ref().map(|t| t.lease());
                    let started = trace::timer();
                    let result = run(model);
                    let callback_ms = trace::ms(started);
                    if !cpu {
                        let gen_changed = gpu.device_generation() != generation;
                        let err_msg = result.as_ref().err().map(|e| format!("{e:#}"));
                        let err_dev_loss = err_msg.as_deref().is_some_and(
                            pm_ai::session::is_cuda_device_loss_message,
                        );
                        let err_gpu_fail = !err_dev_loss
                            && next_target.is_some()
                            && result
                                .as_ref()
                                .err()
                                .is_some_and(|e| !e.is::<crate::SdkCancellation>())
                            && err_msg
                                .as_deref()
                                .is_some_and(pm_ai::session::is_gpu_provider_failure_message);
                        if gen_changed || err_dev_loss {
                            observed_device_loss = true;
                        } else if err_gpu_fail {
                            observed_gpu_degrade = true;
                            session.model = None;
                        } else if result.is_ok() {
                            // Genuine ORT private CUDA BFC arena peak calibration:
                            // requires actual CUDA allocations during this run and full shape-bound coverage.
                            if let (Some(dev), Some(before)) = (cuda_dev, before_allocs) {
                                if model.covered_shape_bound() {
                                    if let Ok(after) = model.cuda_arena_stats(dev) {
                                        let delta_allocs = after.num_allocs.saturating_sub(before);
                                        if delta_allocs > 0 {
                                            let baseline_in_use =
                                                post_load_arena.map_or(0, |b| b.in_use_bytes);
                                            let arena_peak = after
                                                .max_in_use_bytes
                                                .max(after.total_allocated_bytes);
                                            let workspace_delta =
                                                arena_peak.saturating_sub(baseline_in_use);
                                            let observed_workspace =
                                                workspace_delta.max(after.max_alloc_size_bytes);
                                            if observed_workspace > 0 {
                                                let recorded = gpu
                                                    .record_verified_shape_peak_for_generation(
                                                        generation,
                                                        &request.label,
                                                        shape_bound,
                                                        observed_workspace,
                                                        "ort_cuda_arena_stats",
                                                    );
                                                trace::event("cuda_calibrate", || json!({
                                                    "model": model_name,
                                                    "slot": request.label,
                                                    "shape_bound": shape_bound,
                                                    "batch": 1,
                                                    "device": target_label,
                                                    "device_generation": generation,
                                                    "cuda_device": dev,
                                                    "baseline_in_use": baseline_in_use,
                                                    "after_max_in_use": after.max_in_use_bytes,
                                                    "after_total_allocated": after.total_allocated_bytes,
                                                    "after_max_alloc_size": after.max_alloc_size_bytes,
                                                    "delta_allocs": delta_allocs,
                                                    "verified_peak_workspace_bytes": observed_workspace,
                                                    "recorded": recorded,
                                                    "source": "ort_cuda_arena_stats",
                                                }));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let transient_fallback = fallback && !deterministic_ep_fallback;
                    if !observed_device_loss
                        && !observed_gpu_degrade
                        && (transient_fallback || (!strict && result.is_err()))
                    {
                        self.fell_back.store(true, Ordering::Release);
                        pm_ai::analyzer::mark_current_node_fallback();
                    }
                    trace::event("execute", || json!({"model":model_name, "session_ep":session_ep,
                        "device":target_label, "session_id":session_id, "hot_hit":!request.adds_model_session,
                        "lock_wait_ms":lock_wait_ms,"callback_ms":callback_ms, "fallback":fallback,
                        "device_loss":observed_device_loss, "gpu_degrade":observed_gpu_degrade,
                        "error":result.as_ref().err().map(|e|format!("{e:#}"))}));
                    self.check()?;
                    result
                })();
                drop(lease);
                drop(workspace);
                drop(work);
                if observed_device_loss {
                    if gpu.device_generation() == generation {
                        gpu.device_lost();
                    }
                    let evicted = self.manager.unload_stale_device_generation(gpu);
                    if !device_loss_retried {
                        device_loss_retried = true;
                        trace::event("device_loss_recovery", || json!({
                            "model": model_name, "phase": "execute", "device": target_label, "attempt": 1,
                            "old_generation": generation, "new_generation": gpu.device_generation(),
                            "evicted_stale_slots": evicted,
                            "reason": result.as_ref().err().map(|e| format!("{e:#}")),
                        }));
                        continue;
                    }
                    if let Some(next) = &next_target {
                        let reason = result
                            .as_ref()
                            .err()
                            .map(|e| format!("{e:#}"))
                            .unwrap_or_else(|| "device generation changed".into());
                        eprintln!(
                            "[pm-sdk] analysis '{model_name}' {target_label} execution lost device, degrading to {next}: {reason}"
                        );
                        trace::event("device_loss_fallback", || json!({
                            "model": model_name, "phase": "execute", "device": target_label, "next_target": next,
                            "old_generation": generation, "new_generation": gpu.device_generation(),
                            "error": reason,
                        }));
                        last_error = Some(result.err().unwrap_or_else(|| {
                            anyhow::anyhow!("analysis device generation lost on {target_label}")
                        }));
                        break;
                    }
                    trace::event("device_loss_terminal", || json!({
                        "model": model_name, "phase": "execute", "device": target_label,
                        "old_generation": generation, "new_generation": gpu.device_generation(),
                        "error": result.as_ref().err().map(|e| format!("{e:#}")),
                    }));
                    return match result {
                        Err(err) => Err(err.context("analysis CUDA device lost during recovery retry")),
                        Ok(()) => Err(anyhow::anyhow!(
                            "analysis device generation lost during recovery retry for {model_name}"
                        )),
                    };
                }
                if observed_gpu_degrade {
                    let _ = self.manager.unload_idle_matching(gpu, |s| !s.is_loaded());
                    if let Err(err) = result {
                        if matches!(ep, "coreml" | "directml")
                            && next_target.is_some()
                            && !pm_ai::session::is_cuda_oom_message(&format!("{err:#}"))
                        {
                            deterministic_ep_fallback = true;
                        }
                        if let Some(next) = &next_target {
                            eprintln!(
                                "[pm-sdk] analysis '{model_name}' {target_label} execution failed, degrading to {next}: {err:#}"
                            );
                        }
                        trace::event("fallback", || json!({
                            "model": model_name, "attempt_ep": ep, "device": target_label,
                            "next_ep": next_target, "reason": "execute_failed", "error": format!("{err:#}"),
                        }));
                        last_error = Some(err);
                        break;
                    }
                }
                self.manager
                    .trim_idle_cpu_to_budget(CPU_RESIDENT_BUDGET, &self.gpu);
                return result;
            }
        }
        self.check()?;
        trace::event("not_loaded", || json!({"model":model_name, "reason":"providers_exhausted",
            "strict":strict,"error":last_error.as_ref().map(|e|format!("{e:#}"))}));
        if strict {
            return Err(last_error.context("no analysis execution provider available")?);
        }
        self.fell_back.store(true, Ordering::Release);
        pm_ai::analyzer::mark_current_node_fallback();
        Ok(())
    }
}

fn is_deterministic_ep_load_fallback(
    ep: &str,
    has_next_target: bool,
    error_message: &str,
) -> bool {
    matches!(ep, "coreml" | "directml" | "cuda")
        && has_next_target
        && !pm_ai::session::is_cuda_oom_message(error_message)
        && !pm_ai::session::is_cuda_device_loss_message(error_message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_cuda_load_fallback_does_not_mark_transient_unless_oom_or_device_loss() {
        assert!(is_deterministic_ep_load_fallback(
            "cuda",
            true,
            "Failed to load model with CUDAExecutionProvider: unsupported op/node"
        ));
        assert!(is_deterministic_ep_load_fallback(
            "coreml",
            true,
            "CoreML graph rejected"
        ));
        assert!(is_deterministic_ep_load_fallback(
            "directml",
            true,
            "DirectML unsupported operator"
        ));
        // OOM and device loss are transient and must NOT be treated as deterministic fallback.
        assert!(!is_deterministic_ep_load_fallback(
            "cuda",
            true,
            "CUDA out of memory allocating 512MB"
        ));
        assert!(!is_deterministic_ep_load_fallback(
            "cuda",
            true,
            "CUDNN_STATUS_ALLOC_FAILED"
        ));
        assert!(!is_deterministic_ep_load_fallback(
            "cuda",
            true,
            "cudaErrorDeviceUnavailable"
        ));
        // Without a fallback target or on CPU, not a deterministic EP fallback.
        assert!(!is_deterministic_ep_load_fallback("cuda", false, "unsupported op"));
        assert!(!is_deterministic_ep_load_fallback("cpu", true, "load error"));
    }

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
