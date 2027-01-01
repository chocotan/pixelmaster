//! Analysis's typed adapter over the same ModelManager used by retouch.

mod attempt;
mod identity;

use attempt::{Candidate, Decision};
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
            || !identity::companions_unchanged(&session.external_stamps)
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

    fn mark_fallback(&self) {
        self.fell_back.store(true, Ordering::Release);
        pm_ai::analyzer::mark_current_node_fallback();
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
                self.mark_fallback();
            }
            trace::event("not_loaded", || json!({
                "model": kind.id(), "reason": "resolve_error", "error": format!("{e:#}"),
            }));
        })? else {
            return Ok(());
        };
        let model = identity::ResolvedModel::read(kind, strict, &catalog, path)?;
        let targets = crate::runtime::ordered_execution_targets(
            Arc::clone(&self.gpu),
            self.lock_dir.clone(),
            self.cpu,
        );
        model.trace_targets(&targets, resolve);

        let mut last_error = None;
        let mut deterministic_fallback = false;
        for index in 0..targets.len() {
            let mut candidate = Candidate::new(self, &model, &targets, index, deterministic_fallback);
            loop {
                match candidate.try_once(run)? {
                    Decision::Completed => return Ok(()),
                    Decision::Retry => continue,
                    Decision::Next { error, deterministic } => {
                        deterministic_fallback |= deterministic;
                        last_error = Some(error);
                        break;
                    }
                }
            }
        }
        self.check()?;
        trace::event("not_loaded", || json!({
            "model": model.name, "reason": "providers_exhausted", "strict": strict,
            "error": last_error.as_ref().map(|e| format!("{e:#}")),
        }));
        if strict {
            return Err(last_error.context("no analysis execution provider available")?);
        }
        self.mark_fallback();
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
