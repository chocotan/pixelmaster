//! Typed analysis models. The application supplies residency independently of pm-ai.

use anyhow::{ensure, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use crate::portrait_trace::{self as trace, SessionTrace};
use std::{path::{Path, PathBuf}, sync::Arc};

use crate::{
    analyzer::AnalysisScope,
    body_condition_v1::BodyConditionV1,
    body_parser::BodyParser,
    body_shaping_local_v1::BodyShapingLocalV1,
    body_shaping_v1::BodyShapingV1,
    face_flow::{BodySlimFlow, FaceSlimFlow, FaceSmoothFlow},
    landmark::Landmark106,
    model_paths::ModelCatalogSnapshot,
    model_source::{ExternalInitializer, ModelData, ModelLoader, ModelSource},
    parser::FaceParser,
    person_detector::PersonDetector,
    pose::PoseEstimator,
    scrfd::Scrfd,
};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalysisModelKind {
    Scrfd,
    Landmark,
    Landmark142,
    LandmarkExt52,
    PersonDetector,
    Pose,
    BodyParser,
    FaceParser,
    FaceFlow,
    FaceSmoothFlow,
    BodySlimFlow,
    BodyCondition,
    BodyShaping,
    BodyShapingLocal,
}

pub enum AnalysisModel {
    Scrfd(Scrfd),
    Landmark(Landmark106),
    Landmark142(Session),
    LandmarkExt52(Session),
    PersonDetector(PersonDetector),
    Pose(PoseEstimator),
    BodyParser(BodyParser),
    FaceParser(FaceParser),
    FaceFlow(FaceSlimFlow),
    FaceSmoothFlow(FaceSmoothFlow),
    BodySlimFlow(BodySlimFlow),
    BodyCondition(BodyConditionV1),
    BodyShaping(BodyShapingV1),
    BodyShapingLocal(BodyShapingLocalV1),
}

impl AnalysisModel {
    pub fn session(&self) -> &Session {
        match self {
            Self::Scrfd(m) => m.session(),
            Self::Landmark(m) => m.session(),
            Self::Landmark142(s) | Self::LandmarkExt52(s) => s,
            Self::PersonDetector(m) => m.session(),
            Self::Pose(m) => m.session(),
            Self::BodyParser(m) => m.session(),
            Self::FaceParser(m) => m.session(),
            Self::FaceFlow(m) => m.session(),
            Self::FaceSmoothFlow(m) => m.session(),
            Self::BodySlimFlow(m) => m.session(),
            Self::BodyCondition(m) => m.session(),
            Self::BodyShaping(m) => m.session(),
            Self::BodyShapingLocal(m) => m.session(),
        }
    }

    /// Query genuine ORT private CUDA BFC arena statistics on `cuda_device`.
    pub fn cuda_arena_stats(&self, cuda_device: i32) -> Result<crate::session::CudaArenaStats> {
        crate::session::session_cuda_arena_stats(self.session(), cuda_device)
    }

    /// Whether this model's executions have covered its full declared workspace shape bound.
    /// Fixed-shape batch-1 adapters always exercise their full declared shape once run;
    /// dynamic-canvas SCRFD only covers its worst-case bound after running a 640x640 canvas.
    pub fn covered_shape_bound(&self) -> bool {
        match self {
            Self::Scrfd(m) => m.covered_worst_case_canvas(),
            _ => true,
        }
    }
}

/// The callback's lifetime is the active model lease; outputs must own their tensors.
pub trait AnalysisModelProvider: Send + Sync {
    fn parallel_ready(&self) -> bool {
        false
    }

    fn with_model(
        &self,
        kind: AnalysisModelKind,
        run: &mut dyn FnMut(&mut AnalysisModel) -> Result<()>,
    ) -> Result<()>;
}

/// Default CUDA cuDNN convolution search policy for an analysis model when
/// no global `PM_CUDA_CONV_ALGO` operator override is configured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalysisCudaConvDefault {
    /// Standard CUDA cuDNN convolution search (`ConvAlgorithmSearch::Default`).
    Default,
    /// Verified Linux CUDA heuristic search, honoring an optional QA env override.
    LinuxHeuristic { qa_env_var: &'static str },
}

/// Declarative static specification for a trusted analysis model adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AnalysisModelDescriptor {
    pub kind: AnalysisModelKind,
    pub id: &'static str,
    pub scope: AnalysisScope,
    pub filename: &'static str,
    pub default_strict: bool,
    pub strict_fp32: bool,
    pub required_on_missing: bool,
    pub accel_intra_threads: usize,
    pub cuda_conv_default: AnalysisCudaConvDefault,
    pub conv_max_workspace: bool,
    pub retired_filenames: &'static [&'static str],
}

impl AnalysisModelDescriptor {
    const fn new(
        kind: AnalysisModelKind,
        id: &'static str,
        scope: AnalysisScope,
        filename: &'static str,
    ) -> Self {
        Self {
            kind,
            id,
            scope,
            filename,
            default_strict: false,
            strict_fp32: false,
            required_on_missing: false,
            accel_intra_threads: 1,
            cuda_conv_default: AnalysisCudaConvDefault::Default,
            conv_max_workspace: false,
            retired_filenames: &[],
        }
    }

    const fn strict(mut self) -> Self {
        self.default_strict = true;
        self
    }

    const fn strict_fp32(mut self) -> Self {
        self.strict_fp32 = true;
        self
    }

    const fn required_on_missing(mut self) -> Self {
        self.required_on_missing = true;
        self
    }

    const fn linux_cuda_heuristic(mut self, qa_env_var: &'static str) -> Self {
        self.cuda_conv_default = AnalysisCudaConvDefault::LinuxHeuristic { qa_env_var };
        self
    }

    const fn with_retired_filenames(mut self, retired_filenames: &'static [&'static str]) -> Self {
        self.retired_filenames = retired_filenames;
        self
    }
}

const ANALYSIS_MODEL_COUNT: usize = 14;

// The old joint model can be encountered before either top-down stage is loaded.
const RETIRED_POSE_FILENAMES: &[&str] = &["yolov8n_pose.onnx"];

const BODY_PARSER_RETIRED_FILENAMES: &[&str] = &[
    "body_parsing_convnext29.onnx",
    "body_parsing_convnext29_fp16.onnx",
    "body_parsing_lite_v3.onnx",
];

const ADAPTER_TABLE: [(AnalysisModelKind, &'static str, AnalysisScope); ANALYSIS_MODEL_COUNT] = {
    let mut out = [(AnalysisModelKind::Scrfd, "", AnalysisScope::Base); ANALYSIS_MODEL_COUNT];
    let mut i = 0;
    while i < ANALYSIS_MODEL_COUNT {
        let desc = &AnalysisModelKind::DESCRIPTORS[i];
        out[i] = (desc.kind, desc.id, desc.scope);
        i += 1;
    }
    out
};

const _: () = {
    let mut i = 0;
    while i < AnalysisModelKind::DESCRIPTORS.len() {
        let desc = &AnalysisModelKind::DESCRIPTORS[i];
        assert!(
            desc.kind as usize == i,
            "AnalysisModelKind::DESCRIPTORS must be densely indexed by AnalysisModelKind discriminant"
        );
        assert!(!desc.id.is_empty(), "analysis model id must be non-empty");
        assert!(
            !desc.filename.is_empty(),
            "analysis model filename must be non-empty"
        );
        i += 1;
    }
    assert!(
        AnalysisModelKind::ADAPTERS.len() == AnalysisModelKind::DESCRIPTORS.len(),
        "AnalysisModelKind::ADAPTERS must match DESCRIPTORS length"
    );
};

impl AnalysisModelKind {
    /// Authoritative static descriptor table indexed by `AnalysisModelKind as usize`.
    pub const DESCRIPTORS: [AnalysisModelDescriptor; ANALYSIS_MODEL_COUNT] = [
        AnalysisModelDescriptor::new(
            Self::Scrfd,
            "scrfd",
            AnalysisScope::Base,
            "scrfd_2.5g_bnkps.onnx",
        )
        .strict()
        .required_on_missing()
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO"),
        AnalysisModelDescriptor::new(
            Self::Landmark,
            "landmark_2d106",
            AnalysisScope::Base,
            "landmark_2d106.onnx",
        )
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO"),
        AnalysisModelDescriptor::new(
            Self::Landmark142,
            "pm_landmark_142",
            AnalysisScope::Base,
            "pm_landmark_142.onnx",
        )
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO"),
        AnalysisModelDescriptor::new(
            Self::LandmarkExt52,
            "pm_landmark_ext52",
            AnalysisScope::Base,
            "pm_landmark_ext52.onnx",
        )
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO"),
        AnalysisModelDescriptor::new(
            Self::PersonDetector,
            "person_detector",
            AnalysisScope::Base,
            crate::person_detector::MODEL_FILENAME,
        )
        .strict()
        .required_on_missing()
        .strict_fp32()
        .linux_cuda_heuristic("PM_QA_PERSON_CONV_ALGO")
        .with_retired_filenames(RETIRED_POSE_FILENAMES),
        AnalysisModelDescriptor::new(
            Self::Pose,
            "pose_topdown",
            AnalysisScope::Base,
            crate::pose::MODEL_FILENAME,
        )
        .strict()
        .required_on_missing()
        .strict_fp32()
        .linux_cuda_heuristic("PM_QA_PERSON_CONV_ALGO")
        .with_retired_filenames(RETIRED_POSE_FILENAMES),
        AnalysisModelDescriptor::new(
            Self::BodyParser,
            "body_parser",
            AnalysisScope::Base,
            crate::body_parser::MODEL_FILENAME,
        )
        .strict()
        .strict_fp32()
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO")
        .with_retired_filenames(BODY_PARSER_RETIRED_FILENAMES),
        AnalysisModelDescriptor::new(
            Self::FaceParser,
            "face_parser",
            AnalysisScope::Base,
            "face_parser.onnx",
        )
        .linux_cuda_heuristic("PM_QA_FACE_CONV_ALGO"),
        AnalysisModelDescriptor::new(
            Self::FaceFlow,
            "face_slim_flow",
            AnalysisScope::Base,
            "face_slim_flow.onnx",
        )
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO"),
        AnalysisModelDescriptor::new(
            Self::FaceSmoothFlow,
            "face_fluency_flow",
            AnalysisScope::Base,
            "face_fluency_flow.onnx",
        )
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO"),
        AnalysisModelDescriptor::new(
            Self::BodySlimFlow,
            "body_slim_flow",
            AnalysisScope::Full,
            "body_slim_flow.onnx",
        )
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO"),
        AnalysisModelDescriptor::new(
            Self::BodyCondition,
            "body_condition",
            AnalysisScope::Full,
            crate::body_condition_v1::MODEL_FILENAME,
        )
        .strict()
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO"),
        AnalysisModelDescriptor::new(
            Self::BodyShaping,
            "body_shaping",
            AnalysisScope::Full,
            crate::body_shaping_v1::MODEL_FILENAME,
        )
        .strict()
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO"),
        AnalysisModelDescriptor::new(
            Self::BodyShapingLocal,
            "body_shaping_local",
            AnalysisScope::Full,
            crate::body_shaping_local_v1::MODEL_FILENAME,
        )
        .strict()
        .linux_cuda_heuristic("PM_QA_ANALYSIS_CONV_ALGO"),
    ];

    /// Trusted adapters, not the inventory of installed or enabled weights.
    /// A path, a filename or a manifest ID cannot introduce a new adapter.
    pub(crate) const ADAPTERS: &'static [(Self, &'static str, AnalysisScope)] = &ADAPTER_TABLE;

    #[inline]
    pub const fn descriptor(self) -> &'static AnalysisModelDescriptor {
        &Self::DESCRIPTORS[self as usize]
    }

    pub fn id(self) -> &'static str {
        self.descriptor().id
    }

    pub(crate) fn scope(self) -> AnalysisScope {
        self.descriptor().scope
    }

    fn catalog(self) -> Result<ModelCatalogSnapshot> {
        let snapshot = ModelCatalogSnapshot::capture_runtime()?;
        snapshot.validate_analysis(self.scope())?;
        Ok(snapshot)
    }

    /// Legacy filename for diagnostics and adapter identification, not version selection.
    pub fn filename(self) -> &'static str {
        self.descriptor().filename
    }

    pub fn strict(self) -> bool {
        ModelCatalogSnapshot::entered()
            .is_some_and(|s| s.binding(self).is_some_and(|b| b.entry.required))
            || self.descriptor().default_strict
    }

    pub fn strict_fp32(self) -> bool {
        self.descriptor().strict_fp32
    }

    /// Only absent strict optional models are skipped; retired graphs remain errors.
    /// Development-only placeholder models are excluded from automatic official discovery.
    pub fn resolve(self, directory: &Path) -> Result<Option<PathBuf>> {
        self.resolve_selected(directory, false)
    }

    /// Explicit features never silently skip an absent, disabled or invalid model.
    pub fn resolve_required_for_explicit_feature(self, directory: &Path) -> Result<PathBuf> {
        self.resolve_selected(directory, true)?
            .with_context(|| format!("所需模型已停用或未登记: {} ({})", self.id(), self.filename()))
    }

    fn resolve_selected(self, directory: &Path, explicit: bool) -> Result<Option<PathBuf>> {
        let desc = self.descriptor();
        let snapshot = self.catalog()?;
        let Some(binding) = snapshot.binding(self).filter(|b| b.record.is_some()) else {
            trace::event("not_loaded", || {
                serde_json::json!({"model": desc.id, "reason": "disabled_or_unregistered"})
            });
            return Ok(None);
        };
        let record = binding.record.as_ref().context("missing model record")?;
        let Some(path) = binding.installed_path(directory)? else {
            for retired in desc.retired_filenames {
                if ["", "custom", "pretrained/face", "pretrained/person"]
                    .iter()
                    .any(|subdir| directory.join(subdir).join(retired).exists())
                {
                    crate::model_manifest::ensure_not_retired(retired)?;
                }
            }
            ensure!(
                !explicit && !desc.required_on_missing && !binding.entry.required,
                "所需模型缺失: {} ({})",
                desc.id,
                record.filename
            );
            trace::event("not_loaded", || serde_json::json!({"model": desc.id, "reason": "missing"}));
            return Ok(None);
        };
        if let Err(error) = crate::model_manifest::verify_file(record, &path) {
            if explicit || self.strict() || binding.entry.required || ModelCatalogSnapshot::entered().is_some() {
                return Err(error);
            }
            trace::event("not_loaded", || serde_json::json!({"model": desc.filename, "reason": "manifest", "error": format!("{error:#}")}));
            return Ok(None);
        }
        Ok(Some(path))
    }

    /// Resolve the single-source CUDA EP policy for this analysis model identity.
    /// Priority:
    /// 1. Explicit `PM_CUDA_CONV_ALGO` operator override (including explicit `DEFAULT` rollback).
    /// 2. Verified Linux CUDA `AnalysisModelKind::FaceParser` defaults to `Heuristic`
    ///    (honoring explicit `PM_QA_FACE_CONV_ALGO=DEFAULT|HEURISTIC|EXHAUSTIVE` for A/B).
    /// 3. D-FINE and RTMPose use heuristic search on Linux with TF32 disabled.
    ///    Other models retain their descriptor defaults.
    pub fn cuda_policy(self) -> crate::session::CudaExecutionPolicy {
        use ort::ep::cuda::ConvAlgorithmSearch;
        let desc = self.descriptor();
        let conv_algo_search = if let Some(explicit) = crate::session::configured_conv_algo_override() {
            explicit
        } else {
            match desc.cuda_conv_default {
                AnalysisCudaConvDefault::LinuxHeuristic { qa_env_var }
                    if cfg!(target_os = "linux") =>
                {
                    match std::env::var(qa_env_var)
                        .ok()
                        .as_deref()
                        .map(|s| s.trim().to_ascii_lowercase())
                        .as_deref()
                    {
                        Some("default") => ConvAlgorithmSearch::Default,
                        Some("exhaustive") => ConvAlgorithmSearch::Exhaustive,
                        Some("heuristic") | Some("") | None => ConvAlgorithmSearch::Heuristic,
                        _ => ConvAlgorithmSearch::Heuristic,
                    }
                }
                AnalysisCudaConvDefault::Default
                | AnalysisCudaConvDefault::LinuxHeuristic { .. } => ConvAlgorithmSearch::Default,
            }
        };
        crate::session::CudaExecutionPolicy {
            conv_algo_search,
            conv_max_workspace: desc.conv_max_workspace,
            strict_fp32: desc.strict_fp32,
        }
    }

    pub fn cuda_conv_search(self) -> ort::ep::cuda::ConvAlgorithmSearch {
        self.cuda_policy().conv_algo_search
    }

    pub fn providers(self, cpu: bool) -> Vec<&'static str> {
        let mut providers: Vec<&'static str> = Vec::new();
        if !cpu && !crate::session::pm_ai_cpu_enabled() {
            for (kind, _) in crate::session::accelerated_providers_for_policy(self.cuda_policy()) {
                let label = match kind {
                    crate::session::AcceleratedProvider::Cuda => "cuda",
                    crate::session::AcceleratedProvider::CoreMl => "coreml",
                    crate::session::AcceleratedProvider::DirectMl => "directml",
                };
                if !providers.contains(&label) {
                    providers.push(label);
                }
            }
        }
        providers.push("cpu");
        providers
    }

    pub fn intra_threads(self, ep: &str) -> usize {
        if ep == "cpu" {
            crate::session::cpu_intra_threads()
        } else {
            self.descriptor().accel_intra_threads
        }
    }

    /// Load exactly the selected provider; fallback must acquire its own manager key.
    pub fn load(self, path: &Path, ep: &str) -> Result<AnalysisModel> {
        self.load_for_pool(path, ep).map(|(model, _)| model)
    }

    pub fn load_for_pool(self, path: &Path, ep: &str) -> Result<(AnalysisModel, Option<Arc<SessionTrace>>)> {
        self.load_with_arena_limit(path, ep, None)
    }

    /// A session-specific CUDA cap must not inherit the unbounded environment allocator.
    pub fn load_with_arena_limit(self, path: &Path, ep: &str, arena: Option<usize>) -> Result<(AnalysisModel, Option<Arc<SessionTrace>>)> {
        self.load_with_device_and_arena_limit(path, ep, None, arena)
    }

    /// Load one analysis model pinned to an explicit provider and optional CUDA device ordinal.
    pub fn load_with_device_and_arena_limit(
        self,
        path: &Path,
        ep: &str,
        cuda_device_id: Option<i32>,
        arena: Option<usize>,
    ) -> Result<(AnalysisModel, Option<Arc<SessionTrace>>)> {
        ensure!(arena.is_none_or(|bytes| bytes > 0 && ep == "cuda"), "invalid analysis arena limit");
        let snapshot = self.catalog()?;
        let record = snapshot.analysis_record(self)
            .with_context(|| format!("{}: disabled or unregistered", self.id()))?;
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .context("invalid model filename")?;
        crate::model_manifest::ensure_not_retired(filename)?;
        ensure!(filename == record.filename, "{}: expected {}", self.id(), record.filename);
        crate::model_manifest::verify_file(record, path)?;
        crate::session::ensure_ort_dylib()?;
        let resolved_cuda_dev = if ep.eq_ignore_ascii_case("cuda") {
            cuda_device_id.or_else(crate::session::active_cuda_device_id)
        } else {
            None
        };
        let provider = if ep == "cpu" {
            ort::ep::CPU::default().build().error_on_failure()
        } else {
            let policy = self.cuda_policy();
            let selected = crate::session::accelerated_providers_for_device(
                policy.clone(),
                resolved_cuda_dev,
                arena,
            )
                .into_iter()
                .find(|(kind, _, _)| kind.label().eq_ignore_ascii_case(ep))
                .context("analysis execution provider unavailable")?;
            if selected.0 == crate::session::AcceleratedProvider::Cuda {
                trace::event("cuda_options", || serde_json::json!({
                    "model":self.filename(), "cuda_ordinal":resolved_cuda_dev,
                    "session_arena_limit":arena,
                    "conv_algo_search":policy.conv_algo_label(),
                    "conv_max_workspace":policy.conv_max_workspace, "tf32":policy.tf32_label(),
                    "precision":policy.precision_label(ep),
                }));
            }
            selected.2
        };
        let builder = crate::session::apply_shared_session_options_for_device(
            Session::builder()?,
            if ep != "cpu" {
                resolved_cuda_dev
            } else {
                None
            },
        )?
            .with_no_environment_execution_providers()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_execution_providers([provider])
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!("{e:?}"))?
            .with_intra_threads(self.intra_threads(ep))
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let mut source = ModelSource::file(path);
        for name in record.artifact.external_data.keys() {
            source.external_initializers.push(ExternalInitializer {
                name: name.clone(),
                data: ModelData::File(path.with_file_name(name)),
            });
        }
        let (builder, trace) = SessionTrace::configure(builder, self);
        let loader = ModelLoader::new(source)?;
        let session = loader.load(builder)?;
        let trace = trace.map(|t| t.loaded(&session, ep));
        let shrink_dev = if ep.eq_ignore_ascii_case("cuda") {
            resolved_cuda_dev
        } else {
            None
        };
        crate::session::record_session_cuda_shrink_device(&session, shrink_dev);
        let model = self.wrap_session(session, path)?;
        Ok((model, trace))
    }

    fn wrap_session(self, session: Session, path: &Path) -> Result<AnalysisModel> {
        Ok(match self {
            Self::Scrfd => AnalysisModel::Scrfd(Scrfd::from_session(session)),
            Self::Landmark => AnalysisModel::Landmark(Landmark106::from_session(session)),
            Self::Landmark142 => AnalysisModel::Landmark142(session),
            Self::LandmarkExt52 => AnalysisModel::LandmarkExt52(session),
            Self::PersonDetector => AnalysisModel::PersonDetector(PersonDetector::from_session(session)),
            Self::Pose => AnalysisModel::Pose(PoseEstimator::from_session(session)),
            Self::BodyParser => AnalysisModel::BodyParser(BodyParser::from_session(session)?),
            Self::FaceParser => AnalysisModel::FaceParser(FaceParser::from_session(session)),
            Self::FaceFlow => AnalysisModel::FaceFlow(FaceSlimFlow::from_session(session)),
            Self::FaceSmoothFlow => {
                AnalysisModel::FaceSmoothFlow(FaceSmoothFlow::from_session_with_path(session, path)?)
            }
            Self::BodySlimFlow => AnalysisModel::BodySlimFlow(BodySlimFlow::from_session(session)),
            Self::BodyCondition => {
                AnalysisModel::BodyCondition(BodyConditionV1::from_session(session)?)
            }
            Self::BodyShaping => AnalysisModel::BodyShaping(BodyShapingV1::from_session(session)?),
            Self::BodyShapingLocal => {
                AnalysisModel::BodyShapingLocal(BodyShapingLocalV1::from_session(session)?)
            }
        })
    }
}

pub(crate) fn face_parser_uses_cuda_heuristic() -> bool {
    !crate::session::pm_ai_cpu_enabled()
        && matches!(
            AnalysisModelKind::FaceParser.cuda_conv_search(),
            ort::ep::cuda::ConvAlgorithmSearch::Heuristic
        )
}

/// Standalone pm-ai tools have no process residency owner; SDK injects ModelManager.
pub(crate) struct DirectAnalysisModels {
    pub directory: PathBuf,
    pub cpu: bool,
}
impl AnalysisModelProvider for DirectAnalysisModels {
    fn with_model(
        &self,
        kind: AnalysisModelKind,
        run: &mut dyn FnMut(&mut AnalysisModel) -> Result<()>,
    ) -> Result<()> {
        let Some(path) = kind.resolve(&self.directory)? else {
            return Ok(());
        };
        let mut last_error = None;
        for ep in kind.providers(self.cpu) {
            if ep == "cuda" {
                for candidate in crate::session::ordered_cuda_devices() {
                    match kind.load_with_device_and_arena_limit(
                        &path,
                        ep,
                        Some(candidate.ordinal),
                        None,
                    ) {
                        Ok((mut model, _)) => match run(&mut model) {
                            Ok(()) => return Ok(()),
                            Err(error)
                                if crate::session::is_gpu_provider_failure_message(&format!(
                                    "{error:#}"
                                )) =>
                            {
                                eprintln!(
                                    "[pm-ai] analysis {} CUDA:{} failed, degrading to next device: {error:#}",
                                    kind.id(),
                                    candidate.ordinal
                                );
                                last_error = Some(error);
                            }
                            Err(error) => return Err(error),
                        },
                        Err(error) => {
                            eprintln!(
                                "[pm-ai] analysis {} CUDA:{} load failed, degrading to next device: {error:#}",
                                kind.id(),
                                candidate.ordinal
                            );
                            last_error = Some(error);
                        }
                    }
                }
            } else {
                match kind.load(&path, ep) {
                    Ok(mut model) => return run(&mut model),
                    Err(error) => last_error = Some(error),
                }
            }
        }
        if kind.strict() {
            return Err(last_error.context("no analysis execution provider")?);
        }
        Ok(())
    }
}
