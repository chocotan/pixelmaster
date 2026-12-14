//! Typed analysis models. The application supplies residency independently of pm-ai.

use anyhow::{ensure, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use crate::portrait_trace::{self as trace, SessionTrace};
use std::{path::{Path, PathBuf}, sync::Arc};

use crate::{
    body_condition_v1::BodyConditionV1,
    body_parser::BodyParser,
    body_shaping_local_v1::BodyShapingLocalV1,
    body_shaping_v1::BodyShapingV1,
    face_flow::{BodySlimFlow, FaceSlimFlow, FaceSmoothFlow},
    landmark::Landmark106,
    model_source::{ExternalInitializer, ModelData, ModelLoader, ModelSource},
    parser::FaceParser,
    pose::PoseEstimator,
    scrfd::Scrfd,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnalysisModelKind {
    Scrfd,
    Landmark,
    Landmark142,
    LandmarkExt52,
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

/// The callback's lifetime is the active model lease; outputs must own their tensors.
pub trait AnalysisModelProvider: Send + Sync {
    fn with_model(
        &self,
        kind: AnalysisModelKind,
        run: &mut dyn FnMut(&mut AnalysisModel) -> Result<()>,
    ) -> Result<()>;
}

impl AnalysisModelKind {
    pub fn filename(self) -> &'static str {
        match self {
            Self::Scrfd => "scrfd_2.5g_bnkps.onnx",
            Self::Landmark => "landmark_2d106.onnx",
            Self::Landmark142 => "pm_landmark_142.onnx",
            Self::LandmarkExt52 => "pm_landmark_ext52.onnx",
            Self::Pose => "yolov8n_pose.onnx",
            Self::BodyParser => crate::body_parser::MODEL_FILENAME,
            Self::FaceParser => "face_parsing_segnext22.onnx",
            Self::FaceFlow => "face_slim_flow.onnx",
            Self::FaceSmoothFlow => "face_smooth_flow.onnx",
            Self::BodySlimFlow => "body_slim_flow.onnx",
            Self::BodyCondition => crate::body_condition_v1::MODEL_FILENAME,
            Self::BodyShaping => crate::body_shaping_v1::MODEL_FILENAME,
            Self::BodyShapingLocal => crate::body_shaping_local_v1::MODEL_FILENAME,
        }
    }

    pub fn strict(self) -> bool {
        matches!(
            self,
            Self::Scrfd
                | Self::BodyParser
                | Self::BodyCondition
                | Self::BodyShaping
                | Self::BodyShapingLocal
        )
    }

    pub fn strict_fp32(self) -> bool {
        self == Self::BodyParser
    }

    /// Only absent strict optional models are skipped; retired body graphs remain errors.
    /// Development-only placeholder models are excluded from automatic official discovery.
    pub fn resolve(self, directory: &Path) -> Result<Option<PathBuf>> {
        let Some(path) = crate::model_paths::resolve_runtime_model_file(directory, self.filename())
        else {
            trace::event("not_loaded", || {
                serde_json::json!({"model": self.filename(), "reason": "development_only_excluded"})
            });
            return Ok(None);
        };
        self.verify_resolved_path(directory, path)
    }

    /// Resolve a model explicitly required by an enabled user feature (e.g. body shaping).
    /// Unlike optional auto-discovery, excluded development-only models, missing files, invalid
    /// symlinks, and manifest mismatches all return explicit errors.
    pub fn resolve_required_for_explicit_feature(self, directory: &Path) -> Result<PathBuf> {
        let Some(path) = crate::model_paths::resolve_runtime_model_file(directory, self.filename())
        else {
            anyhow::bail!(
                "模型 {} 仅在开发清单登记，当前正式运行未启用该能力",
                self.filename()
            );
        };
        self.verify_resolved_path(directory, path)?
            .with_context(|| format!("所需模型缺失: {}", self.filename()))
    }

    fn verify_resolved_path(self, directory: &Path, path: PathBuf) -> Result<Option<PathBuf>> {
        match std::fs::metadata(&path) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && self != Self::Scrfd => {
                if self.strict() {
                    match std::fs::symlink_metadata(&path) {
                        Err(missing) if missing.kind() == std::io::ErrorKind::NotFound => {}
                        _ => {
                            return Err(error)
                                .with_context(|| format!("read optional model {}", path.display()))
                        }
                    }
                }
                if self == Self::BodyParser {
                    for retired in [
                        "body_parsing_convnext29.onnx",
                        "body_parsing_convnext29_fp16.onnx",
                        "body_parsing_v5_base.onnx",
                    ] {
                        ensure!(
                            ![
                                directory.join("custom").join(retired),
                                directory.join(retired)
                            ]
                            .iter()
                            .any(|p| p.exists()),
                            "人体模型 {retired} 已退休，请安装 {}；旧模型不能冒名加载",
                            crate::body_parser::MODEL_FILENAME
                        );
                    }
                }
                trace::event("not_loaded", || serde_json::json!({"model":self.filename(), "reason":"missing"}));
                return Ok(None);
            }
            Err(error) if self.strict() => {
                return Err(error).with_context(|| format!("read model {}", path.display()))
            }
            Err(error) => {
                trace::event("not_loaded", || serde_json::json!({"model":self.filename(), "reason":"metadata", "error":error.to_string()}));
                return Ok(None);
            }
            Ok(_) => {}
        }
        if let Err(error) = crate::model_manifest::verify_model_path(self.filename(), &path) {
            if self.strict() {
                return Err(error);
            }
            trace::event("not_loaded", || serde_json::json!({"model":self.filename(), "reason":"manifest", "error":format!("{error:#}")}));
            return Ok(None);
        }
        Ok(Some(path))
    }

    /// Resolve the single-source CUDA EP policy for this analysis model identity.
    /// Priority:
    /// 1. Explicit `PM_CUDA_CONV_ALGO` operator override (including explicit `DEFAULT` rollback).
    /// 2. Verified Linux CUDA `AnalysisModelKind::FaceParser` defaults to `Heuristic`
    ///    (honoring explicit `PM_QA_FACE_CONV_ALGO=DEFAULT|HEURISTIC|EXHAUSTIVE` for A/B).
    /// 3. All other models (`BodyParser`, `Scrfd`, `Pose`, `Landmark`, ...) remain `Default`,
    ///    with `BodyParser` keeping strict FP32 (`with_tf32(false)`).
    pub fn cuda_policy(self) -> crate::session::CudaExecutionPolicy {
        use ort::ep::cuda::ConvAlgorithmSearch;
        let conv_algo_search = if let Some(explicit) = crate::session::configured_conv_algo_override() {
            explicit
        } else if self == Self::FaceParser && cfg!(target_os = "linux") {
            match std::env::var("PM_QA_FACE_CONV_ALGO")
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
        } else {
            ConvAlgorithmSearch::Default
        };
        crate::session::CudaExecutionPolicy {
            conv_algo_search,
            conv_max_workspace: false,
            strict_fp32: self.strict_fp32(),
        }
    }

    pub fn cuda_conv_search(self) -> ort::ep::cuda::ConvAlgorithmSearch {
        self.cuda_policy().conv_algo_search
    }

    pub fn providers(self, cpu: bool) -> Vec<&'static str> {
        let mut providers: Vec<_> = if cpu || crate::session::pm_ai_cpu_enabled() {
            Vec::new()
        } else {
            crate::session::accelerated_providers_for_policy(self.cuda_policy())
                .into_iter()
                .map(|(kind, _)| match kind {
                    crate::session::AcceleratedProvider::Cuda => "cuda",
                    crate::session::AcceleratedProvider::CoreMl => "coreml",
                    crate::session::AcceleratedProvider::DirectMl => "directml",
                })
                .collect()
        };
        providers.push("cpu");
        providers
    }

    pub fn intra_threads(self, ep: &str) -> usize {
        if ep == "cpu" {
            crate::session::cpu_intra_threads()
        } else {
            1
        }
    }

    /// Load exactly the selected provider; fallback must acquire its own manager key.
    pub fn load(self, path: &Path, ep: &str) -> Result<AnalysisModel> {
        self.load_for_pool(path, ep).map(|(model, _)| model)
    }

    pub fn load_for_pool(self, path: &Path, ep: &str) -> Result<(AnalysisModel, Option<Arc<SessionTrace>>)> {
        crate::model_manifest::verify_model_path(self.filename(), path)?;
        crate::session::ensure_ort_dylib()?;
        let provider = if ep == "cpu" {
            ort::ep::CPU::default().build().error_on_failure()
        } else {
            let policy = self.cuda_policy();
            let selected = crate::session::accelerated_providers_for_policy(policy.clone())
                .into_iter()
                .find(|(kind, _)| kind.label().eq_ignore_ascii_case(ep))
                .context("analysis execution provider unavailable")?;
            if selected.0 == crate::session::AcceleratedProvider::Cuda {
                trace::event("cuda_options", || serde_json::json!({
                    "model":self.filename(), "cuda_ordinal":crate::session::active_cuda_device_id(),
                    "conv_algo_search":policy.conv_algo_label(),
                    "conv_max_workspace":policy.conv_max_workspace, "tf32":policy.tf32_label(),
                    "precision":policy.precision_label(ep),
                }));
            }
            selected.1
        };
        let builder = crate::session::apply_shared_session_options(
            Session::builder()?,
            Some(&provider),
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
        let filename = path
            .file_name()
            .context("analysis model has no filename")?
            .to_string_lossy();
        let external = path.with_file_name(format!("{filename}.data"));
        if external.is_file() {
            source.external_initializers.push(ExternalInitializer {
                name: format!("{filename}.data"),
                data: ModelData::File(external),
            });
        }
        let (builder, trace) = SessionTrace::configure(builder, self);
        let session = ModelLoader::new(source)?.load(builder)?;
        let trace = trace.map(|t| t.loaded(&session, ep));
        let shrink_dev = if ep.eq_ignore_ascii_case("cuda") {
            crate::session::active_cuda_device_id()
                .filter(|&d| crate::session::ensure_shared_cuda_env_allocator(d))
        } else {
            None
        };
        crate::session::record_session_cuda_shrink_device(&session, shrink_dev);
        let model = match self {
            Self::Scrfd => AnalysisModel::Scrfd(Scrfd::from_session(session)),
            Self::Landmark => AnalysisModel::Landmark(Landmark106::from_session(session)),
            Self::Landmark142 => AnalysisModel::Landmark142(session),
            Self::LandmarkExt52 => AnalysisModel::LandmarkExt52(session),
            Self::Pose => AnalysisModel::Pose(PoseEstimator::from_session(session)),
            Self::BodyParser => AnalysisModel::BodyParser(BodyParser::from_session(session)?),
            Self::FaceParser => AnalysisModel::FaceParser(FaceParser::from_session(session)),
            Self::FaceFlow => AnalysisModel::FaceFlow(FaceSlimFlow::from_session(session)),
            Self::FaceSmoothFlow => {
                AnalysisModel::FaceSmoothFlow(FaceSmoothFlow::from_session(session))
            }
            Self::BodySlimFlow => AnalysisModel::BodySlimFlow(BodySlimFlow::from_session(session)),
            Self::BodyCondition => {
                AnalysisModel::BodyCondition(BodyConditionV1::from_session(session)?)
            }
            Self::BodyShaping => AnalysisModel::BodyShaping(BodyShapingV1::from_session(session)?),
            Self::BodyShapingLocal => {
                AnalysisModel::BodyShapingLocal(BodyShapingLocalV1::from_session(session)?)
            }
        };
        Ok((model, trace))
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
            match kind.load(&path, ep) {
                Ok(mut model) => return run(&mut model),
                Err(error) => last_error = Some(error),
            }
        }
        if kind.strict() {
            return Err(last_error.context("no analysis execution provider")?);
        }
        Ok(())
    }
}
