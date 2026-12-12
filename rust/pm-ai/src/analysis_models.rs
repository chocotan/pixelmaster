//! Typed analysis models. The application supplies residency independently of pm-ai.

use anyhow::{ensure, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use std::path::{Path, PathBuf};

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
    pub fn resolve(self, directory: &Path) -> Result<Option<PathBuf>> {
        let path = crate::model_paths::resolve_model_file(directory, self.filename());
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
                    ] {
                        ensure!(
                            ![
                                directory.join("custom").join(retired),
                                directory.join(retired)
                            ]
                            .iter()
                            .any(|p| p.exists()),
                            "人体模型 {retired} 已退休，请安装 {}；旧模型不能冒名作为 v5 加载",
                            crate::body_parser::MODEL_FILENAME
                        );
                    }
                }
                return Ok(None);
            }
            Err(error) if self.strict() => {
                return Err(error).with_context(|| format!("read model {}", path.display()))
            }
            Err(_) => return Ok(None),
            Ok(_) => {}
        }
        if let Err(error) = crate::model_manifest::verify_model_path(self.filename(), &path) {
            if self.strict() {
                return Err(error);
            }
            return Ok(None);
        }
        Ok(Some(path))
    }

    pub fn providers(self, cpu: bool) -> Vec<&'static str> {
        let mut providers: Vec<_> = if cpu || std::env::var_os("PM_AI_CPU").is_some() {
            Vec::new()
        } else {
            crate::session::accelerated_providers(self.strict_fp32())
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
        crate::model_manifest::verify_model_path(self.filename(), path)?;
        crate::session::ensure_ort_dylib()?;
        let provider = if ep == "cpu" {
            ort::ep::CPU::default().build().error_on_failure()
        } else {
            crate::session::accelerated_providers(self.strict_fp32())
                .into_iter()
                .find(|(kind, _)| kind.label().eq_ignore_ascii_case(ep))
                .context("analysis execution provider unavailable")?
                .1
        };
        let builder = crate::session::apply_shared_session_options(
            Session::builder()?,
            ep != "cpu",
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
        let session = ModelLoader::new(source)?.load(builder)?;
        let shrink_dev = if ep.eq_ignore_ascii_case("cuda") {
            crate::session::active_cuda_device_id()
                .filter(|&d| crate::session::ensure_shared_cuda_env_allocator(d))
        } else {
            None
        };
        crate::session::record_session_cuda_shrink_device(&session, shrink_dev);
        Ok(match self {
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
        })
    }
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
