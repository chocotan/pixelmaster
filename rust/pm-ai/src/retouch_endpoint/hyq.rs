//! Opt-in, fixed-size HYQ research ABI. The deployed masked preset is separate.
use super::{
    RetouchEndpointModel, RetouchExecutionProvider, RetouchPaths, RetouchPreset, SessionContract,
};
use anyhow::{ensure, Context, Result};
use ndarray::Array4;
use ort::{
    session::Session,
    value::{TensorElementType, ValueType},
};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

const EDGE: usize = 384;
const PLANE: usize = EDGE * EDGE;
const INPUT: &str = "t57";

pub(super) fn validate_session(session: &Session) -> Result<()> {
    ensure!(
        session.inputs().len() == 1 && session.outputs().len() == 2,
        "HYQ eye requires one RGB input and two separate RGB and opacity heads"
    );
    let check = |node: &ort::value::Outlet, name: &str, channels: i64| {
        let expected = [1, channels, EDGE as i64, EDGE as i64];
        ensure!(
            node.name() == name
                && matches!(node.dtype(), ValueType::Tensor { ty, shape, .. }
                if *ty == TensorElementType::Float32 && shape[..] == expected),
            "HYQ eye requires {name} FP32 {expected:?}"
        );
        Ok(())
    };
    check(&session.inputs()[0], INPUT, 3)?;
    for (name, channels) in [("t9", 3), ("t69", 1)] {
        let node = session
            .outputs()
            .iter()
            .find(|out| out.name() == name)
            .with_context(|| format!("missing HYQ eye output {name}"))?;
        check(node, name, channels)?;
    }
    Ok(())
}

/// Raw, unblended, row-major outputs at 384 × 384.
pub struct HyqEyeHeads {
    /// Interleaved RGB in unbounded pixel units, including background excursions.
    pub rgb: Vec<f32>,
    /// Continuous opacity in [0, 1].
    pub mask: Vec<f32>,
}

/// Requires an explicit model path. No implicit selection from a production preset.
/// The private executor cannot be used via the generic clipped endpoint APIs.
pub struct HyqEyeModel {
    model: RetouchEndpointModel,
    cuda_device: Option<i32>,
}

impl HyqEyeModel {
    /// Select CPU with None, or pin a CUDA device with no CPU fallback.
    pub fn new_research(paths: RetouchPaths, cuda_device: Option<i32>) -> Result<Self> {
        let model = if let Some(id) = cuda_device {
            ensure!(id >= 0, "invalid HYQ CUDA device");
            RetouchEndpointModel::new_cuda_on_device(RetouchPreset::EyeDarkCircles, paths, id)?
        } else {
            RetouchEndpointModel::new_research(RetouchPreset::EyeDarkCircles, paths)?
        };
        Ok(Self { model, cuda_device })
    }

    pub fn set_cache_dir(&mut self, dir: Option<PathBuf>) {
        self.model
            .set_cache_dir(dir.map(|path| path.join("hyq-eye-v1")));
    }

    /// Artifact content, independent of the file stamps used for cache invalidation.
    /// With external weights, use the retouch model domain and both file hashes.
    pub fn actual_model_sha256(&self) -> Result<[u8; 32]> {
        fn content(path: &Path) -> Result<[u8; 32]> {
            let mut sha = Sha256::new();
            std::io::copy(&mut std::fs::File::open(path)?, &mut sha)?;
            Ok(sha.finalize().into())
        }
        let artifact = self
            .model
            .verified_model
            .as_ref()
            .context("missing HYQ file identity")?;
        let path = &self.model.paths.model;
        artifact.ensure_current(path)?;
        let graph = content(path)?;
        let digest = match &artifact.external_data {
            None => graph,
            Some((weights, _)) => Sha256::new()
                .chain_update(b"pm-retouch-model-v1\0")
                .chain_update(graph)
                .chain_update(content(weights)?)
                .finalize()
                .into(),
        };
        artifact.ensure_current(path)?;
        Ok(digest)
    }

    pub fn execution_provider(&self) -> Option<RetouchExecutionProvider> {
        self.model.execution_provider()
    }

    /// FP32 transfers for one single-eye call, before activation workspace.
    pub const IO_BYTES: usize = PLANE * (3 + 3 + 1) * std::mem::size_of::<f32>();

    pub fn prewarm(&mut self) -> Result<()> {
        if self
            .model
            .warmed_shapes
            .keys
            .iter()
            .any(|k| k.input_name == INPUT)
        {
            return Ok(());
        }
        let last = self.model.last_inferred_shape();
        let elapsed = self.model.inference_ms;
        let result = self.run(Array4::zeros((1, 3, EDGE, EDGE)));
        self.model.inference_ms = elapsed;
        if result.is_err() {
            self.model.unload_session();
        } else {
            self.model.warmed_shapes.last_inferred_shape = last;
        }
        result.map(|_| ())
    }

    pub fn infer_hyq_eye(&mut self, rgb: &[u8]) -> Result<HyqEyeHeads> {
        self.run(pack(rgb)?)
    }

    fn run(&mut self, x: Array4<f32>) -> Result<HyqEyeHeads> {
        if let Some(id) = self.cuda_device {
            ensure!(
                !crate::session::pm_ai_cpu_enabled(),
                "HYQ CUDA request conflicts with PM_AI_CPU"
            );
            self.model.session_for(SessionContract::HyqEye)?;
            ensure!(
                self.model.execution_provider() == Some(RetouchExecutionProvider::Cuda)
                    && self.model.cuda_device_id() == Some(id),
                "HYQ did not acquire CUDA:{id}"
            );
        }
        self.model.run_hyq(x)
    }
}

fn pack(rgb: &[u8]) -> Result<Array4<f32>> {
    ensure!(
        rgb.len() == 3 * PLANE,
        "HYQ requires interleaved 384x384 RGB8"
    );
    let mut x = Array4::zeros((1, 3, EDGE, EDGE));
    let data = x.as_slice_mut().context("non-contiguous HYQ tensor")?;
    for (i, pixel) in rgb.chunks_exact(3).enumerate() {
        for c in 0..3 {
            data[c * PLANE + i] = (pixel[c] as f32 - 127.5) * (2.0_f32 / 255.);
        }
    }
    Ok(x)
}

impl RetouchEndpointModel {
    /// One upright RGB8 eye. The caller owns alignment, zero padding, and native paste.
    pub fn infer_hyq_eye(&mut self, rgb: &[u8]) -> Result<HyqEyeHeads> {
        ensure!(self.preset == RetouchPreset::EyeDarkCircles, "expected EyeDarkCircles preset");
        self.run_hyq(pack(rgb)?)
    }

    fn run_hyq(&mut self, x: Array4<f32>) -> Result<HyqEyeHeads> {
        self.run_with_oom_fallback(
            SessionContract::HyqEye,
            INPUT,
            x,
            "HYQ eye inference",
            |outputs| {
                ensure!(outputs.len() == 2, "invalid HYQ output count");
                let head = |name: &str, channels: usize| -> Result<&[f32]> {
                    let (shape, data) = outputs
                        .get(name)
                        .with_context(|| format!("missing HYQ output {name}"))?
                        .try_extract_tensor::<f32>()
                        .map_err(|e| anyhow::anyhow!("HYQ {name} tensor: {e:?}"))?;
                    ensure!(
                        shape[..] == [1, channels as i64, EDGE as i64, EDGE as i64]
                            && data.len() == channels * PLANE
                            && data.iter().all(|v| v.is_finite()),
                        "invalid HYQ {name} shape or values"
                    );
                    Ok(data)
                };
                let y = head("t9", 3)?;
                let m = head("t69", 1)?;
                ensure!(
                    m.iter().all(|v| (0.0..=1.0).contains(v)),
                    "HYQ opacity outside [0, 1]"
                );
                let mut rgb = Vec::with_capacity(3 * PLANE);
                for i in 0..PLANE {
                    rgb.extend_from_slice(&[y[i], y[PLANE + i], y[2 * PLANE + i]]);
                }
                Ok(HyqEyeHeads {
                    rgb,
                    mask: m.to_vec(),
                })
            },
        )
    }
}
