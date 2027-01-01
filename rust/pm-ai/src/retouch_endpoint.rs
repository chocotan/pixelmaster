//! CPU and accelerated runtimes for full-strength retouch endpoints.
//!
//! The input module validates owned RGB and mask buffers. The tensor
//! and inference modules pack model-specific inputs, execute and decode outputs.
//! Prepared endpoints cache source and clipped output. A regular slider blends
//! `source + (endpoint - source) * degree / 100`. BodyNeutralGray reuses its
//! saturating mask instead. The model output is already a full-strength edit.
//!
//! The model below owns the lazy session, observations and resource handles.
//! Signature checks, provider selection, optimized graphs and warmup operate on
//! this same owner, so unloading a session also invalidates its warmed shapes.

use crate::session::CudaArenaStats;
use anyhow::{ensure, Result};
use ort::session::Session;
#[cfg(feature = "local-retouch")]
use ort::value::{TensorElementType, ValueType};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::Arc,
};

mod artifacts;
#[cfg(feature = "local-retouch")]
pub(crate) mod candidate;
mod contract;
mod features;
pub mod glasses;
mod hyq;
mod inference;
mod input;
mod optimized;
mod prepared;
mod preset;
mod qyd;
mod runtime;
#[cfg(feature = "local-retouch")]
pub mod sxb;
pub mod teeth;
mod telemetry;
mod tensor;
mod warmup;

use artifacts::{verify_retouch_model, VerifiedRetouchModel};
use contract::SessionContract;
use prepared::{apply_preserved_endpoint_transition, validate_degree};
#[cfg(any(feature = "local-retouch", test))]
use runtime::retouch_session_builder_with_ep;

pub use artifacts::RetouchPaths;
pub use hyq::{HyqEyeHeads, HyqEyeModel};
pub use inference::PreparedTextured;
pub use input::{SourceMask, SourceRgb};
pub use prepared::{
    preserve_keep_edit, PreparedEndpoint, PreparedMultiHead6Ch, PRESERVED_CORE_THRESHOLD,
};
pub use preset::{RetouchIdentity, RetouchPreset};
pub use qyd::QydHeads;
pub use telemetry::RetouchModelTelemetry;

/// Provider registered by the loaded session. Individual shape operators may
/// still execute on CPU; the ignored runtime test verifies CUDA node placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetouchExecutionProvider {
    Cpu,
    Cuda,
    CoreMl,
    DirectMl,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WarmedShapeKey {
    pub provider: &'static str,
    pub channels: usize,
    pub height: usize,
    pub width: usize,
    pub input_name: &'static str,
}

impl RetouchExecutionProvider {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Cuda => "CUDA",
            Self::CoreMl => "CoreML",
            Self::DirectMl => "DirectML",
        }
    }
}

/// All observations belong to one loaded session and are discarded together.
#[derive(Default)]
struct WarmedShapes {
    keys: HashSet<WarmedShapeKey>,
    cuda_device_id: Option<i32>,
    post_load_arena: Option<CudaArenaStats>,
    last_inferred_shape: Option<(usize, usize, usize)>,
    // Owned by the same pool slot; eviction or a device retry drops both sessions.
    glasses_gate: Option<Box<RetouchEndpointModel>>,
}

impl WarmedShapes {
    fn insert(&mut self, key: WarmedShapeKey) {
        self.keys.insert(key);
    }
}

/// Explicit model-path loader with lazy ONNX Runtime session initialization.
pub struct RetouchEndpointModel {
    preset: RetouchPreset,
    paths: RetouchPaths,
    session: Option<Session>,
    prefer_cuda: bool,
    cuda_device_override: Option<i32>,
    strict_gpu: bool,
    execution_provider: Option<RetouchExecutionProvider>,
    cuda_fallback_reason: Option<String>,
    verified_model: Option<VerifiedRetouchModel>,
    inference_ms: f64,
    cache_dir: Option<PathBuf>,
    cache_store: Option<Arc<pm_cache::CacheStore>>,
    warmed_shapes: WarmedShapes,
}

impl RetouchEndpointModel {
    /// CPU-only numerical baseline. ORT uses the configured CPU intra-op thread count.
    pub fn new_research(preset: RetouchPreset, paths: RetouchPaths) -> Result<Self> {
        ensure!(
            preset != RetouchPreset::HairSmooth,
            "Hair Smooth requires paired M0/M1 inference"
        );
        let verified_model = Some(verify_retouch_model(&paths.model)?);
        Ok(Self {
            preset,
            paths,
            session: None,
            prefer_cuda: false,
            cuda_device_override: None,
            strict_gpu: false,
            execution_provider: None,
            cuda_fallback_reason: None,
            verified_model,
            inference_ms: 0.0,
            cache_dir: None,
            cache_store: None,
            warmed_shapes: WarmedShapes::default(),
        })
    }

    pub fn actual_model_sha256(&mut self) -> Result<[u8; 32]> {
        let verified = match verify_retouch_model(&self.paths.model) {
            Ok(verified) => verified,
            Err(error) => {
                self.unload_session();
                return Err(error);
            }
        };
        if self
            .verified_model
            .as_ref()
            .is_some_and(|old| old != &verified)
        {
            self.unload_session();
        }
        let digest = verified.combined_digest();
        self.verified_model = Some(verified);
        Ok(digest)
    }

    /// Prefer accelerated execution in strict degradation order (primary GPU -> secondary GPUs -> CPU).
    /// Honors the shared PM_AI_CPU override. Uses the library selected by
    /// configure_ort_library / ORT_DYLIB_PATH through ensure_ort_dylib.
    pub fn new_accelerated(preset: RetouchPreset, paths: RetouchPaths) -> Result<Self> {
        let mut model = Self::new_research(preset, paths)?;
        model.prefer_cuda = true;
        Ok(model)
    }

    /// Pin accelerated execution strictly to one CUDA device ordinal without internal
    /// cross-device or CPU fallback (callers managing per-device budget/pool keys own
    /// the ordered fallback chain across GPUs and CPU).
    pub fn new_cuda_on_device(
        preset: RetouchPreset,
        paths: RetouchPaths,
        cuda_device_id: i32,
    ) -> Result<Self> {
        let mut model = Self::new_research(preset, paths)?;
        model.prefer_cuda = true;
        model.cuda_device_override = Some(cuda_device_id);
        model.strict_gpu = true;
        Ok(model)
    }

    /// Pin accelerated execution to the platform GPU provider without silent internal CPU
    /// fallback (used for non-CUDA GPU targets such as CoreML/DirectML under pool ownership).
    pub fn new_accelerated_strict(preset: RetouchPreset, paths: RetouchPaths) -> Result<Self> {
        let mut model = Self::new_research(preset, paths)?;
        model.prefer_cuda = true;
        model.strict_gpu = true;
        Ok(model)
    }

    /// Release the ONNX Runtime session so the model path can be loaded again.
    pub fn unload_session(&mut self) {
        self.session = None;
        self.execution_provider = None;
        self.warmed_shapes = WarmedShapes::default();
    }

    pub fn set_cache_store(&mut self, store: Option<Arc<pm_cache::CacheStore>>) {
        self.cache_store = store;
    }

    pub fn identity(&self) -> RetouchIdentity {
        self.preset.identity()
    }

    pub fn preset(&self) -> RetouchPreset {
        self.preset
    }

    pub fn model_path(&self) -> &Path {
        &self.paths.model
    }

    /// Optional writable cache for derived optimized graphs keyed by `pm_cache::FileStamp`.
    pub fn set_cache_dir(&mut self, directory: Option<PathBuf>) {
        self.cache_dir = directory;
    }
}

#[cfg(test)]
use crate::model_source::{ensure_digest_current, VerifiedFileDigest};
#[cfg(test)]
use anyhow::Context;
#[cfg(test)]
use artifacts::{runtime_file_digest, verify_model};
#[cfg(test)]
use inference::is_cuda_oom_message;
#[cfg(test)]
use serde_json::Value;
#[cfg(test)]
use sha2::{Digest, Sha256};
#[cfg(test)]
use std::fs::File;
#[cfg(test)]
use tensor::{pack_masked_nchw, pack_nchw, unpack_endpoint};

#[cfg(test)]
fn file_sha(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("read test image {}", path.display()))?;
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

impl RetouchEndpointModel {
    #[cfg(test)]
    fn optimized_cache_key(
        preset: RetouchPreset,
        model: &pm_cache::FileStamp,
        provider: &str,
        cuda_device: Option<i32>,
        render_device: &str,
        runtime: &pm_cache::FileStamp,
    ) -> String {
        Self::optimized_cache_key_with_external(
            preset,
            model,
            None,
            provider,
            cuda_device,
            render_device,
            runtime,
        )
    }

    #[cfg(test)]
    fn optimized_cache_path_with_runtime(
        &self,
        directory: &Path,
        provider: &str,
        runtime_path: &Path,
    ) -> Result<std::path::PathBuf> {
        let cuda_dev = self
            .cuda_device_override
            .or_else(crate::session::cuda_device_id);
        self.optimized_cache_target_with_runtime(directory, provider, cuda_dev, runtime_path)
            .map(|(path, _)| path)
    }
}

#[cfg(test)]
mod feature_tests;
#[cfg(test)]
pub(crate) mod digest_tests;
#[cfg(test)]
mod tests;
