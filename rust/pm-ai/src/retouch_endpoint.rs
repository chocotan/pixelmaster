//! CPU baseline and CUDA-first executor for strength-100 retouch models.
//!
//! Research callers select an explicit model path. Production SDK requests verify
//! the selected release and export report before acquiring a pooled session.
//!
//! Input: interleaved RGB float32 in [0,1], padded on bottom/right by edge repeat
//! to a multiple of 16, packed NCHW. RGBMask4 additionally packs an explicit mask
//! with zero padding. Output is a finished full-strength endpoint, NOT a LinearLight
//! control layer. Clip once, crop padding, cache owned S and E. Ordinary degree
//! control is `S + (E-S)*degree/100`; BodyNeutralGray instead uses the same cached m
//! and `sat(2*m*degree/100)/sat(2*m)`. Never apply a second soft mask or LinearLight.
//! Native RAW/color-domain, multi-person ROI, and full-resolution production
//! qualification remain outside this module's contract.

use crate::session::CudaArenaStats;
use anyhow::{ensure, Context, Result};
use ndarray::Array4;
use ort::{session::Session, value::{TensorElementType, ValueType}};
use rayon::prelude::*;
#[cfg(test)]
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
#[cfg(test)]
use std::fs::File;
use crate::model_source::{ensure_digest_current, ModelLoader, VerifiedFileDigest};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

#[cfg(feature = "local-retouch")]
pub(crate) mod candidate;
mod features;
pub mod glasses;
mod hyq;
mod inference;
mod preset;
mod qyd;
#[cfg(feature = "local-retouch")]
pub mod sxb;
pub mod teeth;
mod tensor;
#[cfg(test)]
mod feature_tests;
#[cfg(test)]
pub(crate) mod digest_tests;

#[cfg(test)]
use inference::is_cuda_oom_message;
pub use preset::{RetouchIdentity, RetouchPreset};
pub use inference::PreparedTextured;
pub use hyq::{HyqEyeHeads, HyqEyeModel};
pub use qyd::QydHeads;
#[cfg(test)]
use tensor::{pack_masked_nchw, pack_nchw, unpack_endpoint};

/// Minimum preserved mask strength treated as strict zero-leak core (e.g. iris core).
/// Pixels with `preserved >= PRESERVED_CORE_THRESHOLD` copy `source` identically
/// (`max_abs == 0.0`), while `(0.0, PRESERVED_CORE_THRESHOLD)` forms a smooth rim.
pub const PRESERVED_CORE_THRESHOLD: f32 = 0.85;

/// Returns the edit retention factor in `[0.0, 1.0]` for a normalized `preserved` value:
/// `0.0` at or above [`PRESERVED_CORE_THRESHOLD`] (exact core preservation) and
/// `1.0 - smoothstep(0, PRESERVED_CORE_THRESHOLD, preserved)` across the transition rim.
#[inline]
pub fn preserve_keep_edit(preserved: f32) -> f32 {
    let p = preserved.clamp(0.0, 1.0);
    if p <= 0.0 {
        return 1.0;
    }
    if p >= PRESERVED_CORE_THRESHOLD {
        return 0.0;
    }
    let t = p / PRESERVED_CORE_THRESHOLD;
    let smooth_preserve = t * t * (3.0 - 2.0 * t);
    (1.0 - smooth_preserve).clamp(0.0, 1.0)
}

#[derive(Clone, Debug)]
pub struct RetouchPaths {
    pub model: PathBuf,
    pub report: PathBuf,
    /// Optional provenance metadata, never a model-loading requirement.
    pub reference_manifest: Option<PathBuf>,
}

impl RetouchPaths {
    pub fn from_model(model: impl AsRef<Path>) -> Self {
        let model = model.as_ref().to_path_buf();
        let mut report = model.as_os_str().to_owned();
        report.push(".export.json");
        Self { model, report: report.into(), reference_manifest: None }
    }
}

/// Owned, validated interleaved RGB. No image decoding or color conversion occurs here.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceRgb {
    width: usize,
    height: usize,
    pixels: Vec<f32>,
}

impl SourceRgb {
    pub fn new(width: usize, height: usize, pixels: Vec<f32>) -> Result<Self> {
        ensure!(width > 0 && height > 0, "empty retouch input");
        let len = width.checked_mul(height).and_then(|n| n.checked_mul(3))
            .context("retouch image extent overflow")?;
        ensure!(pixels.len() == len, "retouch input RGB length does not match extent");
        ensure!(pixels.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p)),
                "retouch input must be finite RGB float32 in [0,1]");
        Ok(Self { width, height, pixels })
    }
    pub fn width(&self) -> usize { self.width }
    pub fn height(&self) -> usize { self.height }
    pub fn pixels(&self) -> &[f32] { &self.pixels }
}

/// Owned single-channel mask in the same coordinates as SourceRgb (row-major HW).
/// Nonzero soft values condition the network; they never scale its endpoint again.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceMask {
    width: usize,
    height: usize,
    pixels: Vec<f32>,
}

impl SourceMask {
    pub fn new(width: usize, height: usize, pixels: Vec<f32>) -> Result<Self> {
        ensure!(width > 0 && height > 0, "empty retouch mask");
        let len = width.checked_mul(height).context("retouch mask extent overflow")?;
        ensure!(pixels.len() == len, "retouch mask length does not match extent");
        ensure!(pixels.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p)),
                "retouch mask must be finite float32 in [0,1]");
        Ok(Self { width, height, pixels })
    }
    pub fn width(&self) -> usize { self.width }
    pub fn height(&self) -> usize { self.height }
    pub fn pixels(&self) -> &[f32] { &self.pixels }
    fn validate_source(&self, source: &SourceRgb) -> Result<()> {
        ensure!(self.width == source.width && self.height == source.height,
                "retouch mask/source coordinates must match");
        Ok(())
    }
}

/// Owns the source and clipped endpoint. Slider updates do no inference.
#[derive(Clone, Debug)]
pub struct PreparedEndpoint {
    preset: RetouchPreset,
    source: SourceRgb,
    endpoint: SourceRgb,
    blend_mask: Option<SourceMask>,
}

impl PreparedEndpoint {
    fn from_raw(source: &SourceRgb, raw: Vec<f32>, preset: RetouchPreset) -> Result<Self> {
        ensure!(raw.len() == source.pixels.len(), "retouch endpoint length mismatch");
        ensure!(raw.iter().all(|p| p.is_finite()), "nonfinite retouch endpoint");
        let pixels = raw.into_iter().map(|p| p.clamp(0.0, 1.0)).collect();
        let endpoint = SourceRgb::new(source.width, source.height, pixels)?;
        Ok(Self { preset, source: source.clone(), endpoint, blend_mask: None })
    }
    pub fn preset(&self) -> RetouchPreset { self.preset }
    pub fn source(&self) -> &SourceRgb { &self.source }
    pub fn endpoint(&self) -> &SourceRgb { &self.endpoint }
    /// Present only for BodyNeutralGray's saturating cached degree control.
    pub fn blend_mask(&self) -> Option<&SourceMask> { self.blend_mask.as_ref() }
    pub fn at(&self, degree: f32) -> Result<SourceRgb> {
        validate_degree(degree)?;
        if degree == 0.0 { return Ok(self.source.clone()); }
        if degree == 100.0 { return Ok(self.endpoint.clone()); }
        let alpha = degree / 100.0;
        let pixels = self.source.pixels.iter().zip(&self.endpoint.pixels).enumerate()
            .map(|(i, (&s, &e))| {
                let amount = if let Some(mask) = &self.blend_mask {
                    let twice_m = 2.0 * mask.pixels[i / 3];
                    if twice_m == 0.0 { return s; }
                    (twice_m * alpha).min(1.0) / twice_m.min(1.0)
                } else { alpha };
                s + (e - s) * amount
            }).collect();
        SourceRgb::new(self.source.width, self.source.height, pixels)
    }
}

fn validate_degree(degree: f32) -> Result<()> {
    ensure!(degree.is_finite() && (0.0..=100.0).contains(&degree),
            "degree must be finite in [0,100]");
    Ok(())
}

#[cfg(test)]
fn file_sha(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("read test image {}", path.display()))?;
    let digest: [u8; 32] = Sha256::digest(&bytes).into();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn runtime_file_digest(path: &Path) -> Result<VerifiedFileDigest> {
    VerifiedFileDigest::from_path(path)
}

fn verify_model(path: &Path) -> Result<VerifiedFileDigest> {
    let metadata = path
        .metadata()
        .with_context(|| format!("open retouch model {}", path.display()))?;
    ensure!(
        metadata.is_file() && metadata.len() > 0,
        "retouch model must be a nonempty file"
    );
    VerifiedFileDigest::from_path(path)
}

fn external_data_candidate(model_path: &Path) -> Option<PathBuf> {
    let mut os = model_path.as_os_str().to_os_string();
    os.push(".data");
    let candidate = PathBuf::from(os);
    candidate.is_file().then_some(candidate)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VerifiedRetouchModel {
    graph: VerifiedFileDigest,
    external_data: Option<(PathBuf, VerifiedFileDigest)>,
}

impl VerifiedRetouchModel {
    fn ensure_current(&self, model_path: &Path) -> Result<()> {
        ensure_digest_current(model_path, &self.graph)?;
        match &self.external_data {
            Some((ext_path, ext_digest)) => ensure_digest_current(ext_path, ext_digest)?,
            None => ensure!(
                external_data_candidate(model_path).is_none(),
                "external retouch weights appeared while verifying {}",
                model_path.display()
            ),
        }
        Ok(())
    }

    fn combined_digest(&self) -> [u8; 32] {
        let Some((_, ext)) = &self.external_data else {
            return self.graph.digest;
        };
        let mut hash = Sha256::new();
        hash.update(b"pm-retouch-model-v1\0");
        hash.update(self.graph.digest);
        hash.update(ext.digest);
        hash.finalize().into()
    }

    fn total_bytes(&self) -> u64 {
        self.graph.stamp.byte_len.saturating_add(
            self.external_data
                .as_ref()
                .map_or(0, |(_, ext)| ext.stamp.byte_len),
        )
    }

    fn is_strong(&self) -> bool {
        self.graph.stamp.is_strong()
            && self
                .external_data
                .as_ref()
                .is_none_or(|(_, ext)| ext.stamp.is_strong())
    }
}

fn verify_retouch_model(path: &Path) -> Result<VerifiedRetouchModel> {
    let graph = verify_model(path)?;
    let external_data = match external_data_candidate(path) {
        Some(ext_path) => {
            let ext_digest = VerifiedFileDigest::from_path(&ext_path).with_context(|| {
                format!("verify external retouch weights {}", ext_path.display())
            })?;
            Some((ext_path, ext_digest))
        }
        None => None,
    };
    Ok(VerifiedRetouchModel {
        graph,
        external_data,
    })
}

#[derive(Clone, Copy)]
enum SessionContract {
    Endpoint,
    TexturedAligned142,
    HyqEye,
    QydDualHead,
    WocanSeg,
    Teeth,
    Glasses,
    GlassesGate,
}

impl SessionContract {
    fn validate(self, session: &Session) -> Result<()> {
        match self {
            Self::HyqEye => return hyq::validate_session(session),
            Self::QydDualHead => return qyd::validate_session(session, false),
            Self::WocanSeg => return qyd::validate_session(session, true),
            Self::Teeth => return teeth::validate_session(session),
            Self::Glasses => return glasses::validate_session(session),
            Self::GlassesGate => return glasses::validate_gate(session),
            _ => {}
        }
        let in_count = session.inputs().len();
        let out_count = session.outputs().len();
        let valid_single_in = in_count == 1
            && (out_count == 1
                || (matches!(self, Self::Endpoint)
                    && ((out_count == 2
                        && session.outputs().iter().any(|o| o.name() == "alpha")
                        && session.outputs().iter().any(|o| o.name() == "pred_rgb"))
                        || (out_count == 3
                            && session.outputs().iter().any(|o| o.name() == "alpha_raw")
                            && session.outputs().iter().any(|o| o.name() == "B")
                            && session.outputs().iter().any(|o| o.name() == "A")))));
        let valid_ref_affine = matches!(self, Self::Endpoint)
            && in_count == 4
            && out_count == 2
            && session.inputs().iter().any(|i| i.name() == "body_rgb")
            && session.inputs().iter().any(|i| i.name() == "body_mask")
            && session.inputs().iter().any(|i| i.name() == "ref_rgb")
            && session.inputs().iter().any(|i| i.name() == "ref_mask")
            && session.outputs().iter().any(|o| o.name() == "affine9")
            && session.outputs().iter().any(|o| o.name() == "alpha_raw");
        ensure!(
            valid_single_in || valid_ref_affine,
            "retouch session contract mismatch: unsupported signature ({} inputs, {} outputs)",
            in_count,
            out_count
        );
        if let Self::TexturedAligned142 = self {
            let input = &session.inputs()[0];
            let output = &session.outputs()[0];
            ensure!(input.name() == "3597708705", "Textured input name mismatch");
            ensure!(output.name() == "2294125226", "Textured output name mismatch");
            let expected = [1i64, 4, 384, 320];
            let check = |outlet: &ort::value::Outlet, label: &str| -> Result<()> {
                ensure!(
                    matches!(outlet.dtype(), ValueType::Tensor { ty, shape, .. }
                        if *ty == TensorElementType::Float32
                            && shape.iter().copied().eq(expected)),
                    "Textured {label} must be fixed-shape FP32 [1,4,384,320]"
                );
                Ok(())
            };
            check(input, "input")?;
            check(output, "output")?;
        }
        Ok(())
    }
}

enum OrtCacheLoadFailure {
    /// Fatal or unrecognized load error (device loss, OOM, permission denied, I/O/FD/driver) —
    /// preserve the cached `.ort` file and propagate immediately.
    Fatal,
    /// Cached `.ort` vanished concurrently (e.g. LRU prune) — rebuild without unlinking.
    Missing,
    /// Corrupt/incompatible `.ort` graph/protobuf/flatbuffer — unlink if stamp still matches, rebuild once.
    CorruptOrIncompatible,
}

fn commit_cached_ort_model(
    builder: &ort::session::builder::SessionBuilder,
    path: &Path,
) -> std::result::Result<Session, ort::Error> {
    let fast_builder = builder
        .clone()
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Disable)
        .and_then(|b| b.with_config_entry("session.use_memory_mapped_ort_model", "1"))
        .ok();
    if let Some(mut fast) = fast_builder {
        match fast.commit_from_file(path) {
            Ok(session) => return Ok(session),
            Err(_) => {}
        }
    }
    builder.clone().commit_from_file(path)
}

fn classify_ort_cache_load_error(message: &str) -> OrtCacheLoadFailure {
    let lower = message.to_ascii_lowercase();
    if crate::session::is_cuda_device_loss_message(&lower)
        || inference::is_cuda_oom_message(&lower)
        || lower.contains("bad_alloc")
        || lower.contains("cannot allocate memory")
        || lower.contains("enomem")
        || lower.contains("permission denied")
        || lower.contains("access is denied")
        || lower.contains("operation not permitted")
        || lower.contains("eacces")
        || lower.contains("eperm")
    {
        return OrtCacheLoadFailure::Fatal;
    }
    if lower.contains("no such file")
        || lower.contains("does not exist")
        || lower.contains("file doesn't exist")
        || lower.contains("enoent")
    {
        return OrtCacheLoadFailure::Missing;
    }
    const CORRUPT_OR_INCOMPATIBLE_PATTERNS: &[&str] = &[
        "protobuf",
        "invalid_protobuf",
        "flatbuffer",
        "corrupt",
        "invalid model",
        "invalid graph",
        "invalid_graph",
        "ort format",
        "unsupported opset",
        "deserializ",
        "failed to parse",
        "unexpected eof",
        "truncated",
        "bad magic",
    ];
    if CORRUPT_OR_INCOMPATIBLE_PATTERNS
        .iter()
        .any(|pattern| lower.contains(pattern))
    {
        return OrtCacheLoadFailure::CorruptOrIncompatible;
    }
    OrtCacheLoadFailure::Fatal
}

static ORT_KEY_LOCKS: OnceLock<(Mutex<HashSet<PathBuf>>, Condvar)> = OnceLock::new();

struct InProcessKeyLock {
    key: PathBuf,
}

impl InProcessKeyLock {
    fn acquire(key: PathBuf) -> Self {
        let (mutex, condvar) =
            ORT_KEY_LOCKS.get_or_init(|| (Mutex::new(HashSet::new()), Condvar::new()));
        let mut active = mutex.lock().unwrap_or_else(|p| p.into_inner());
        while active.contains(&key) {
            active = condvar.wait(active).unwrap_or_else(|p| p.into_inner());
        }
        active.insert(key.clone());
        Self { key }
    }

    fn try_acquire(key: PathBuf) -> Option<Self> {
        let (mutex, _) =
            ORT_KEY_LOCKS.get_or_init(|| (Mutex::new(HashSet::new()), Condvar::new()));
        let mut active = mutex.lock().unwrap_or_else(|p| p.into_inner());
        if active.contains(&key) {
            return None;
        }
        active.insert(key.clone());
        Some(Self { key })
    }
}

impl Drop for InProcessKeyLock {
    fn drop(&mut self) {
        if let Some((mutex, condvar)) = ORT_KEY_LOCKS.get() {
            let mut active = mutex.lock().unwrap_or_else(|p| p.into_inner());
            active.remove(&self.key);
            condvar.notify_all();
        }
    }
}

struct OrtKeyLockGuard {
    _file: std::fs::File,
    _in_process: InProcessKeyLock,
}

fn acquire_ort_key_lock(lock_path: &Path) -> Result<OrtKeyLockGuard> {
    let in_process = InProcessKeyLock::acquire(lock_path.to_path_buf());
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .with_context(|| format!("open ORT cache lock {}", lock_path.display()))?;
    file.lock()
        .with_context(|| format!("lock ORT cache {}", lock_path.display()))?;
    Ok(OrtKeyLockGuard {
        _file: file,
        _in_process: in_process,
    })
}

fn try_acquire_ort_key_lock(lock_path: &Path) -> Option<OrtKeyLockGuard> {
    let in_process = InProcessKeyLock::try_acquire(lock_path.to_path_buf())?;
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .ok()?;
    // Non-blocking lock: skip entries currently locked (`WouldBlock`) or on OS lock errors.
    file.try_lock().ok()?;
    Some(OrtKeyLockGuard {
        _file: file,
        _in_process: in_process,
    })
}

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

/// Runtime telemetry snapshot for GPU pool budgeting and ExecutionContract reporting.
#[derive(Clone, Debug, PartialEq)]
pub struct RetouchModelTelemetry {
    pub preset: RetouchPreset,
    pub model_path: PathBuf,
    pub input_channels: usize,
    pub output_channels: usize,
    pub canonical_prewarm_shape: (usize, usize),
    pub model_weight_bytes: u64,
    pub estimated_workspace_bytes: u64,
    pub estimated_resident_bytes: u64,
    pub session_loaded: bool,
    pub prefers_cuda: bool,
    pub execution_provider: Option<RetouchExecutionProvider>,
    pub cuda_device_id: Option<i32>,
    pub cuda_fallback_reason: Option<String>,
    pub warmed_shape_count: usize,
    pub inference_ms: f64,
}

#[inline]
fn apply_preserved_endpoint_transition(
    source: &SourceRgb,
    mask: &SourceMask,
    preserved_mask: Option<&SourceMask>,
    endpoint: &mut [f32],
) {
    let apply_chunk = |base_i: usize, ep_chunk: &mut [f32], mask_chunk: &[f32], pm_chunk: Option<&[f32]>| {
        let src_base = base_i * 3;
        for (local_i, &m) in mask_chunk.iter().enumerate() {
            let keep = if m == 0.0 {
                0.0
            } else {
                pm_chunk.map_or(1.0, |pm| preserve_keep_edit(pm[local_i]))
            };
            if keep >= 1.0 {
                continue;
            }
            let p3 = local_i * 3;
            let sp3 = src_base + p3;
            if keep <= 0.0 {
                ep_chunk[p3..p3 + 3].copy_from_slice(&source.pixels[sp3..sp3 + 3]);
            } else {
                for c in 0..3 {
                    let s = source.pixels[sp3 + c];
                    ep_chunk[p3 + c] = s + (ep_chunk[p3 + c] - s) * keep;
                }
            }
        }
    };
    if mask.pixels.len() >= 65_536 {
        const CHUNK: usize = 8192;
        if let Some(pm) = preserved_mask {
            endpoint
                .par_chunks_mut(CHUNK * 3)
                .zip(mask.pixels.par_chunks(CHUNK))
                .zip(pm.pixels.par_chunks(CHUNK))
                .enumerate()
                .for_each(|(ci, ((ep_chunk, mask_chunk), pm_chunk))| {
                    apply_chunk(ci * CHUNK, ep_chunk, mask_chunk, Some(pm_chunk));
                });
        } else {
            endpoint
                .par_chunks_mut(CHUNK * 3)
                .zip(mask.pixels.par_chunks(CHUNK))
                .enumerate()
                .for_each(|(ci, (ep_chunk, mask_chunk))| {
                    apply_chunk(ci * CHUNK, ep_chunk, mask_chunk, None);
                });
        }
    } else {
        apply_chunk(0, endpoint, &mask.pixels, preserved_mask.map(|pm| pm.pixels.as_slice()));
    }
}

fn retouch_session_builder_with_ep(
    ep: Option<ort::execution_providers::ExecutionProviderDispatch>,
    cuda_dev: Option<i32>,
) -> Result<ort::session::builder::SessionBuilder> {
    let is_gpu = ep.is_some();
    anyhow::ensure!(cuda_dev.is_none_or(|id| is_gpu && id >= 0), "invalid CUDA device binding");
    let provider = ep.unwrap_or_else(|| ort::ep::CPU::default().build().error_on_failure());
    // The LRU owns this arena: eviction drops its scratch along with the model weights.
    let builder = Session::builder().map_err(|e| anyhow::anyhow!("ORT builder: {e:?}"))?
        .with_no_environment_execution_providers()
        .map_err(|e| anyhow::anyhow!("disable global GPU providers: {e:?}"))?
        .with_execution_providers([provider])
        .map_err(|e| anyhow::anyhow!("retouch provider registration: {e:?}"))?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("ORT optimization: {e:?}"))?
        .with_intra_threads(if is_gpu { 1 } else { crate::session::cpu_intra_threads() })
        .map_err(|e| anyhow::anyhow!("ORT threads: {e:?}"))?;
    Ok(builder)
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
    cache_dir: Option<std::path::PathBuf>,
    cache_store: Option<Arc<pm_cache::CacheStore>>,
    warmed_shapes: WarmedShapes,
}

impl RetouchEndpointModel {
    /// Unchanged CPU-only, four-thread numerical baseline.
    pub fn new_research(preset: RetouchPreset, paths: RetouchPaths) -> Result<Self> {
        ensure!(preset != RetouchPreset::HairSmooth, "Hair Smooth requires paired M0/M1 inference");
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

    /// True stage input shape aligned to `StageSpec::RoiPatch.edge` or single-tile contract
    /// (never speculatively runs a 2048px dummy tensor at startup).
    pub fn canonical_prewarm_shape(&self) -> (usize, usize) {
        if self.native_glasses_input().is_some() { return (384, 768); }
        Self::canonical_shape(self.preset)
    }

    pub fn canonical_shape(preset: RetouchPreset) -> (usize, usize) {
        preset.canonical_shape()
    }

    fn native_rgb_input(&self) -> Option<&'static str> {
        self.native_teeth_input().or_else(|| self.native_glasses_input())
    }

    fn runtime_input_channels(&self) -> usize {
        if self.native_rgb_input().is_some() { 3 } else { self.preset.input_channels() }
    }

    fn runtime_input_name(&self) -> &'static str {
        if let Some(name) = self.native_rgb_input() { return name; }
        if self.preset == RetouchPreset::FaceTexturedSmooth { "3597708705" }
        else if self.preset == RetouchPreset::EyeBag { "t39" }
        else if self.preset == RetouchPreset::EyeAegyosalSeg { "t126" }
        else if self.preset.input_channels() == 4 { "rgb_mask" }
        else { "input" }
    }

    pub fn is_shape_warmed(&self, height: usize, width: usize) -> bool {
        let Some(ep) = self.execution_provider else {
            return false;
        };
        let channels = self.runtime_input_channels();
        let input_name = self.runtime_input_name();
        self.session.is_some()
            && self.warmed_shapes.keys.contains(&WarmedShapeKey {
                provider: ep.label(),
                channels,
                height,
                width,
                input_name,
            })
    }

    pub fn warmed_shape_count(&self) -> usize {
        self.warmed_shapes.keys.len()
    }

    pub fn cuda_arena_stats(&self) -> Option<CudaArenaStats> {
        crate::session::session_cuda_arena_stats(self.session.as_ref()?, self.warmed_shapes.cuda_device_id?).ok()
    }

    pub fn post_load_arena_stats(&self) -> Option<CudaArenaStats> {
        self.warmed_shapes.post_load_arena
    }

    /// Actual successful input after padding, excluding speculative warmup and cache hits.
    pub fn last_inferred_shape(&self) -> Option<(usize, usize, usize)> {
        self.warmed_shapes.last_inferred_shape
    }

    /// Cumulative ORT run wall time, excluding loading, tensor packing and composition.
    pub fn inference_ms(&self) -> f64 { self.inference_ms }
    /// Load and prewarm the verified session at its real stage shape without swallowing errors.
    pub fn prewarm(&mut self) -> Result<()> {
        let (h, w) = self.canonical_prewarm_shape();
        self.prewarm_shape(h, w)
    }

    pub fn prewarm_shape(&mut self, height: usize, width: usize) -> Result<()> {
        ensure!(
            height > 0 && width > 0 && height.max(width) < 2048,
            "prewarm shape {}x{} exceeds bounded non-speculative startup limit (<2048)",
            width,
            height
        );
        if matches!(self.preset, RetouchPreset::EyeBag | RetouchPreset::EyeAegyosalSeg) {
            return self.prewarm_qyd_wocan(height, width);
        }
        ensure!(self.preset != RetouchPreset::FaceTexturedSmooth || (height, width) == self.canonical_prewarm_shape(),
            "FaceTexturedSmooth prewarm shape must be 384x320");
        self.session()?;
        // Do not run the eye-band graph until an eligible face reaches repair.
        if self.native_glasses_input().is_some() { return Ok(()); }
        let fixed_hw = self
            .session
            .as_ref()
            .and_then(|s| inference::session_fixed_input_hw(s));
        let (run_h, run_w) = fixed_hw.unwrap_or((height, width));
        if self.native_teeth_input().is_some() {
            teeth::check_size(run_w, run_h)?;
        }
        let channels = self.runtime_input_channels();
        let input_name = self.runtime_input_name();
        let Some(ep) = self.execution_provider else {
            return Ok(());
        };
        let key = WarmedShapeKey {
            provider: ep.label(),
            channels,
            height,
            width,
            input_name,
        };
        let run_key = WarmedShapeKey {
            provider: ep.label(),
            channels,
            height: run_h,
            width: run_w,
            input_name,
        };
        if self.warmed_shapes.keys.contains(&key) || self.warmed_shapes.keys.contains(&run_key) {
            self.warmed_shapes.insert(key);
            return Ok(());
        }
        if matches!(
            ep,
            RetouchExecutionProvider::Cuda
                | RetouchExecutionProvider::CoreMl
                | RetouchExecutionProvider::DirectMl
        ) {
            let is_ref_affine4 = self
                .session
                .as_ref()
                .is_some_and(|s| s.inputs().len() == 4);
            let run_res = if is_ref_affine4 {
                let b_rgb = ort::value::Value::from_array(Array4::<f32>::zeros((1, 3, run_h, run_w)))
                    .map_err(|e| anyhow::anyhow!("prewarm body_rgb tensor: {e:?}"))?;
                let b_msk = ort::value::Value::from_array(Array4::<f32>::zeros((1, 1, run_h, run_w)))
                    .map_err(|e| anyhow::anyhow!("prewarm body_mask tensor: {e:?}"))?;
                let r_rgb = ort::value::Value::from_array(Array4::<f32>::zeros((1, 3, run_h, run_w)))
                    .map_err(|e| anyhow::anyhow!("prewarm ref_rgb tensor: {e:?}"))?;
                let r_msk = ort::value::Value::from_array(Array4::<f32>::zeros((1, 1, run_h, run_w)))
                    .map_err(|e| anyhow::anyhow!("prewarm ref_mask tensor: {e:?}"))?;
                let session = self.session()?;
                let shrink_dev = crate::session::session_cuda_shrink_device(session);
                let run = crate::inference_cancellation::InferenceRun::new_with_cuda(shrink_dev)
                    .map_err(|e| anyhow::anyhow!("prewarm run options: {e:?}"))?;
                session
                    .run_with_options(
                        ort::inputs![
                            "body_rgb" => b_rgb.view(),
                            "body_mask" => b_msk.view(),
                            "ref_rgb" => r_rgb.view(),
                            "ref_mask" => r_msk.view(),
                        ],
                        &run.options,
                    )
                    .map(|_| ())
                    .map_err(|e| format!("{e:?}"))
            } else {
                let mut dummy = if self.preset == RetouchPreset::FaceTexturedSmooth {
                    Array4::<f32>::from_elem((1, channels, run_h, run_w), -1.0)
                } else {
                    Array4::<f32>::zeros((1, channels, run_h, run_w))
                };
                if self.preset == RetouchPreset::FaceTexturedSmooth {
                    dummy.slice_mut(ndarray::s![0, 3, .., ..]).fill(0.0);
                }
                let value = ort::value::Value::from_array(dummy)
                    .map_err(|e| anyhow::anyhow!("prewarm tensor: {e:?}"))?;
                let session = self.session()?;
                let shrink_dev = crate::session::session_cuda_shrink_device(session);
                let run = crate::inference_cancellation::InferenceRun::new_with_cuda(shrink_dev)
                    .map_err(|e| anyhow::anyhow!("prewarm run options: {e:?}"))?;
                session
                    .run_with_options(ort::inputs![input_name => value.view()], &run.options)
                    .map(|_| ())
                    .map_err(|e| format!("{e:?}"))
            };
            if let Err(err) = run_res {
                let preset_key = self.preset.key();
                // Error propagation strictly required: clear session state and never mark warmed!
                self.unload_session();
                anyhow::bail!(
                    "retouch prewarm dummy inference failed for {} ({}x{} {}ch {}): {err}",
                    preset_key,
                    run_w,
                    run_h,
                    channels,
                    ep.label()
                );
            }
        }
        self.warmed_shapes.insert(key);
        self.warmed_shapes.insert(run_key);
        Ok(())
    }
    pub fn identity(&self) -> RetouchIdentity { self.preset.identity() }
    pub fn preset(&self) -> RetouchPreset { self.preset }
    pub fn model_path(&self) -> &Path { &self.paths.model }
    pub fn session_loaded(&self) -> bool { self.session.is_some() }
    /// None until the first nonzero inference initializes a session.
    pub fn execution_provider(&self) -> Option<RetouchExecutionProvider> { self.execution_provider }
    /// True when CUDA acceleration is configured and CPU fallback has not been forced.
    pub fn prefers_cuda(&self) -> bool {
        self.prefer_cuda && self.execution_provider != Some(RetouchExecutionProvider::Cpu)
    }
    /// Active CUDA device ordinal when GPU execution is active or preferred; None for CPU baselines.
    pub fn cuda_device_id(&self) -> Option<i32> {
        match self.execution_provider {
            Some(RetouchExecutionProvider::Cuda) => self.warmed_shapes.cuda_device_id,
            Some(_) => None,
            None if self.prefer_cuda && !crate::session::pm_ai_cpu_enabled() => {
                self.cuda_device_override
                    .or_else(crate::session::active_cuda_device_id)
            }
            None => None,
        }
    }
    /// Exact on-disk model weight size when verified/present, falling back to preset metadata.
    pub fn model_weight_bytes(&self) -> u64 {
        self.verified_model
            .as_ref()
            .map(VerifiedRetouchModel::total_bytes)
            .or_else(|| std::fs::metadata(&self.paths.model).ok().map(|m| m.len()))
            .unwrap_or_else(|| self.preset.model_bytes())
    }
    /// Estimated runtime workspace and activation VRAM needed for an image/tile of `(height, width)`.
    pub fn estimated_workspace_bytes(&self, height: usize, width: usize) -> u64 {
        let h_pad = (height.max(1).div_ceil(16) * 16) as u64;
        let w_pad = (width.max(1).div_ceil(16) * 16) as u64;
        let px = h_pad.saturating_mul(w_pad);
        let io_ch = (self.preset.input_channels() + self.preset.output_channels()) as u64;
        let activations = px.saturating_mul(64 + io_ch).saturating_mul(4);
        let arena_floor = if self.prefers_cuda() {
            32 * 1024 * 1024
        } else {
            16 * 1024 * 1024
        };
        activations.max(arena_floor)
    }
    /// Estimated total resident footprint (weights + compiled ORT session + runtime workspace).
    pub fn estimated_resident_bytes(&self, height: usize, width: usize) -> u64 {
        self.model_weight_bytes()
            .saturating_mul(2)
            .saturating_add(self.estimated_workspace_bytes(height, width))
    }
    /// Snapshot of model weights, EP, CUDA ordinal, workspace budget, and warmup telemetry.
    pub fn telemetry(&self) -> RetouchModelTelemetry {
        let (h, w) = self.canonical_prewarm_shape();
        RetouchModelTelemetry {
            preset: self.preset,
            model_path: self.paths.model.clone(),
            input_channels: self.runtime_input_channels(),
            output_channels: if self.native_rgb_input().is_some() { 4 } else { self.preset.output_channels() },
            canonical_prewarm_shape: (h, w),
            model_weight_bytes: self.model_weight_bytes(),
            estimated_workspace_bytes: self.estimated_workspace_bytes(h, w),
            estimated_resident_bytes: self.estimated_resident_bytes(h, w),
            session_loaded: self.session_loaded(),
            prefers_cuda: self.prefers_cuda(),
            execution_provider: self.execution_provider,
            cuda_device_id: self.cuda_device_id(),
            cuda_fallback_reason: self.cuda_fallback_reason.clone(),
            warmed_shape_count: self.warmed_shape_count(),
            inference_ms: self.inference_ms,
        }
    }
    /// Registration/load error or explicit CPU override; None for the CPU baseline.
    pub fn cuda_fallback_reason(&self) -> Option<&str> { self.cuda_fallback_reason.as_deref() }

    /// Optional writable cache for derived optimized graphs keyed by `pm_cache::FileStamp`.
    pub fn set_cache_dir(&mut self, directory: Option<std::path::PathBuf>) { self.cache_dir=directory; }

    fn optimized_cache_key_with_external(
        preset: RetouchPreset,
        model: &pm_cache::FileStamp,
        external_data: Option<&pm_cache::FileStamp>,
        provider: &str,
        cuda_device: Option<i32>,
        render_device: &str,
        runtime: &pm_cache::FileStamp,
    ) -> String {
        let mut hash = Sha256::new();
        hash.update(b"ort-cache-v4\0");
        hash.update((preset.key().len() as u64).to_le_bytes());
        hash.update(preset.key().as_bytes());
        hash.update(model.digest());
        match external_data {
            Some(ext) => {
                hash.update([1u8]);
                hash.update(ext.digest());
            }
            None => hash.update([0u8]),
        }
        hash.update((provider.len() as u64).to_le_bytes());
        hash.update(provider.as_bytes());
        match cuda_device {
            Some(dev) => {
                hash.update([1u8]);
                hash.update(dev.to_le_bytes());
            }
            None => hash.update([0u8]),
        }
        hash.update((render_device.len() as u64).to_le_bytes());
        hash.update(render_device.as_bytes());
        hash.update(ort::MINOR_VERSION.to_le_bytes());
        hash.update(runtime.digest());
        hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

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

    fn optimized_cache_target_with_runtime(
        &self,
        directory: &Path,
        provider: &str,
        cuda_device: Option<i32>,
        runtime_path: &Path,
    ) -> Result<(std::path::PathBuf, pm_cache::FileStamp)> {
        let model = self
            .verified_model
            .as_ref()
            .context("retouch model has no verified digest")?;
        model.ensure_current(&self.paths.model)?;
        let runtime = runtime_file_digest(runtime_path)?;
        let hex = Self::optimized_cache_key_with_external(
            self.preset,
            &model.graph.stamp,
            model.external_data.as_ref().map(|(_, ext)| &ext.stamp),
            provider,
            cuda_device,
            &crate::session::render_device_cache_key(),
            &runtime.stamp,
        );
        model.ensure_current(&self.paths.model)?;
        ensure_digest_current(runtime_path, &runtime)?;
        let opt_dir = directory.join("optimized-retouch");
        std::fs::create_dir_all(&opt_dir)?;
        Ok((
            opt_dir.join(format!("{}-{}.ort", self.preset.key(), &hex[..24])),
            runtime.stamp,
        ))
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

    /// Enforce bounded 2 GiB quota on `optimized-retouch/` via LRU across published `.ort` files
    /// (preserving other providers/runtime versions currently within budget, and strictly skipping
    /// in-flight `.pending.ort`, `.lock`, and actively locked or freshly republished `.ort` files).
    pub fn prune_optimized_ort_cache(directory: &Path, cap_bytes: u64) -> Result<usize> {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt;

        struct PruneCandidate {
            path: PathBuf,
            len: u64,
            modified: std::time::SystemTime,
            #[cfg(unix)]
            ino: u64,
        }

        let opt_dir = directory.join("optimized-retouch");
        if !opt_dir.is_dir() {
            return Ok(0);
        }
        let mut entries: Vec<PruneCandidate> = Vec::new();
        let mut total_bytes = 0u64;
        for entry in std::fs::read_dir(&opt_dir)? {
            let entry = entry?;
            let path = entry.path();
            let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if file_name.ends_with(".pending.ort")
                || file_name.ends_with(".lock")
                || !file_name.ends_with(".ort")
            {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let modified = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            let len = meta.len();
            total_bytes = total_bytes.saturating_add(len);
            entries.push(PruneCandidate {
                path,
                len,
                modified,
                #[cfg(unix)]
                ino: meta.ino(),
            });
        }
        if total_bytes <= cap_bytes {
            return Ok(0);
        }
        entries.sort_by_key(|c| c.modified);
        let mut removed = 0usize;
        for candidate in entries {
            if total_bytes <= cap_bytes {
                break;
            }
            let lock_path = candidate.path.with_extension("lock");
            let Some(_lock_guard) = try_acquire_ort_key_lock(&lock_path) else {
                continue;
            };
            let current_meta = match std::fs::metadata(&candidate.path) {
                Ok(meta) => meta,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                    total_bytes = total_bytes.saturating_sub(candidate.len);
                    continue;
                }
                Err(_) => continue,
            };
            let Ok(current_modified) = current_meta.modified() else {
                continue;
            };
            if current_modified > candidate.modified {
                continue;
            }
            #[cfg(unix)]
            if current_meta.ino() != candidate.ino {
                continue;
            }
            if std::fs::remove_file(&candidate.path).is_ok() {
                total_bytes = total_bytes.saturating_sub(candidate.len);
                removed += 1;
            }
        }
        Ok(removed)
    }

    fn load_optimized(
        &self,
        contract: SessionContract,
        builder: ort::session::builder::SessionBuilder,
        provider: &str,
        cuda_device: Option<i32>,
    ) -> Result<Session> {
        let verified_ref = self
            .verified_model
            .as_ref()
            .context("retouch model has no verified digest")?;
        // Explicit candidates must run the exact pinned bytes, not a path or derived graph.
        #[cfg(feature = "local-retouch")]
        let key = if matches!(contract, SessionContract::GlassesGate) { "glasses_gate" } else { self.preset.key() };
        #[cfg(feature = "local-retouch")]
        if let Some(bytes) = candidate::bytes(key, verified_ref)? {
            let mut builder = builder;
            return builder.commit_from_memory(&bytes).with_context(|| format!("load pinned {key} candidate"));
        }
        let source = ModelLoader::from_verified_file_with_external(
            &self.paths.model,
            &verified_ref.graph,
            verified_ref
                .external_data
                .as_ref()
                .map(|(ext_path, ext_digest)| (ext_path.as_path(), ext_digest)),
        )?;
        let Some(directory) = &self.cache_dir else {
            return source.load(builder).context("load retouch model");
        };
        let (path, runtime_stamp) = match crate::session::ensure_ort_library_file()
            .and_then(|runtime| {
                self.optimized_cache_target_with_runtime(directory, provider, cuda_device, &runtime)
            })
        {
            Ok(target) => target,
            Err(error) => {
                eprintln!("[pm-ai] optimized cache unavailable: {error:#}");
                return source.load(builder).context("load retouch model");
            }
        };
        // Cross-process `.ort` disk reuse requires strong Unix inode/ctime stamps for
        // the ONNX model, optional external `.data` weights, and the loaded ORT shared library.
        if !(verified_ref.is_strong() && runtime_stamp.is_strong()) {
            return source.load(builder).context("load retouch model");
        }
        if let Ok(ort_stamp) = pm_cache::FileStamp::from_path(&path) {
            match commit_cached_ort_model(&builder, &path) {
                Ok(session) => match contract.validate(&session) {
                    Ok(()) => return Ok(session),
                    Err(error) => {
                        eprintln!(
                            "[pm-ai] discard invalid optimized graph contract: {error:#}"
                        );
                        return self.rebuild_optimized_under_lock(
                            contract,
                            directory,
                            &path,
                            Some(&ort_stamp),
                            verified_ref,
                            &source,
                            builder,
                        );
                    }
                },
                Err(error) => {
                    let msg = format!("{error:?}");
                    match classify_ort_cache_load_error(&msg) {
                        OrtCacheLoadFailure::Fatal => {
                            anyhow::bail!("failed loading optimized retouch graph: {error:?}");
                        }
                        OrtCacheLoadFailure::Missing => {}
                        OrtCacheLoadFailure::CorruptOrIncompatible => {
                            eprintln!(
                                "[pm-ai] discard corrupt/incompatible optimized graph: {error:?}"
                            );
                            return self.rebuild_optimized_under_lock(
                                contract,
                                directory,
                                &path,
                                Some(&ort_stamp),
                                verified_ref,
                                &source,
                                builder,
                            );
                        }
                    }
                }
            }
        }
        self.rebuild_optimized_under_lock(contract, directory, &path, None, verified_ref, &source, builder)
    }

    fn rebuild_optimized_under_lock(
        &self,
        contract: SessionContract,
        directory: &Path,
        path: &Path,
        corrupt_stamp: Option<&pm_cache::FileStamp>,
        verified_ref: &VerifiedRetouchModel,
        source: &ModelLoader,
        builder: ort::session::builder::SessionBuilder,
    ) -> Result<Session> {
        let lock_path = path.with_extension("lock");
        let lock_guard = match acquire_ort_key_lock(&lock_path) {
            Ok(guard) => guard,
            Err(error) => {
                eprintln!("[pm-ai] optimized cache lock unavailable: {error:#}");
                return source.load(builder).context("load retouch model");
            }
        };
        if let Some(bad_stamp) = corrupt_stamp {
            if pm_cache::FileStamp::from_path(path).ok().as_ref() == Some(bad_stamp) {
                let _ = std::fs::remove_file(path);
            }
        }
        // Re-check `.ort` after acquiring lock in case a peer just published it.
        if let Ok(ort_stamp) = pm_cache::FileStamp::from_path(path) {
            match commit_cached_ort_model(&builder, path) {
                Ok(session) => match contract.validate(&session) {
                    Ok(()) => return Ok(session),
                    Err(error) => {
                        eprintln!(
                            "[pm-ai] discard invalid optimized graph contract under lock: {error:#}"
                        );
                        if pm_cache::FileStamp::from_path(path).ok().as_ref() == Some(&ort_stamp) {
                            let _ = std::fs::remove_file(path);
                        }
                    }
                },
                Err(error) => {
                    let msg = format!("{error:?}");
                    match classify_ort_cache_load_error(&msg) {
                        OrtCacheLoadFailure::Fatal => {
                            anyhow::bail!("failed loading optimized retouch graph: {error:?}");
                        }
                        OrtCacheLoadFailure::Missing => {}
                        OrtCacheLoadFailure::CorruptOrIncompatible => {
                            eprintln!(
                                "[pm-ai] discard corrupt/incompatible optimized graph under lock: {error:?}"
                            );
                            if pm_cache::FileStamp::from_path(path).ok().as_ref() == Some(&ort_stamp)
                            {
                                let _ = std::fs::remove_file(path);
                            }
                        }
                    }
                }
            }
        }
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("invalid optimized cache filename")?;
        let temporary = path.with_file_name(format!(
            "{stem}.{}.{}.pending.ort",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let optimized = builder
            .clone()
            .with_optimized_model_path(&temporary)
            .and_then(|b| b.with_config_entry("session.save_model_format", "ORT"));
        let session = match optimized {
            Ok(opt_builder) => source.load(opt_builder),
            Err(error) => {
                drop(lock_guard);
                eprintln!("[pm-ai] optimized graph options unavailable: {error:?}");
                return source.load(builder).context("load retouch model");
            }
        };
        match session {
            Ok(session) => {
                if let Err(error) = contract.validate(&session) {
                    let _ = std::fs::remove_file(&temporary);
                    return Err(error);
                }
                if let Err(error) = verified_ref.ensure_current(&self.paths.model) {
                    let _ = std::fs::remove_file(&temporary);
                    return Err(error);
                }
                let published = match std::fs::rename(&temporary, path) {
                    Ok(()) => true,
                    Err(error) => {
                        eprintln!("[pm-ai] optimized graph cache write: {error}");
                        let _ = std::fs::remove_file(&temporary);
                        false
                    }
                };
                // Release the per-key build lock before running cross-key LRU pruning.
                drop(lock_guard);
                if published {
                    let _ = Self::prune_optimized_ort_cache(
                        directory,
                        pm_cache::CachePartition::OrtOptimizedGraph.cap_bytes(),
                    );
                }
                Ok(session)
            }
            Err(error) => {
                let _ = std::fs::remove_file(&temporary);
                drop(lock_guard);
                let msg = format!("{error:#}");
                if crate::session::is_cuda_device_loss_message(&msg)
                    || inference::is_cuda_oom_message(&msg)
                {
                    return Err(error);
                }
                eprintln!("[pm-ai] optimized graph serialization failed: {error:?}");
                source.load(builder).context("load retouch model")
            }
        }
    }

    fn session(&mut self) -> Result<&mut Session> {
        let contract = match self.preset {
            RetouchPreset::FaceTexturedSmooth => SessionContract::TexturedAligned142,
            RetouchPreset::EyeBag => SessionContract::QydDualHead,
            RetouchPreset::EyeAegyosalSeg => SessionContract::WocanSeg,
            _ => SessionContract::Endpoint,
        };
        self.session_for(contract)
    }

    fn session_for(&mut self, contract: SessionContract) -> Result<&mut Session> {
        let contract = match self.preset {
            RetouchPreset::EyeBag => SessionContract::QydDualHead,
            RetouchPreset::EyeAegyosalSeg => SessionContract::WocanSeg,
            RetouchPreset::GlassesGlare if !matches!(contract, SessionContract::GlassesGate) => SessionContract::Glasses,
            preset if preset.supports_teeth_strip() => SessionContract::Teeth,
            _ => contract,
        };
        if self.session.is_none() {
            // Never silently adopt replacement bytes between pool admission and lazy load.
            self.verified_model
                .as_ref()
                .context("missing retouch model digest")?
                .ensure_current(&self.paths.model)?;
            crate::session::ensure_ort_dylib()?;
            if self.prefer_cuda {
                self.cuda_fallback_reason = None;
                if crate::session::pm_ai_cpu_enabled() {
                    self.cuda_fallback_reason = Some("PM_AI_CPU is enabled".into());
                } else {
                    let policy = crate::session::CudaExecutionPolicy {
                        conv_algo_search: crate::session::configured_conv_algo_search(),
                        conv_max_workspace: false,
                        strict_fp32: true,
                    };
                    let providers = crate::session::accelerated_providers_for_device(
                        policy,
                        self.cuda_device_override,
                        None,
                    );
                    let had_accelerated_provider = !providers.is_empty();
                    let mut last_err: Option<String> = (!had_accelerated_provider)
                        .then(|| "CUDA disabled or unavailable on the selected render adapter".into());
                    for (kind, cuda_dev, ep) in providers {
                        let attempt = retouch_session_builder_with_ep(Some(ep), cuda_dev)
                            .and_then(|builder| self.load_optimized(contract, builder, kind.label(), cuda_dev));
                        match attempt {
                            Ok(session) => {
                                self.warmed_shapes.cuda_device_id = cuda_dev;
                                self.session = Some(session);
                                self.warmed_shapes.post_load_arena = self.cuda_arena_stats();
                                self.execution_provider = Some(match kind {
                                    crate::session::AcceleratedProvider::Cuda => RetouchExecutionProvider::Cuda,
                                    crate::session::AcceleratedProvider::CoreMl => RetouchExecutionProvider::CoreMl,
                                    crate::session::AcceleratedProvider::DirectMl => RetouchExecutionProvider::DirectMl,
                                });
                                last_err = None;
                                break;
                            }
                            Err(error) => {
                                let msg = format!("{error:#}");
                                if self.strict_gpu && crate::session::is_cuda_device_loss_message(&msg) {
                                    return Err(error);
                                }
                                let dev_label = cuda_dev
                                    .map(|d| format!("{}:{d}", kind.label()))
                                    .unwrap_or_else(|| kind.label().to_string());
                                if !self.strict_gpu {
                                    eprintln!(
                                        "[pm-ai] retouch {} {dev_label} session init failed, degrading to next provider: {msg}",
                                        self.preset.key()
                                    );
                                }
                                last_err = Some(msg);
                            }
                        }
                    }
                    self.cuda_fallback_reason = last_err;
                    if let Some(reason) = &self.cuda_fallback_reason {
                        if self.strict_gpu && self.session.is_none() {
                            if let Some(dev) = self.cuda_device_override {
                                anyhow::bail!(
                                    "retouch {} CUDA:{dev} session init failed: {reason}",
                                    self.preset.key()
                                );
                            }
                            anyhow::bail!(
                                "retouch {} GPU session init failed: {reason}",
                                self.preset.key()
                            );
                        }
                        if self.session.is_none() {
                            eprintln!(
                                "[pm-ai] retouch {} GPU unavailable, degrading to CPU: {reason}",
                                self.preset.key()
                            );
                        }
                    }
                }
            }
            if self.session.is_none() {
                let cpu_session =
                    self.load_optimized(contract, retouch_session_builder_with_ep(None, None)?, "CPU", None)?;
                crate::session::record_session_cuda_shrink_device(&cpu_session, None);
                self.session = Some(cpu_session);
                self.execution_provider = Some(RetouchExecutionProvider::Cpu);
            }
            // Validate model ABI after every uncached load and optimized-cache rebuild.
            if matches!(contract, SessionContract::HyqEye | SessionContract::TexturedAligned142
                | SessionContract::QydDualHead | SessionContract::WocanSeg | SessionContract::Teeth
                | SessionContract::Glasses | SessionContract::GlassesGate) {
                if let Err(error) = contract.validate(self.session.as_ref().expect("loaded above")) {
                    self.unload_session();
                    return Err(error);
                }
            }
            if let Err(error) = self
                .verified_model
                .as_ref()
                .expect("verified above")
                .ensure_current(&self.paths.model)
            {
                self.unload_session();
                return Err(error);
            }
            crate::portrait_trace::event("retouch_load", || serde_json::json!({
                "preset": self.preset.key(), "provider": self.execution_provider.map(|ep| ep.label()),
            }));
        }
        Ok(self.session.as_mut().expect("initialized above"))
    }
}

/// 6-channel multi-head blemish prediction at ROI resolution (`W x H`).
pub struct PreparedMultiHead6Ch {
    /// Interleaved repaired RGB (`3 * W * H`) in `[0, 1]`.
    pub repair_rgb: Vec<f32>,
    /// Interleaved `[blemish_m, acne_m, spot_m]` masks (`3 * W * H`) in `[0, 1]`.
    pub tri_masks: Vec<f32>,
}

#[cfg(test)]
mod tests;
