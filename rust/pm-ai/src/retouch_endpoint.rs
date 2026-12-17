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
use ort::session::Session;
use rayon::prelude::*;
#[cfg(test)]
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::HashSet;
#[cfg(test)]
use std::fs::File;
use crate::model_source::{ensure_digest_current, verified_file_digest, ModelLoader, VerifiedFileDigest};
#[cfg(test)]
use crate::model_source::{file_sha256_digest, file_stamp};
use std::path::{Path, PathBuf};
use std::sync::Arc;

mod features;
mod inference;
mod preset;
mod tensor;
#[cfg(test)]
mod feature_tests;
#[cfg(test)]
pub(crate) mod digest_tests;

#[cfg(test)]
use inference::is_cuda_oom_message;
pub use preset::{RetouchIdentity, RetouchPreset};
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
    let digest = file_sha256_digest(path)?;
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn runtime_file_digest(path: &Path) -> Result<VerifiedFileDigest> {
    static DIGESTS: std::sync::Mutex<Vec<VerifiedFileDigest>> = std::sync::Mutex::new(Vec::new());
    const CAPACITY: usize = 4;
    let stat = pm_cache::stat_file(path)?;
    let cached = DIGESTS.lock().map_err(|_| anyhow::anyhow!("runtime digest lock poisoned"))?
        .iter().find(|digest| digest.stat == stat).cloned();
    let digest = verified_file_digest(path, cached.as_ref())?;
    if cached.is_none() {
        let mut cache = DIGESTS.lock().map_err(|_| anyhow::anyhow!("runtime digest lock poisoned"))?;
        cache.retain(|entry| entry.stat.canonical_path != digest.stat.canonical_path);
        if cache.len() >= CAPACITY { cache.remove(0); }
        cache.push(digest.clone());
    }
    Ok(digest)
}

fn verify_model(path: &Path, cached: Option<&VerifiedFileDigest>) -> Result<VerifiedFileDigest> {
    let metadata = path.metadata().with_context(|| format!("open retouch model {}", path.display()))?;
    ensure!(metadata.is_file() && metadata.len() > 0, "retouch model must be a nonempty file");
    verified_file_digest(path, cached)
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
) -> Result<ort::session::builder::SessionBuilder> {
    let is_gpu = ep.is_some();
    let provider = ep.unwrap_or_else(|| ort::ep::CPU::default().build().error_on_failure());
    // Keep the CUDA BFC arena private. Shared environment allocators would mix
    // unrelated sessions' allocation counters and corrupt shape calibration.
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
    execution_provider: Option<RetouchExecutionProvider>,
    cuda_fallback_reason: Option<String>,
    verified_model: Option<VerifiedFileDigest>,
    inference_ms: f64,
    cache_dir: Option<std::path::PathBuf>,
    cache_store: Option<Arc<pm_cache::CacheStore>>,
    warmed_shapes: WarmedShapes,
}

impl RetouchEndpointModel {
    /// Unchanged CPU-only, four-thread numerical baseline.
    pub fn new_research(preset: RetouchPreset, paths: RetouchPaths) -> Result<Self> {
        let verified_model = Some(verify_model(&paths.model, None)?);
        Ok(Self {
            preset,
            paths,
            session: None,
            prefer_cuda: false,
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
        let verified = match verify_model(&self.paths.model, self.verified_model.as_ref()) {
            Ok(verified) => verified,
            Err(error) => {
                self.unload_session();
                return Err(error);
            }
        };
        if self.verified_model.as_ref().is_some_and(|old| {
            old.stat != verified.stat || old.stamp != verified.stamp || old.sha256 != verified.sha256
        }) {
            self.unload_session();
        }
        let sha256 = verified.sha256;
        self.verified_model = Some(verified);
        Ok(sha256)
    }

    /// Prefer the selected CUDA device. Return accelerated session creation failures.
    /// Honors the shared PM_AI_CPU override (any set value). Uses the library
    /// selected by configure_ort_library / ORT_DYLIB_PATH through ensure_ort_dylib.
    /// CUDA: FP32 (TF32 disabled), heuristic cuDNN, 32 MiB search workspace,
    /// arena extended only as requested. CUDA's own allocations
    /// are additional; callers should bound image/tile dimensions. Inference
    /// errors are returned, never silently retried or reported as GPU success.
    pub fn new_accelerated(preset: RetouchPreset, paths: RetouchPaths) -> Result<Self> {
        let mut model = Self::new_research(preset, paths)?;
        model.prefer_cuda = true;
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
        Self::canonical_shape(self.preset)
    }

    pub fn canonical_shape(preset: RetouchPreset) -> (usize, usize) {
        match preset {
            RetouchPreset::EyeHxs
            | RetouchPreset::EyeWhiten
            | RetouchPreset::EyelidGen
            | RetouchPreset::Furu => (256, 256),
            RetouchPreset::Blemish => (1024, 1024),
            RetouchPreset::Textured | RetouchPreset::NeutralGray => {
                // Tiled real single-tile window contract: CORE (512) + 2*HALO (160) = 832.
                (832, 832)
            }
            _ => (512, 512),
        }
    }

    pub fn is_shape_warmed(&self, height: usize, width: usize) -> bool {
        let Some(ep) = self.execution_provider else {
            return false;
        };
        let channels = self.preset.input_channels();
        let input_name = if channels == 4 { "rgb_mask" } else { "input" };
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
        self.session()?;
        let channels = self.preset.input_channels();
        let input_name = if channels == 4 { "rgb_mask" } else { "input" };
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
        if self.warmed_shapes.keys.contains(&key) {
            return Ok(());
        }
        if matches!(
            ep,
            RetouchExecutionProvider::Cuda
                | RetouchExecutionProvider::CoreMl
                | RetouchExecutionProvider::DirectMl
        ) {
            let dummy = Array4::<f32>::zeros((1, channels, height, width));
            let value = ort::value::Value::from_array(dummy)
                .map_err(|e| anyhow::anyhow!("prewarm tensor: {e:?}"))?;
            let run_res = {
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
                    width,
                    height,
                    channels,
                    ep.label()
                );
            }
        }
        self.warmed_shapes.insert(key);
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
                crate::session::active_cuda_device_id()
            }
            None => None,
        }
    }
    /// Exact on-disk model weight size when verified/present, falling back to preset metadata.
    pub fn model_weight_bytes(&self) -> u64 {
        self.verified_model.as_ref()
            .map(|digest| digest.stat.byte_len)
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
            input_channels: self.preset.input_channels(),
            output_channels: self.preset.output_channels(),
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

    /// Optional writable cache for derived optimized graphs; original artifacts are still verified.
    pub fn set_cache_dir(&mut self, directory: Option<std::path::PathBuf>) { self.cache_dir=directory; }
    fn optimized_cache_key(
        preset: RetouchPreset,
        model_path: &Path,
        model: &VerifiedFileDigest,
        provider: &str,
        cuda_device: Option<i32>,
        render_device: &str,
        runtime_path: &Path,
        runtime: &VerifiedFileDigest,
    ) -> String {
        let mut hash = Sha256::new();
        hash.update(b"ort-cache-v2\0");
        hash.update(preset.key().as_bytes());
        hash.update(model.sha256);
        hash.update(model_path.to_string_lossy().as_bytes());
        hash.update(format!("{:?}", model.stamp).as_bytes());
        hash.update(provider.as_bytes());
        hash.update(format!("{:?}", cuda_device).as_bytes());
        hash.update(render_device.as_bytes());
        hash.update(&ort::MINOR_VERSION.to_le_bytes());
        hash.update(runtime.sha256);
        hash.update(runtime_path.to_string_lossy().as_bytes());
        hash.update(format!("{:?}", runtime.stamp).as_bytes());
        hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
    }

    fn optimized_cache_path_with_runtime(
        &self,
        directory: &Path,
        provider: &str,
        runtime_path: &Path,
    ) -> Result<std::path::PathBuf> {
        let model = self.verified_model.as_ref().context("retouch model has no verified digest")?;
        ensure_digest_current(&self.paths.model, model)?;
        let runtime = runtime_file_digest(runtime_path)?;
        let hex = Self::optimized_cache_key(
            self.preset, &self.paths.model, model, provider,
            crate::session::cuda_device_id(), &crate::session::render_device_cache_key(),
            runtime_path, &runtime,
        );
        ensure_digest_current(&self.paths.model, model)?;
        ensure_digest_current(runtime_path, &runtime)?;
        let opt_dir = directory.join("optimized-retouch");
        std::fs::create_dir_all(&opt_dir)?;
        Ok(opt_dir.join(format!("{}-{}.ort", self.preset.key(), &hex[..24])))
    }

    /// Enforce bounded 2 GiB quota on `optimized-retouch/` via LRU across ALL `.ort` files
    /// (preserving other providers/runtime versions currently within budget, never blind-deleting peers!).
    pub fn prune_optimized_ort_cache(directory: &Path, cap_bytes: u64) -> Result<usize> {
        let opt_dir = directory.join("optimized-retouch");
        if !opt_dir.is_dir() {
            return Ok(0);
        }
        let mut entries: Vec<(PathBuf, u64, std::time::SystemTime)> = Vec::new();
        let mut total_bytes = 0u64;
        for entry in std::fs::read_dir(&opt_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("ort") {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            let modified = meta.modified().unwrap_or(std::time::UNIX_EPOCH);
            let len = meta.len();
            total_bytes = total_bytes.saturating_add(len);
            entries.push((path, len, modified));
        }
        if total_bytes <= cap_bytes {
            return Ok(0);
        }
        entries.sort_by_key(|(_, _, t)| *t);
        let mut removed = 0usize;
        for (path, len, _) in entries {
            if total_bytes <= cap_bytes {
                break;
            }
            if std::fs::remove_file(&path).is_ok() {
                total_bytes = total_bytes.saturating_sub(len);
                removed += 1;
            }
        }
        Ok(removed)
    }

    fn load_optimized(&self, builder: ort::session::builder::SessionBuilder, provider:&str) -> Result<Session> {
        let source = ModelLoader::from_verified_file(
            &self.paths.model, self.verified_model.as_ref().context("retouch model has no verified digest")?,
        );
        let Some(directory)=&self.cache_dir else {return source.load(builder).context("load retouch model");};
        let path=match crate::session::ensure_ort_library_file().and_then(|runtime| {
            self.optimized_cache_path_with_runtime(directory, provider, &runtime)
        }) {Ok(path)=>path,Err(error)=>{eprintln!("[pm-ai] optimized cache unavailable: {error:#}");return source.load(builder).context("load retouch model");}};
        if path.is_file() {
            match builder.clone().commit_from_file(&path) {
                Ok(session) => return Ok(session),
                Err(error) if crate::session::is_cuda_device_loss_message(&format!("{error:?}")) => {
                    anyhow::bail!("CUDA device lost loading optimized retouch graph: {error:?}")
                }
                Err(error) => eprintln!("[pm-ai] discard incompatible optimized graph: {error:?}"),
            }
            let _=std::fs::remove_file(&path);
        }
        static NEXT:std::sync::atomic::AtomicU64=std::sync::atomic::AtomicU64::new(0);
        let temporary=path.with_extension(format!("{}-{}.pending.ort",std::process::id(),NEXT.fetch_add(1,std::sync::atomic::Ordering::Relaxed)));
        let optimized=builder.clone().with_optimized_model_path(&temporary)
            .and_then(|b|b.with_config_entry("session.save_model_format","ORT"));
        let session=match optimized {
            Ok(builder)=>source.load(builder),
            Err(error)=>{eprintln!("[pm-ai] optimized graph options unavailable: {error:?}");return source.load(builder).context("load retouch model");}
        };
        match session {
            Ok(session)=>{
                if let Err(error) = ensure_digest_current(
                    &self.paths.model, self.verified_model.as_ref().context("retouch model has no verified digest")?,
                ) {
                    let _ = std::fs::remove_file(&temporary);
                    return Err(error);
                }
                if let Err(error)=std::fs::rename(&temporary,&path){eprintln!("[pm-ai] optimized graph cache write: {error}");let _=std::fs::remove_file(&temporary);}
                else {
                    let _ = Self::prune_optimized_ort_cache(
                        directory,
                        pm_cache::CachePartition::OrtOptimizedGraph.cap_bytes(),
                    );
                }
                Ok(session)
            },
            Err(error) => {
                let _ = std::fs::remove_file(&temporary);
                if crate::session::is_cuda_device_loss_message(&format!("{error:#}")) {
                    return Err(error);
                }
                eprintln!("[pm-ai] optimized graph serialization failed: {error:?}");
                source.load(builder).context("load retouch model")
            }
        }
    }

    fn session(&mut self) -> Result<&mut Session> {
        if self.session.is_none() {
            // Never silently adopt replacement bytes between pool admission and lazy load.
            ensure_digest_current(
                &self.paths.model, self.verified_model.as_ref().context("missing retouch model digest")?,
            )?;
            crate::session::ensure_ort_dylib()?;
            if self.prefer_cuda {
                self.cuda_fallback_reason = None;
                if crate::session::pm_ai_cpu_enabled() {
                    self.cuda_fallback_reason = Some("PM_AI_CPU is enabled".into());
                } else {
                    let providers=crate::session::accelerated_providers(true);
                    let had_accelerated_provider = !providers.is_empty();
                    let mut last_err: Option<String> = (!had_accelerated_provider).then(||"CUDA disabled or unavailable on the selected render adapter".into());
                    for (kind, ep) in providers {
                        let attempt = retouch_session_builder_with_ep(Some(ep))
                            .and_then(|builder|self.load_optimized(builder,kind.label()));
                        match attempt {
                            Ok(session) => {
                                let shrink_dev = if kind == crate::session::AcceleratedProvider::Cuda {
                                    crate::session::active_cuda_device_id()
                                } else {
                                    None
                                };
                                crate::session::record_session_cuda_shrink_device(&session, shrink_dev);
                                self.warmed_shapes.cuda_device_id = shrink_dev;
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
                                if crate::session::is_cuda_device_loss_message(&format!("{error:#}")) {
                                    return Err(error);
                                }
                                last_err = Some(format!("{error:#}"));
                            }
                        }
                    }
                    self.cuda_fallback_reason = last_err;
                    if let Some(reason) = &self.cuda_fallback_reason {
                        if had_accelerated_provider && self.session.is_none() {
                            anyhow::bail!(
                                "retouch {} GPU session init failed (CPU fallback disabled): {reason}",
                                self.preset.key()
                            );
                        }
                        eprintln!("[pm-ai] retouch {} GPU unavailable, using CPU: {reason}", self.preset.key());
                    }
                }
            }
            if self.session.is_none() {
                let cpu_session = self.load_optimized(retouch_session_builder_with_ep(None)?, "CPU")?;
                crate::session::record_session_cuda_shrink_device(&cpu_session, None);
                self.session = Some(cpu_session);
                self.execution_provider = Some(RetouchExecutionProvider::Cpu);
            }
            if let Err(error) = ensure_digest_current(
                &self.paths.model, self.verified_model.as_ref().expect("verified above"),
            ) {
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
