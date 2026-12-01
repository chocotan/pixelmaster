//! CPU baseline and CUDA-first executor for eight fixed strength-100 student exports.
//!
//! An explicit caller selects a preset and artifact paths. The fixed digests below
//! identify the reviewed textured/neutral-gray v4 and blemish v6 exports; they do
//! not grant commercial/distribution approval. Blemish additionally verifies the
//! teacher's recorded qualification evidence at its original local paths.
//!
//! Input: interleaved RGB float32 in [0,1], padded on bottom/right by edge repeat
//! to a multiple of 16, packed NCHW. RGBMask4 additionally packs an explicit mask
//! with zero padding. Output is a finished full-strength endpoint, NOT a LinearLight
//! control layer. Clip once, crop padding, cache owned S and E. Ordinary degree
//! control is `S + (E-S)*degree/100`; BodyNeutralGray instead uses the same cached m
//! and `sat(2*m*degree/100)/sat(2*m)`. Never apply a second soft mask or LinearLight.
//! Native RAW/color-domain, multi-person ROI, and full-resolution production
//! qualification remain outside this module's contract.

use anyhow::{ensure, Context, Result};
use ndarray::Array4;
use ort::session::Session;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

mod features;
#[cfg(test)]
mod feature_tests;

const MODEL_BYTES: u64 = 19_616_960;
const TEACHER_MANIFEST_SHA: &str =
    "035d899f36a0a9767e27366daa7d9a2d3e9ea283040e21ee65905b5deab8fe8f";
const BLEMISH_BASE_TEACHER_SIGNATURE: &str =
    "6caf3d944f552127703881e3216d6db2ae7ecaf278d14684db8747171b9927d5";
const EFFECT_FIELDS: &[&str] = &[
    "neutral_gray", "textured_smooth", "blemish", "qxc",
    "hand_neutral_gray", "uniform_skin_tone",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StudentPreset {
    Textured,
    NeutralGray,
    Blemish,
    FaceSkinUnify,
    EyeHxs,
    BodyNeutralGray,
    BodyHLSmooth,
    Flw,
}

impl StudentPreset {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "textured" => Ok(Self::Textured),
            "neutral_gray" => Ok(Self::NeutralGray),
            "blemish" => Ok(Self::Blemish),
            "face_skin_unify" => Ok(Self::FaceSkinUnify),
            "eye_hxs" => Ok(Self::EyeHxs),
            "body_neutral_gray" => Ok(Self::BodyNeutralGray),
            "body_hlsmooth" => Ok(Self::BodyHLSmooth),
            "flw" => Ok(Self::Flw),
            _ => anyhow::bail!("unsupported fixed student preset: {value}"),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Textured => "textured",
            Self::NeutralGray => "neutral_gray",
            Self::Blemish => "blemish",
            Self::FaceSkinUnify => "face_skin_unify",
            Self::EyeHxs => "eye_hxs",
            Self::BodyNeutralGray => "body_neutral_gray",
            Self::BodyHLSmooth => "body_hlsmooth",
            Self::Flw => "flw",
        }
    }

    pub fn input_channels(self) -> usize {
        if matches!(self, Self::BodyNeutralGray | Self::BodyHLSmooth | Self::Flw) { 4 } else { 3 }
    }

    pub fn model_bytes(self) -> u64 {
        match self {
            Self::BodyNeutralGray => 19_619_258,
            Self::BodyHLSmooth | Self::Flw => 19_620_795,
            _ => MODEL_BYTES,
        }
    }

    pub fn identity(self) -> StudentIdentity {
        match self {
            Self::Textured => StudentIdentity {
                id: "pm-local-research-textured-strength100-10k-v4",
                model_sha256: "38bb20c2473301643372fc1db9db8410e0a10d4dc06357040becbf0396b48816",
                report_sha256: "3de07dfeb7ce93755a0a235c3db5f00ec839ad27b4a1bd69aeac1693fa173e1a",
                teacher_manifest_sha256: TEACHER_MANIFEST_SHA,
                teacher_signature: "6c2dbc3359106e7f52b3afe673998cca98f0d05c710bc19a48968b66d7e4dad5",
                split_sha256: "53dc894f0d0586a181efd83e496f42d66d43c5f0622fe12740a20ea97f5c9ec6",
                degree_field: "textured_smooth",
            },
            Self::NeutralGray => StudentIdentity {
                id: "pm-local-research-neutral-gray-strength100-10k-v4",
                model_sha256: "c0bfd412b96a303202a85de925e9f29ba0359dd5f2ac167973eee441e18fc627",
                report_sha256: "397dfa7299d6db6584d20937a1322609028c0acec052632c30aed1baf86a60ea",
                teacher_manifest_sha256: TEACHER_MANIFEST_SHA,
                teacher_signature: "b6d141edb92ef3b7e936cfdabae8592d331f80f722d5a2bb8cd7721edba966d5",
                split_sha256: "b5845e3a16ba6c7288f38e0ffc9feabe66943a1fe331d5e34bf13ed25496e35e",
                degree_field: "neutral_gray",
            },
            Self::Blemish => StudentIdentity {
                id: "pm-local-research-blemish-strength100-effectcrop128-v6",
                model_sha256: "9553dc1b456cf794ab734609a8eb56b857b54ad0dac756962a34902a4c200668",
                report_sha256: "ac6cd881a5cf1ffba483aed4152a7e609f97bf495f30fd9985bc468ca6f24e0d",
                teacher_manifest_sha256: "d1471beb53f9f5affe2b8e0ac77a8bbf3ce90b51ec2f6cbc03066dd26307ffa6",
                teacher_signature: "4aa4ec3c305442efccdf68e7919243c49355ccaaf4f7bdae44a202d2c2afd61e",
                split_sha256: "0a63a7791fae2e9b7178172ce95590e9fa2a94f4d561ea870afd4dc3ad936874",
                degree_field: "blemish",
            },
            Self::FaceSkinUnify | Self::EyeHxs | Self::BodyNeutralGray | Self::BodyHLSmooth | Self::Flw => features::identity(self),
        }
    }
}

/// Fixed artifact identity, separate from any commercial model approval.
#[derive(Clone, Copy, Debug)]
pub struct StudentIdentity {
    pub id: &'static str,
    pub model_sha256: &'static str,
    pub report_sha256: &'static str,
    pub teacher_manifest_sha256: &'static str,
    pub teacher_signature: &'static str,
    pub split_sha256: &'static str,
    pub degree_field: &'static str,
}

#[derive(Clone, Debug)]
pub struct StudentPaths {
    pub model: PathBuf,
    pub report: PathBuf,
    /// Explicit relocated copy is permitted only with the fixed manifest digest.
    /// None uses the manifest path recorded in the immutable export report.
    pub teacher_manifest: Option<PathBuf>,
}

impl StudentPaths {
    pub fn from_model(model: impl AsRef<Path>) -> Self {
        let model = model.as_ref().to_path_buf();
        let mut report = model.as_os_str().to_owned();
        report.push(".export.json");
        Self { model, report: report.into(), teacher_manifest: None }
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
        ensure!(width > 0 && height > 0, "empty student input");
        let len = width.checked_mul(height).and_then(|n| n.checked_mul(3))
            .context("student image extent overflow")?;
        ensure!(pixels.len() == len, "student input RGB length does not match extent");
        ensure!(pixels.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p)),
                "student input must be finite RGB float32 in [0,1]");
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
        ensure!(width > 0 && height > 0, "empty student mask");
        let len = width.checked_mul(height).context("student mask extent overflow")?;
        ensure!(pixels.len() == len, "student mask length does not match extent");
        ensure!(pixels.iter().all(|p| p.is_finite() && (0.0..=1.0).contains(p)),
                "student mask must be finite float32 in [0,1]");
        Ok(Self { width, height, pixels })
    }
    pub fn width(&self) -> usize { self.width }
    pub fn height(&self) -> usize { self.height }
    pub fn pixels(&self) -> &[f32] { &self.pixels }
    fn validate_source(&self, source: &SourceRgb) -> Result<()> {
        ensure!(self.width == source.width && self.height == source.height,
                "student mask/source coordinates must match");
        Ok(())
    }
}

/// Owns the source and clipped endpoint. Slider updates do no inference.
#[derive(Clone, Debug)]
pub struct PreparedEndpoint {
    preset: StudentPreset,
    source: SourceRgb,
    endpoint: SourceRgb,
    blend_mask: Option<SourceMask>,
}

impl PreparedEndpoint {
    fn from_raw(source: &SourceRgb, raw: Vec<f32>, preset: StudentPreset) -> Result<Self> {
        ensure!(raw.len() == source.pixels.len(), "student endpoint length mismatch");
        ensure!(raw.iter().all(|p| p.is_finite()), "nonfinite student endpoint");
        let pixels = raw.into_iter().map(|p| p.clamp(0.0, 1.0)).collect();
        let endpoint = SourceRgb::new(source.width, source.height, pixels)?;
        Ok(Self { preset, source: source.clone(), endpoint, blend_mask: None })
    }
    pub fn preset(&self) -> StudentPreset { self.preset }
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

fn file_sha(path: &Path) -> Result<String> {
    let mut f = File::open(path).with_context(|| format!("open artifact {}", path.display()))?;
    let mut h = Sha256::new();
    let mut buffer = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buffer)?;
        if n == 0 { break; }
        h.update(&buffer[..n]);
    }
    Ok(format!("{:x}", h.finalize()))
}

fn verify_model(path: &Path, preset: StudentPreset) -> Result<()> {
    ensure!(path.metadata()?.len() == preset.model_bytes(), "student model byte size mismatch");
    ensure!(file_sha(path)? == preset.identity().model_sha256, "student model SHA-256 mismatch");
    Ok(())
}

fn verify_blemish_qualification(payload: &Value) -> Result<()> {
    ensure!(payload["schema"] == 2 && payload["preset"] == "blemish", "blemish teacher contract mismatch");
    let validation = &payload["teacher_validation"];
    ensure!(validation["validated"] == true && validation["degree"].as_f64() == Some(100.0),
            "blemish teacher requires a validated degree100 research attestation");
    ensure!(validation.get("preset").map_or(true, |v| v == "blemish"), "blemish attestation preset mismatch");
    ensure!(validation["scope"].as_str().is_some_and(|v| !v.trim().is_empty()),
            "blemish attestation review scope missing");
    // The fixed manifest digest binds models, sources and the Python-canonical base teacher payload.
    ensure!(validation["teacher_signatures"] == serde_json::json!({"blemish": BLEMISH_BASE_TEACHER_SIGNATURE}),
            "blemish attestation base teacher signature mismatch");
    let evidence = validation["evidence"].as_array().filter(|v| !v.is_empty())
        .context("blemish attestation requires nonempty qualification evidence")?;
    for item in evidence {
        let path = item["path"].as_str().filter(|v| !v.trim().is_empty())
            .context("blemish qualification evidence path missing")?;
        let expected = item["sha256"].as_str().context("blemish qualification evidence SHA-256 missing")?;
        ensure!(file_sha(Path::new(path))? == expected, "blemish qualification evidence SHA-256 mismatch: {path}");
    }
    Ok(())
}

fn verify_artifacts(paths: &StudentPaths, preset: StudentPreset) -> Result<()> {
    if !matches!(preset, StudentPreset::Textured | StudentPreset::NeutralGray | StudentPreset::Blemish) {
        return features::verify_artifacts(paths, preset);
    }
    let identity = preset.identity();
    verify_model(&paths.model, preset)?;
    ensure!(file_sha(&paths.report)? == identity.report_sha256, "fixed student export sidecar SHA-256 mismatch");
    let report: Value = serde_json::from_reader(File::open(&paths.report)?)?;
    ensure!(report["status"] == "passed" && report["preset"] == preset.key(), "student export status/preset mismatch");
    ensure!(report["schema_version"] == 1 && report["onnx_bytes"] == MODEL_BYTES,
            "unsupported student export schema/size");
    ensure!(report["onnx_sha256"] == identity.model_sha256 && report["teacher_signature"] == identity.teacher_signature,
            "student export identity mismatch");
    ensure!(report["contract_sha256"] == identity.split_sha256, "student frozen split mismatch");
    ensure!(report["tensor_contract"]["input"] == "float32 NCHW RGB [0,1]"
            && report["tensor_contract"]["output"] == "raw LightUNet.forward, unclamped"
            && report["tensor_contract"]["recommended_spatial_multiple"] == 16,
            "student tensor contract mismatch");
    ensure!(report["teacher"]["sha256"] == identity.teacher_manifest_sha256, "student teacher identity mismatch");
    let manifest_path = match &paths.teacher_manifest {
        Some(path) => path.clone(),
        None => PathBuf::from(report["teacher"]["manifest"].as_str().context("teacher manifest path missing")?),
    };
    ensure!(file_sha(&manifest_path)? == identity.teacher_manifest_sha256, "student teacher manifest SHA-256 mismatch");
    let manifest: Value = serde_json::from_reader(File::open(&manifest_path)?)?;
    ensure!(manifest["schema"] == 2, "unsupported teacher manifest schema");
    let entry = &manifest["teachers"][preset.key()];
    ensure!(entry["signature"] == identity.teacher_signature, "teacher preset signature mismatch");
    let params = &entry["contract"]["params"];
    ensure!(params[identity.degree_field].as_f64() == Some(100.0), "teacher is not degree100");
    if preset == StudentPreset::Blemish {
        verify_blemish_qualification(&entry["contract"])?;
    } else {
        ensure!(params["blend_mode"] == "linear_light_opaque_candidate", "teacher blend contract mismatch");
    }
    for field in EFFECT_FIELDS.iter().copied().filter(|&f| f != identity.degree_field) {
        ensure!(params[field].as_f64() == Some(0.0), "teacher has another enabled effect: {field}");
    }
    Ok(())
}

fn padded_shape(source: &SourceRgb) -> Result<(usize, usize)> {
    let h = source.height.checked_add(15).context("height padding overflow")? / 16 * 16;
    let w = source.width.checked_add(15).context("width padding overflow")? / 16 * 16;
    h.checked_mul(w).and_then(|n| n.checked_mul(4)).context("padded tensor overflow")?;
    Ok((h, w))
}

fn pack_nchw(source: &SourceRgb) -> Result<Array4<f32>> {
    let (h, w) = padded_shape(source)?;
    // Match Python mode='edge'; never resize or interpolate input pixels.
    let mut array = Array4::<f32>::zeros((1, 3, h, w));
    for y in 0..h {
        for x in 0..w {
            let base = (y.min(source.height - 1) * source.width + x.min(source.width - 1)) * 3;
            for c in 0..3 { array[[0, c, y, x]] = source.pixels[base + c]; }
        }
    }
    Ok(array)
}

fn pack_masked_nchw(source: &SourceRgb, mask: &SourceMask) -> Result<Array4<f32>> {
    mask.validate_source(source)?;
    let (h, w) = padded_shape(source)?;
    let mut array = Array4::<f32>::zeros((1, 4, h, w));
    for y in 0..h {
        for x in 0..w {
            let base = (y.min(source.height - 1) * source.width + x.min(source.width - 1)) * 3;
            for c in 0..3 { array[[0, c, y, x]] = source.pixels[base + c]; }
            // Mask padding is zero, unlike the edge-repeated RGB channels.
            if y < source.height && x < source.width {
                array[[0, 3, y, x]] = mask.pixels[y * source.width + x];
            }
        }
    }
    Ok(array)
}

fn unpack_endpoint(source: &SourceRgb, h: usize, w: usize, data: &[f32]) -> Result<Vec<f32>> {
    let plane = h.checked_mul(w).context("endpoint shape overflow")?;
    ensure!(data.len() == plane.checked_mul(3).context("endpoint length overflow")?, "student output length mismatch");
    ensure!(data.iter().all(|x| x.is_finite()), "nonfinite padded student output");
    let mut pixels = Vec::with_capacity(source.pixels.len());
    for y in 0..source.height {
        for x in 0..source.width {
            for c in 0..3 { pixels.push(data[c * plane + y * w + x]); }
        }
    }
    Ok(pixels)
}

/// Provider registered by the loaded session. Individual shape operators may
/// still execute on CPU; the ignored runtime test verifies CUDA node placement.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StudentExecutionProvider {
    Cpu,
    Cuda,
}

fn student_session_builder(cuda: bool) -> Result<ort::session::builder::SessionBuilder> {
    let provider = if cuda {
        ort::ep::CUDA::default()
            .with_memory_limit(2 * 1024 * 1024 * 1024)
            .with_arena_extend_strategy(ort::ep::ArenaExtendStrategy::SameAsRequested)
            .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
            .with_conv_max_workspace(false)
            .with_tf32(false)
            .build().error_on_failure()
    } else {
        ort::ep::CPU::default().build().error_on_failure()
    };
    let builder = Session::builder().map_err(|e| anyhow::anyhow!("ORT builder: {e:?}"))?
        .with_no_environment_execution_providers()
        .map_err(|e| anyhow::anyhow!("disable global GPU providers: {e:?}"))?
        .with_execution_providers([provider])
        .map_err(|e| anyhow::anyhow!("student provider registration: {e:?}"))?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("ORT optimization: {e:?}"))?
        .with_intra_threads(if cuda { 1 } else { 4 })
        .map_err(|e| anyhow::anyhow!("ORT threads: {e:?}"))?;
    Ok(builder)
}

/// Explicit fixed-artifact research loader with lazy session initialization.
///
/// This executor pins its own fixed artifact allowlist and immutable export and
/// teacher identities rather than using `pm_session`. Blemish also requires the
/// teacher's local qualification files to retain their recorded SHA-256 digests.
pub struct StudentEndpointModel {
    preset: StudentPreset,
    paths: StudentPaths,
    session: Option<Session>,
    prefer_cuda: bool,
    execution_provider: Option<StudentExecutionProvider>,
    cuda_fallback_reason: Option<String>,
}

impl StudentEndpointModel {
    /// Unchanged CPU-only, four-thread numerical baseline.
    pub fn new_research(preset: StudentPreset, paths: StudentPaths) -> Result<Self> {
        verify_artifacts(&paths, preset)?;
        Ok(Self { preset, paths, session: None, prefer_cuda: false,
            execution_provider: None, cuda_fallback_reason: None })
    }

    /// Prefer CUDA device 0, falling back to CPU if CUDA session creation fails.
    /// Honors the shared PM_AI_CPU override (any set value). Uses the library
    /// selected by configure_ort_library / ORT_DYLIB_PATH through ensure_ort_dylib.
    /// CUDA: FP32 (TF32 disabled), heuristic cuDNN, 32 MiB search workspace,
    /// 2 GiB arena per session, extended only as requested. CUDA's own allocations
    /// are additional; callers should bound image/tile dimensions. Inference
    /// errors are returned, never silently retried or reported as GPU success.
    pub fn new_accelerated(preset: StudentPreset, paths: StudentPaths) -> Result<Self> {
        let mut model = Self::new_research(preset, paths)?;
        model.prefer_cuda = true;
        Ok(model)
    }

    pub fn identity(&self) -> StudentIdentity { self.preset.identity() }
    pub fn session_loaded(&self) -> bool { self.session.is_some() }
    /// None until the first nonzero inference initializes a session.
    pub fn execution_provider(&self) -> Option<StudentExecutionProvider> { self.execution_provider }
    /// Registration/load error or explicit CPU override; None for the CPU baseline.
    pub fn cuda_fallback_reason(&self) -> Option<&str> { self.cuda_fallback_reason.as_deref() }

    fn session(&mut self) -> Result<&mut Session> {
        if self.session.is_none() {
            // Detect changed on-disk model before ORT sees any unqualified bytes.
            if matches!(self.preset, StudentPreset::Textured | StudentPreset::NeutralGray | StudentPreset::Blemish) {
                verify_model(&self.paths.model, self.preset)?;
            } else {
                verify_artifacts(&self.paths, self.preset)?;
            }
            crate::session::ensure_ort_dylib()?;
            if self.prefer_cuda {
                self.cuda_fallback_reason = None;
                if std::env::var_os("PM_AI_CPU").is_some() {
                    self.cuda_fallback_reason = Some("PM_AI_CPU is set".into());
                } else {
                    let cuda = student_session_builder(true).and_then(|mut builder| {
                        builder.commit_from_file(&self.paths.model)
                            .map_err(|e| anyhow::anyhow!("load CUDA student: {e:?}"))
                    });
                    match cuda {
                        Ok(session) => {
                            self.session = Some(session);
                            self.execution_provider = Some(StudentExecutionProvider::Cuda);
                        }
                        Err(error) => self.cuda_fallback_reason = Some(format!("{error:#}")),
                    }
                }
                if let Some(reason) = &self.cuda_fallback_reason {
                    eprintln!("[pm-ai] student {} CUDA unavailable, using CPU: {reason}", self.preset.key());
                }
            }
            if self.session.is_none() {
                self.session = Some(student_session_builder(false)?
                    .commit_from_file(&self.paths.model)
                    .map_err(|e| anyhow::anyhow!("load CPU student: {e:?}"))?);
                self.execution_provider = Some(StudentExecutionProvider::Cpu);
            }
        }
        Ok(self.session.as_mut().expect("initialized above"))
    }

    /// Unmasked RGB3 inference; four-channel presets require prepare_masked.
    /// Raw HXS calls preserve legacy RGB3 semantics and do not certify eye protection.
    pub fn prepare(&mut self, source: &SourceRgb) -> Result<PreparedEndpoint> {
        ensure!(self.preset.input_channels() == 3, "four-channel student requires prepare_masked with an explicit matching mask");
        self.infer(source, pack_nchw(source)?)
    }

    /// Supply the same-coordinate body/face condition for RGBMask4 models or the
    /// allowance for RGB3 FaceSkinUnify/HXS. Iris/preserved support >0 is copied
    /// exactly. Soft masks are never multiplied into the endpoint a second time.
    /// FLW expects a head-local ROI; HLSmooth requires a qualified 512x512 body ROI.
    pub fn prepare_masked(&mut self, source: &SourceRgb, mask: &SourceMask,
                          preserved_mask: Option<&SourceMask>) -> Result<PreparedEndpoint> {
        self.prepare_masked_inner(source, mask, preserved_mask, false)
    }

    /// Explicit engineering probe at native dimensions, padded to 16 without
    /// resize. Non512 HLSmooth results do not inherit fixed512 teacher qualification.
    pub fn prepare_masked_unqualified_sizes(&mut self, source: &SourceRgb, mask: &SourceMask,
                                            preserved_mask: Option<&SourceMask>) -> Result<PreparedEndpoint> {
        self.prepare_masked_inner(source, mask, preserved_mask, true)
    }

    fn prepare_masked_inner(&mut self, source: &SourceRgb, mask: &SourceMask,
                            preserved_mask: Option<&SourceMask>, unqualified_sizes: bool) -> Result<PreparedEndpoint> {
        ensure!(matches!(self.preset, StudentPreset::FaceSkinUnify | StudentPreset::EyeHxs
                | StudentPreset::BodyNeutralGray | StudentPreset::BodyHLSmooth | StudentPreset::Flw),
                "prepare_masked is only for the five fixed feature students");
        mask.validate_source(source)?;
        if let Some(preserved) = preserved_mask { preserved.validate_source(source)?; }
        ensure!(unqualified_sizes || self.preset != StudentPreset::BodyHLSmooth
                || (source.width == 512 && source.height == 512),
                "HLSmooth is qualified only at512x512; use prepare_masked_unqualified_sizes explicitly for engineering probes");
        let tensor = if self.preset.input_channels() == 4 { pack_masked_nchw(source, mask)? }
                     else { pack_nchw(source)? };
        let mut prepared = self.infer(source, tensor)?;
        for i in 0..mask.pixels.len() {
            if mask.pixels[i] == 0.0 || preserved_mask.is_some_and(|m| m.pixels[i] > 0.0) {
                prepared.endpoint.pixels[3*i..3*i+3].copy_from_slice(&source.pixels[3*i..3*i+3]);
            }
        }
        if self.preset == StudentPreset::BodyNeutralGray { prepared.blend_mask = Some(mask.clone()); }
        Ok(prepared)
    }

    fn infer(&mut self, source: &SourceRgb, tensor: Array4<f32>) -> Result<PreparedEndpoint> {
        let (_, channels, h, w) = tensor.dim();
        let zero_mask = if channels == 4 {
            Some(tensor.as_slice().context("noncontiguous masked input")?[3*h*w..]
                .iter().map(|&m| m == 0.0).collect::<Vec<bool>>())
        } else { None };
        // Allocating an ORT Value also calls ort::api(): initialize the selected
        // dylib/session first so explicit --ort-library cannot be bypassed.
        self.session()?;
        let value = ort::value::Value::from_array(tensor).map_err(|e| anyhow::anyhow!("student tensor: {e:?}"))?;
        let preset = self.preset;
        let (input_name, output_name) = if channels == 4 { ("rgb_mask", "rgb") } else { ("input", "output") };
        let outputs = self.session()?.run(ort::inputs![input_name => value])
            .map_err(|e| anyhow::anyhow!("research student inference: {e:?}"))?;
        ensure!(outputs.len() == 1, "student must return one output");
        let output = outputs.get(output_name).context("student output name mismatch")?;
        let (shape, data) = output.try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("student output tensor: {e:?}"))?;
        let dimensions: Vec<i64> = shape.iter().copied().collect();
        ensure!(dimensions == [1, 3, h as i64, w as i64], "unexpected student output {dimensions:?}");
        if let Some(zero_mask) = zero_mask {
            // Check the exported exact-zero bypass before clipping/protection can hide a violation.
            for y in 0..h {
                for x in 0..w {
                    if zero_mask[y*w+x] {
                        let base = (y.min(source.height - 1) * source.width + x.min(source.width - 1)) * 3;
                        for c in 0..3 {
                            ensure!(data[c*h*w+y*w+x] == source.pixels[base+c],
                                    "masked student changed zero-mask RGB before clipping");
                        }
                    }
                }
            }
        }
        PreparedEndpoint::from_raw(source, unpack_endpoint(source, h, w, data)?, preset)
    }

    pub fn process(&mut self, source: &SourceRgb, degree: f32) -> Result<SourceRgb> {
        validate_degree(degree)?;
        if degree == 0.0 { return Ok(source.clone()); }
        self.prepare(source)?.at(degree)
    }

    /// Degree0 is an exact source copy and does not initialize ORT. Mask extents
    /// are still checked so mismatched ROI coordinates never pass silently.
    pub fn process_masked(&mut self, source: &SourceRgb, mask: &SourceMask,
                          preserved_mask: Option<&SourceMask>, degree: f32) -> Result<SourceRgb> {
        validate_degree(degree)?;
        mask.validate_source(source)?;
        if let Some(preserved) = preserved_mask { preserved.validate_source(source)?; }
        if degree == 0.0 { return Ok(source.clone()); }
        self.prepare_masked(source, mask, preserved_mask)?.at(degree)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source() -> SourceRgb { SourceRgb::new(1, 1, vec![0.1, 0.4, 0.9]).unwrap() }

    /// Run in a separate process for each ORT library / CUDA visibility choice.
    #[test]
    #[ignore = "requires PM_STUDENT_MODELS, PM_STUDENT_TEST_IMAGE, ORT_DYLIB_PATH and PM_STUDENT_PERFORMANCE_OUTPUT"]
    fn accelerated_runtime_provider_accuracy_and_speed() -> Result<()> {
        use std::time::Instant;
        let models = PathBuf::from(std::env::var("PM_STUDENT_MODELS")?);
        let image_path = PathBuf::from(std::env::var("PM_STUDENT_TEST_IMAGE")?);
        let output = PathBuf::from(std::env::var("PM_STUDENT_PERFORMANCE_OUTPUT")?);
        std::fs::create_dir_all(&output)?;
        let edge: u32 = std::env::var("PM_STUDENT_BENCH_EDGE").unwrap_or_else(|_| "576".into()).parse()?;
        ensure!((64..=1024).contains(&edge), "benchmark edge must be 64..=1024");
        let image = image::open(&image_path)?.resize_exact(edge, edge - 47, image::imageops::FilterType::Triangle).to_rgb32f();
        let src = SourceRgb::new(image.width() as usize, image.height() as usize, image.into_raw())?;
        let require_cuda = std::env::var("PM_STUDENT_REQUIRE_CUDA").as_deref() == Ok("1");
        let mut results = Vec::new();
        for (preset, filename) in [
            (StudentPreset::Textured, "textured-v4-strength100-10k-5090.onnx"),
            (StudentPreset::NeutralGray, "neutral_gray-v4-strength100-10k-5090.onnx"),
            (StudentPreset::Blemish, "blemish-v6-strength100-effectcrop128-3080.onnx"),
        ] {
            let paths = StudentPaths::from_model(models.join(filename));
            let mut cpu = StudentEndpointModel::new_research(preset, paths.clone())?;
            let mut accelerated = StudentEndpointModel::new_accelerated(preset, paths.clone())?;
            assert_eq!(accelerated.execution_provider(), None);
            assert_eq!(accelerated.process(&src, 0.0)?, src);
            assert!(!accelerated.session_loaded());
            let started = Instant::now();
            let reference = cpu.prepare(&src)?;
            let cpu_first_ms = started.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(cpu.execution_provider(), Some(StudentExecutionProvider::Cpu));
            let started = Instant::now();
            let actual = accelerated.prepare(&src)?;
            let accelerated_first_ms = started.elapsed().as_secs_f64() * 1000.0;
            let cuda = accelerated.execution_provider() == Some(StudentExecutionProvider::Cuda);
            ensure!(!require_cuda || cuda, "CUDA required, got CPU: {:?}", accelerated.cuda_fallback_reason());
            assert_eq!(accelerated.cuda_fallback_reason().is_none(), cuda);
            let mut max_error = 0.0f32;
            let mut absolute_error = 0.0f64;
            let mut squared_error = 0.0f64;
            let mut max_u8_error = 0i32;
            for (&a, &b) in reference.endpoint().pixels().iter().zip(actual.endpoint().pixels()) {
                let d = (a - b).abs();
                max_error = max_error.max(d);
                absolute_error += d as f64;
                squared_error += (d as f64).powi(2);
                max_u8_error = max_u8_error.max(((a * 255.0).round() as i32 - (b * 255.0).round() as i32).abs());
            }
            ensure!(max_error <= 1e-4 && max_u8_error <= 1, "CPU/CUDA endpoint error {max_error}, u8 {max_u8_error}");
            if !cuda { assert_eq!(reference.endpoint(), actual.endpoint()); }
            let mut cpu_ms = Vec::new();
            let mut accelerated_ms = Vec::new();
            for _ in 0..3 {
                let started = Instant::now();
                std::hint::black_box(cpu.prepare(&src)?);
                cpu_ms.push(started.elapsed().as_secs_f64() * 1000.0);
                let started = Instant::now();
                std::hint::black_box(accelerated.prepare(&src)?);
                accelerated_ms.push(started.elapsed().as_secs_f64() * 1000.0);
            }
            // Profile the identical production builder separately from timings.
            // First inference above exercises the unmodified public constructor.
            accelerated.session.take();
            accelerated.session = Some(student_session_builder(cuda)?
                .with_profiling(output.join(preset.key())).map_err(|e| anyhow::anyhow!("profiling: {e:?}"))?
                .commit_from_file(&paths.model).map_err(|e| anyhow::anyhow!("profile session: {e:?}"))?);
            let profiled = accelerated.prepare(&src)?;
            assert_eq!(actual.endpoint(), profiled.endpoint());
            let profile_path = accelerated.session()?.end_profiling()
                .map_err(|e| anyhow::anyhow!("end profiling: {e:?}"))?;
            let events: Vec<Value> = serde_json::from_reader(File::open(&profile_path)?)?;
            let mut providers = std::collections::BTreeMap::<String, usize>::new();
            let mut cuda_convolutions = 0;
            for event in &events {
                if let Some(provider) = event["args"]["provider"].as_str() {
                    *providers.entry(provider.to_owned()).or_default() += 1;
                    if provider == "CUDAExecutionProvider" && event["args"]["op_name"].as_str().is_some_and(|op| op.contains("Conv")) {
                        cuda_convolutions += 1;
                    }
                }
            }
            if cuda {
                ensure!(cuda_convolutions > 0, "no CUDA convolution nodes in actual ORT profile");
            } else {
                ensure!(!providers.contains_key("CUDAExecutionProvider") && providers.contains_key("CPUExecutionProvider"), "invalid CPU fallback profile");
            }
            let mut cpu_sorted = cpu_ms.clone();
            let mut accelerated_sorted = accelerated_ms.clone();
            cpu_sorted.sort_by(f64::total_cmp);
            accelerated_sorted.sort_by(f64::total_cmp);
            let result = serde_json::json!({
                "preset": preset.key(), "model_sha256": preset.identity().model_sha256,
                "provider": if cuda { "CUDAExecutionProvider" } else { "CPUExecutionProvider" },
                "cuda_fallback_reason": accelerated.cuda_fallback_reason(),
                "profile": profile_path, "profile_node_providers": providers, "cuda_convolutions": cuda_convolutions,
                "cpu_first_prepare_ms": cpu_first_ms, "accelerated_first_prepare_ms": accelerated_first_ms,
                "cpu_prepare_ms": cpu_ms, "accelerated_prepare_ms": accelerated_ms,
                "cpu_median_ms": cpu_sorted[1], "accelerated_median_ms": accelerated_sorted[1],
                "speedup": cpu_sorted[1] / accelerated_sorted[1],
                "max_absolute_error": max_error, "mean_absolute_error": absolute_error / src.pixels().len() as f64,
                "rmse": (squared_error / src.pixels().len() as f64).sqrt(), "max_u8_error": max_u8_error,
            });
            eprintln!("{result}");
            results.push(result);
        }
        let report = serde_json::json!({
            "status": "passed", "requires_cuda": require_cuda,
            "ort_library": std::env::var("ORT_DYLIB_PATH").ok(),
            "cuda_visible_devices": std::env::var("CUDA_VISIBLE_DEVICES").ok(),
            "pm_ai_cpu": std::env::var("PM_AI_CPU").ok(), "image": image_path,
            "image_sha256": file_sha(&image_path)?, "width": src.width(), "height": src.height(),
            "timing_scope": "prepare: pack + synchronous ORT inference/transfers + crop/clip + owned endpoint; 1 cold then 3 warm calls, profile excluded",
            "results": results,
        });
        std::fs::write(output.join("results.json"), serde_json::to_vec_pretty(&report)?)?;
        Ok(())
    }

    #[test]
    fn degree_zero_never_loads_ort_or_model() {
        // Bypass artifact construction solely for this unit test: any accidental
        // session initialization would try to open a deliberately nonexistent path.
        for preset in [StudentPreset::Textured, StudentPreset::NeutralGray, StudentPreset::Blemish] {
            for prefer_cuda in [false, true] {
                let mut model = StudentEndpointModel { preset,
                    paths: StudentPaths::from_model("/nonexistent/not-a-model.onnx"), session: None,
                    prefer_cuda, execution_provider: None, cuda_fallback_reason: None };
                let src = source();
                assert_eq!(model.process(&src, 0.0).unwrap(), src);
                assert!(!model.session_loaded());
                assert_eq!(model.execution_provider(), None);
                assert_eq!(model.cuda_fallback_reason(), None);
            }
        }
    }

    #[test]
    fn endpoint_is_clipped_then_mixed_without_second_mask_or_linear_light() {
        let src = source();
        for preset in [StudentPreset::Textured, StudentPreset::NeutralGray, StudentPreset::Blemish] {
            let prepared = PreparedEndpoint::from_raw(&src, vec![-1.0, 0.8, 2.0], preset).unwrap();
            assert_eq!(prepared.preset(), preset);
            assert_eq!(prepared.at(0.0).unwrap(), src);
            assert_eq!(prepared.at(100.0).unwrap().pixels(), &[0.0, 0.8, 1.0]);
            let half = prepared.at(50.0).unwrap();
            for (a, b) in half.pixels().iter().zip([0.05, 0.6, 0.95]) { assert!((a-b).abs() < 1e-7); }
            let mut detached = prepared.at(100.0).unwrap();
            detached.pixels[0] = 0.7;
            assert_eq!(prepared.at(100.0).unwrap().pixels()[0], 0.0);
        }
    }

    #[test]
    fn degree_rejects_out_of_range_and_nonfinite() {
        for d in [-1.0, 101.0, f32::NAN, f32::INFINITY] { assert!(validate_degree(d).is_err()); }
        for d in [0.0, 25.0, 50.0, 75.0, 100.0] { assert!(validate_degree(d).is_ok()); }
    }

    #[test]
    fn source_and_endpoint_reject_bad_inputs() {
        assert!(SourceRgb::new(0, 1, vec![]).is_err());
        assert!(SourceRgb::new(1, 1, vec![0.0]).is_err());
        assert!(SourceRgb::new(1, 1, vec![0.0, f32::NAN, 1.0]).is_err());
        assert!(SourceRgb::new(1, 1, vec![0.0, 1.1, 1.0]).is_err());
        assert!(PreparedEndpoint::from_raw(&source(), vec![0.0, f32::INFINITY, 0.0], StudentPreset::NeutralGray).is_err());
    }

    #[test]
    fn padding_repeats_edge_and_preserves_rgb_planar_layout() {
        let src = SourceRgb::new(2, 1, vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6]).unwrap();
        let x = pack_nchw(&src).unwrap();
        assert_eq!(x.dim(), (1, 3, 16, 16));
        assert_eq!(x[[0, 0, 0, 0]], 0.1);
        assert_eq!(x[[0, 1, 0, 0]], 0.2);
        assert_eq!(x[[0, 2, 0, 0]], 0.3);
        assert_eq!(x[[0, 0, 15, 15]], 0.4);
        assert_eq!(x[[0, 1, 15, 15]], 0.5);
        assert_eq!(x[[0, 2, 15, 15]], 0.6);
        let data = x.as_slice().unwrap();
        assert_eq!(unpack_endpoint(&src, 16, 16, data).unwrap(), src.pixels);
    }

    #[test]
    fn arbitrary_odd_size_is_only_padded_and_cropped() {
        let src = SourceRgb::new(19, 33, vec![0.25; 19*33*3]).unwrap();
        let tensor = pack_nchw(&src).unwrap();
        assert_eq!(tensor.dim(), (1, 3, 48, 32));
        let raw = unpack_endpoint(&src, 48, 32, tensor.as_slice().unwrap()).unwrap();
        assert_eq!(raw, src.pixels);
    }

    #[test]
    fn full_100_degree_slider_is_linear_and_cached() {
        let prepared = PreparedEndpoint::from_raw(&source(), vec![0.2, 0.6, 0.8], StudentPreset::NeutralGray).unwrap();
        for d in [0.0, 25.0, 50.0, 75.0, 100.0] {
            let out = prepared.at(d).unwrap();
            for c in 0..3 {
                let expected = prepared.source.pixels[c] + (prepared.endpoint.pixels[c]-prepared.source.pixels[c])*(d/100.0);
                assert!((out.pixels[c]-expected).abs() < 1e-7);
            }
        }
    }

    #[test]
    fn wrong_model_artifact_is_rejected_without_ort() {
        let path = std::env::temp_dir().join(format!("pm-student-wrong-model-{}.onnx", std::process::id()));
        let mut file = std::fs::OpenOptions::new().create_new(true).write(true).open(&path).unwrap();
        use std::io::Write;
        file.write_all(b"not an ONNX artifact").unwrap();
        drop(file);
        for preset in [StudentPreset::Textured, StudentPreset::NeutralGray, StudentPreset::Blemish] {
            assert!(verify_model(&path, preset).is_err());
        }
        // Exact owned fixture path, never a computed host project path.
        assert_eq!(path.parent(), Some(std::env::temp_dir().as_path()));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn fixed_preset_identities_are_distinct_and_only_three_presets_parse() {
        let presets = [StudentPreset::Textured, StudentPreset::NeutralGray, StudentPreset::Blemish];
        for (i, preset) in presets.iter().enumerate() {
            assert_eq!(StudentPreset::parse(preset.key()).unwrap(), *preset);
            for other in &presets[..i] {
                assert_ne!(preset.identity().model_sha256, other.identity().model_sha256);
                assert_ne!(preset.identity().report_sha256, other.identity().report_sha256);
            }
        }
        assert!(StudentPreset::parse("blemish_v5").is_err());
        assert_ne!(StudentPreset::Blemish.identity().teacher_manifest_sha256, TEACHER_MANIFEST_SHA);
    }

    #[test]
    fn blemish_qualification_requires_attestation_and_unchanged_local_evidence() {
        let path = std::env::temp_dir().join(format!("pm-student-qualification-{}.json", std::process::id()));
        let mut file = std::fs::OpenOptions::new().create_new(true).write(true).open(&path).unwrap();
        use std::io::Write;
        file.write_all(b"fixture research review").unwrap();
        drop(file);
        let payload = serde_json::json!({
            "schema": 2, "preset": "blemish",
            "teacher_validation": {
                "validated": true, "degree": 100, "scope": "fixture research review",
                "teacher_signatures": {"blemish": BLEMISH_BASE_TEACHER_SIGNATURE},
                "evidence": [{"path": path.to_str().unwrap(), "sha256": file_sha(&path).unwrap()}]
            }
        });
        assert!(verify_blemish_qualification(&payload).is_ok());
        for (field, invalid) in [
            ("validated", serde_json::json!(false)),
            ("degree", serde_json::json!(50)),
            ("preset", serde_json::json!("textured")),
            ("scope", serde_json::json!(" ")),
            ("teacher_signatures", serde_json::json!({"blemish": "0".repeat(64)})),
            ("evidence", serde_json::json!([])),
            ("evidence", serde_json::json!([{}])),
            ("evidence", serde_json::json!([{"path": path.to_str().unwrap()}])),
        ] {
            let mut invalid_payload = payload.clone();
            invalid_payload["teacher_validation"][field] = invalid;
            assert!(verify_blemish_qualification(&invalid_payload).is_err(), "accepted invalid {field}");
        }
        std::fs::write(&path, b"changed qualification evidence").unwrap();
        assert!(verify_blemish_qualification(&payload).unwrap_err().to_string().contains("SHA-256 mismatch"));
        std::fs::remove_file(&path).unwrap();
        assert!(verify_blemish_qualification(&payload).is_err());
    }
}
