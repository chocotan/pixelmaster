//! CPU baseline and CUDA-first executor for eight fixed strength-100 retouch exports.
//!
//! An explicit caller selects a preset and artifact paths. The fixed digests below
//! identify the reviewed textured/neutral-gray v4 and blemish v6 exports; they do
//! not grant commercial/distribution approval. Blemish additionally verifies the
//! reference qualification evidence at its original local paths.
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
const REFERENCE_MANIFEST_SHA: &str =
    "035d899f36a0a9767e27366daa7d9a2d3e9ea283040e21ee65905b5deab8fe8f";
const BLEMISH_BASE_REFERENCE_SIGNATURE: &str =
    "6caf3d944f552127703881e3216d6db2ae7ecaf278d14684db8747171b9927d5";
const EFFECT_FIELDS: &[&str] = &[
    "neutral_gray", "textured_smooth", "blemish", "qxc",
    "hand_neutral_gray", "uniform_skin_tone",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetouchPreset {
    Textured,
    NeutralGray,
    Blemish,
    FaceSkinUnify,
    EyeHxs,
    BodyNeutralGray,
    BodyHLSmooth,
    Flw,
    BodyBlemish,
    BodyBlemishDeep,
    Quzhi,
    Ttw,
    Yzw,
    Hyq,
    Qyd,
    Qwc,
    Cw,
    Mow,
    Czw,
    Qhq,
    Qhz,
    Jw,
    Sxb,
    Furu,
    Wg,
    Lk,
    Ycxc,
    Ycby,
    Qsf,
    HairSmooth,
    HairGloss,
    HairGray,
    HairPart,
    HairStrand,
    HairColPos,
    HairColNeg,
    ClothesDetail,
    ClothesCoarse,
    Qyg,
    HandVeins,
    HandNeutral,
}

impl RetouchPreset {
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
            "body_blemish" => Ok(Self::BodyBlemish),
            "body_blemish_deep" => Ok(Self::BodyBlemishDeep),
            "quzhi" => Ok(Self::Quzhi),
            "ttw" => Ok(Self::Ttw),
            "yzw" => Ok(Self::Yzw),
            "hyq" => Ok(Self::Hyq),
            "qyd" => Ok(Self::Qyd),
            "qwc" => Ok(Self::Qwc),
            "cw" => Ok(Self::Cw),
            "mow" => Ok(Self::Mow),
            "czw" => Ok(Self::Czw),
            "qhq" => Ok(Self::Qhq),
            "qhz" => Ok(Self::Qhz),
            "jw" => Ok(Self::Jw),
            "sxb" => Ok(Self::Sxb),
            "furu" => Ok(Self::Furu),
            "wg" => Ok(Self::Wg),
            "lk" => Ok(Self::Lk),
            "ycxc" => Ok(Self::Ycxc),
            "ycby" => Ok(Self::Ycby),
            "qsf" => Ok(Self::Qsf),
            "hair_smooth" => Ok(Self::HairSmooth),
            "hair_gloss" => Ok(Self::HairGloss),
            "hair_gray" => Ok(Self::HairGray),
            "hair_part" => Ok(Self::HairPart),
            "hair_strand" => Ok(Self::HairStrand),
            "hair_col_pos" => Ok(Self::HairColPos),
            "hair_col_neg" => Ok(Self::HairColNeg),
            "clothes_detail" => Ok(Self::ClothesDetail),
            "clothes_coarse" => Ok(Self::ClothesCoarse),
            "qyg" => Ok(Self::Qyg),
            "hand_veins" => Ok(Self::HandVeins),
            "hand_neutral" => Ok(Self::HandNeutral),
            _ => anyhow::bail!("unsupported fixed retouch preset: {value}"),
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
            Self::BodyBlemish => "body_blemish",
            Self::BodyBlemishDeep => "body_blemish_deep",
            Self::Quzhi => "quzhi",
            Self::Ttw => "ttw",
            Self::Yzw => "yzw",
            Self::Hyq => "hyq",
            Self::Qyd => "qyd",
            Self::Qwc => "qwc",
            Self::Cw => "cw",
            Self::Mow => "mow",
            Self::Czw => "czw",
            Self::Qhq => "qhq",
            Self::Qhz => "qhz",
            Self::Jw => "jw",
            Self::Sxb => "sxb",
            Self::Furu => "furu",
            Self::Wg => "wg",
            Self::Lk => "lk",
            Self::Ycxc => "ycxc",
            Self::Ycby => "ycby",
            Self::Qsf => "qsf",
            Self::HairSmooth => "hair_smooth",
            Self::HairGloss => "hair_gloss",
            Self::HairGray => "hair_gray",
            Self::HairPart => "hair_part",
            Self::HairStrand => "hair_strand",
            Self::HairColPos => "hair_col_pos",
            Self::HairColNeg => "hair_col_neg",
            Self::ClothesDetail => "clothes_detail",
            Self::ClothesCoarse => "clothes_coarse",
            Self::Qyg => "qyg",
            Self::HandVeins => "hand_veins",
            Self::HandNeutral => "hand_neutral",
        }
    }

    pub fn is_batch_masked_v3(self) -> bool {
        matches!(
            self,
            Self::BodyBlemish
                | Self::BodyBlemishDeep
                | Self::Quzhi
                | Self::Ttw
                | Self::Yzw
                | Self::Hyq
                | Self::Qyd
                | Self::Qwc
                | Self::Cw
                | Self::Mow
                | Self::Czw
                | Self::Qhq
                | Self::Qhz
                | Self::Jw
                | Self::Sxb
                | Self::Furu
                | Self::Wg
                | Self::Lk
                | Self::Ycxc
                | Self::Ycby
                | Self::Qsf
                | Self::HairSmooth
                | Self::HairGloss
                | Self::HairGray
                | Self::HairPart
                | Self::HairStrand
                | Self::HairColPos
                | Self::HairColNeg
                | Self::ClothesDetail
                | Self::ClothesCoarse
                | Self::Qyg
                | Self::HandVeins
                | Self::HandNeutral
        )
    }

    pub fn input_channels(self) -> usize {
        if matches!(self, Self::BodyNeutralGray | Self::BodyHLSmooth | Self::Flw)
            || self.is_batch_masked_v3()
        {
            4
        } else {
            3
        }
    }

    pub fn model_bytes(self) -> u64 {
        match self {
            Self::BodyNeutralGray => 19_619_258,
            Self::BodyHLSmooth | Self::Flw => 19_620_795,
            _ => MODEL_BYTES,
        }
    }

    pub fn identity(self) -> RetouchIdentity {
        match self {
            Self::Textured => RetouchIdentity {
                id: "pm-local-research-textured-strength100-10k-v4",
                model_sha256: "38bb20c2473301643372fc1db9db8410e0a10d4dc06357040becbf0396b48816",
                report_sha256: "3b9078735d6657372c8caee8a277b2f1e79e72a15de67350a309a4020da604be",
                reference_manifest_sha256: REFERENCE_MANIFEST_SHA,
                reference_signature: "6c2dbc3359106e7f52b3afe673998cca98f0d05c710bc19a48968b66d7e4dad5",
                split_sha256: "53dc894f0d0586a181efd83e496f42d66d43c5f0622fe12740a20ea97f5c9ec6",
                degree_field: "textured_smooth",
            },
            Self::NeutralGray => RetouchIdentity {
                id: "pm-local-research-neutral-gray-strength100-10k-v4",
                model_sha256: "c0bfd412b96a303202a85de925e9f29ba0359dd5f2ac167973eee441e18fc627",
                report_sha256: "71c0507ab70d0043655a15ce8f0ab523f9fd0841df906aa5c77918fea019cdf7",
                reference_manifest_sha256: REFERENCE_MANIFEST_SHA,
                reference_signature: "b6d141edb92ef3b7e936cfdabae8592d331f80f722d5a2bb8cd7721edba966d5",
                split_sha256: "b5845e3a16ba6c7288f38e0ffc9feabe66943a1fe331d5e34bf13ed25496e35e",
                degree_field: "neutral_gray",
            },
            Self::Blemish => RetouchIdentity {
                id: "pm-local-research-blemish-strength100-effectcrop128-v6",
                model_sha256: "9553dc1b456cf794ab734609a8eb56b857b54ad0dac756962a34902a4c200668",
                report_sha256: "ca225e81f81a6fe2ea2366e31af7fb675627b1e845f709bf036bfce3a74d25a6",
                reference_manifest_sha256: "d1471beb53f9f5affe2b8e0ac77a8bbf3ce90b51ec2f6cbc03066dd26307ffa6",
                reference_signature: "4aa4ec3c305442efccdf68e7919243c49355ccaaf4f7bdae44a202d2c2afd61e",
                split_sha256: "0a63a7791fae2e9b7178172ce95590e9fa2a94f4d561ea870afd4dc3ad936874",
                degree_field: "blemish",
            },
            _ => features::identity(self),
        }
    }
}

/// Fixed artifact identity, separate from any commercial model approval.
#[derive(Clone, Copy, Debug)]
pub struct RetouchIdentity {
    pub id: &'static str,
    pub model_sha256: &'static str,
    pub report_sha256: &'static str,
    pub reference_manifest_sha256: &'static str,
    pub reference_signature: &'static str,
    pub split_sha256: &'static str,
    pub degree_field: &'static str,
}

#[derive(Clone, Debug)]
pub struct RetouchPaths {
    pub model: PathBuf,
    pub report: PathBuf,
    /// Explicit relocated copy is permitted only with the fixed manifest digest.
    /// None uses the manifest path recorded in the immutable export report.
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

fn verify_model(path: &Path, preset: RetouchPreset) -> Result<()> {
    ensure!(path.metadata()?.len() == preset.model_bytes(), "retouch model byte size mismatch");
    ensure!(file_sha(path)? == preset.identity().model_sha256, "retouch model SHA-256 mismatch");
    Ok(())
}

fn verify_artifacts(paths: &RetouchPaths, preset: RetouchPreset) -> Result<()> {
    if !matches!(preset, RetouchPreset::Textured | RetouchPreset::NeutralGray | RetouchPreset::Blemish) {
        return features::verify_artifacts(paths, preset);
    }
    let identity = preset.identity();
    verify_model(&paths.model, preset)?;
    ensure!(file_sha(&paths.report)? == identity.report_sha256, "fixed retouch export sidecar SHA-256 mismatch");
    let report: Value = serde_json::from_reader(File::open(&paths.report)?)?;
    ensure!(report["status"] == "passed" && report["preset"] == preset.key(), "retouch export status/preset mismatch");
    ensure!(report["schema_version"] == 1 && report["onnx_bytes"] == MODEL_BYTES,
            "unsupported retouch export schema/size");
    ensure!(report["onnx_sha256"] == identity.model_sha256,
            "retouch export identity mismatch");
    ensure!(report["contract_sha256"] == identity.split_sha256, "retouch frozen split mismatch");
    ensure!(report["tensor_contract"]["input"] == "float32 NCHW RGB [0,1]"
            && report["tensor_contract"]["output"] == "raw LightUNet.forward, unclamped"
            && report["tensor_contract"]["recommended_spatial_multiple"] == 16,
            "retouch tensor contract mismatch");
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
    let plane = h * w;
    let slice = array.as_slice_mut().context("noncontiguous NCHW allocation")?;
    let (r_plane, rest) = slice.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);
    let sw = source.width;
    let sh = source.height;
    let pixels = &source.pixels;
    for y in 0..sh {
        let src_row = &pixels[y * sw * 3..(y + 1) * sw * 3];
        let dst = y * w;
        for (x, rgb) in src_row.chunks_exact(3).enumerate() {
            r_plane[dst + x] = rgb[0];
            g_plane[dst + x] = rgb[1];
            b_plane[dst + x] = rgb[2];
        }
        if w > sw {
            let last = dst + sw - 1;
            let (er, eg, eb) = (r_plane[last], g_plane[last], b_plane[last]);
            r_plane[dst + sw..dst + w].fill(er);
            g_plane[dst + sw..dst + w].fill(eg);
            b_plane[dst + sw..dst + w].fill(eb);
        }
    }
    if h > sh {
        let last_row = (sh - 1) * w;
        for y in sh..h {
            let dst = y * w;
            r_plane.copy_within(last_row..last_row + w, dst);
            g_plane.copy_within(last_row..last_row + w, dst);
            b_plane.copy_within(last_row..last_row + w, dst);
        }
    }
    Ok(array)
}

fn pack_masked_nchw(source: &SourceRgb, mask: &SourceMask) -> Result<Array4<f32>> {
    mask.validate_source(source)?;
    let (h, w) = padded_shape(source)?;
    let mut array = Array4::<f32>::zeros((1, 4, h, w));
    let plane = h * w;
    let slice = array.as_slice_mut().context("noncontiguous NCHW allocation")?;
    let (r_plane, rest) = slice.split_at_mut(plane);
    let (g_plane, rest) = rest.split_at_mut(plane);
    let (b_plane, m_plane) = rest.split_at_mut(plane);
    let sw = source.width;
    let sh = source.height;
    let pixels = &source.pixels;
    let mask_pixels = &mask.pixels;
    for y in 0..sh {
        let src_row = &pixels[y * sw * 3..(y + 1) * sw * 3];
        let dst = y * w;
        for (x, rgb) in src_row.chunks_exact(3).enumerate() {
            r_plane[dst + x] = rgb[0];
            g_plane[dst + x] = rgb[1];
            b_plane[dst + x] = rgb[2];
        }
        if w > sw {
            let last = dst + sw - 1;
            let (er, eg, eb) = (r_plane[last], g_plane[last], b_plane[last]);
            r_plane[dst + sw..dst + w].fill(er);
            g_plane[dst + sw..dst + w].fill(eg);
            b_plane[dst + sw..dst + w].fill(eb);
        }
        // Mask padding is zero, unlike the edge-repeated RGB channels.
        m_plane[dst..dst + sw].copy_from_slice(&mask_pixels[y * sw..(y + 1) * sw]);
    }
    if h > sh {
        let last_row = (sh - 1) * w;
        for y in sh..h {
            let dst = y * w;
            r_plane.copy_within(last_row..last_row + w, dst);
            g_plane.copy_within(last_row..last_row + w, dst);
            b_plane.copy_within(last_row..last_row + w, dst);
        }
    }
    Ok(array)
}

fn unpack_endpoint(source: &SourceRgb, h: usize, w: usize, data: &[f32]) -> Result<Vec<f32>> {
    let plane = h.checked_mul(w).context("endpoint shape overflow")?;
    ensure!(data.len() == plane.checked_mul(3).context("endpoint length overflow")?, "retouch output length mismatch");
    ensure!(data.iter().all(|x| x.is_finite()), "nonfinite padded retouch output");
    let (r_plane, rest) = data.split_at(plane);
    let (g_plane, b_plane) = rest.split_at(plane);
    let sw = source.width;
    let mut pixels = vec![0.0f32; source.pixels.len()];
    for y in 0..source.height {
        let src = y * w;
        let dst_row = &mut pixels[y * sw * 3..(y + 1) * sw * 3];
        for (x, out) in dst_row.chunks_exact_mut(3).enumerate() {
            out[0] = r_plane[src + x];
            out[1] = g_plane[src + x];
            out[2] = b_plane[src + x];
        }
    }
    Ok(pixels)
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

fn retouch_session_builder_with_ep(
    ep: Option<ort::execution_providers::ExecutionProviderDispatch>,
) -> Result<ort::session::builder::SessionBuilder> {
    let is_gpu = ep.is_some();
    let provider = ep.unwrap_or_else(|| ort::ep::CPU::default().build().error_on_failure());
    let builder = Session::builder().map_err(|e| anyhow::anyhow!("ORT builder: {e:?}"))?
        .with_no_environment_execution_providers()
        .map_err(|e| anyhow::anyhow!("disable global GPU providers: {e:?}"))?
        .with_execution_providers([provider])
        .map_err(|e| anyhow::anyhow!("retouch provider registration: {e:?}"))?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("ORT optimization: {e:?}"))?
        .with_intra_threads(if is_gpu { 1 } else { 4 })
        .map_err(|e| anyhow::anyhow!("ORT threads: {e:?}"))?;
    Ok(builder)
}

/// Explicit fixed-artifact loader with lazy session initialization.
///
/// This executor pins its own fixed artifact allowlist and immutable export and
/// reference identities rather than using `pm_session`. Blemish also requires
/// local qualification files to retain their recorded SHA-256 digests.
pub struct RetouchEndpointModel {
    preset: RetouchPreset,
    paths: RetouchPaths,
    session: Option<Session>,
    prefer_cuda: bool,
    execution_provider: Option<RetouchExecutionProvider>,
    cuda_fallback_reason: Option<String>,
    verified_stamp: Option<(u64, Option<std::time::SystemTime>)>,
}

fn file_stamp(path: &Path) -> Option<(u64, Option<std::time::SystemTime>)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.len(), meta.modified().ok()))
}

impl RetouchEndpointModel {
    /// Unchanged CPU-only, four-thread numerical baseline.
    pub fn new_research(preset: RetouchPreset, paths: RetouchPaths) -> Result<Self> {
        verify_artifacts(&paths, preset)?;
        let verified_stamp = file_stamp(&paths.model);
        Ok(Self {
            preset,
            paths,
            session: None,
            prefer_cuda: false,
            execution_provider: None,
            cuda_fallback_reason: None,
            verified_stamp,
        })
    }

    /// Prefer CUDA device 0, falling back to CPU if CUDA session creation fails.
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

    /// Release the underlying ONNX Runtime session (and its GPU VRAM arena) while keeping
    /// verified path metadata so future calls can lazily reload without re-hashing unchanged files.
    pub fn unload_session(&mut self) {
        self.session = None;
    }

    pub fn identity(&self) -> RetouchIdentity { self.preset.identity() }
    pub fn session_loaded(&self) -> bool { self.session.is_some() }
    /// None until the first nonzero inference initializes a session.
    pub fn execution_provider(&self) -> Option<RetouchExecutionProvider> { self.execution_provider }
    /// Registration/load error or explicit CPU override; None for the CPU baseline.
    pub fn cuda_fallback_reason(&self) -> Option<&str> { self.cuda_fallback_reason.as_deref() }

    fn session(&mut self) -> Result<&mut Session> {
        if self.session.is_none() {
            // Re-verify on-disk bytes only if the file size or mtime changed since initial verification.
            let cur_stamp = file_stamp(&self.paths.model);
            if self.verified_stamp.is_none() || self.verified_stamp != cur_stamp {
                if matches!(self.preset, RetouchPreset::Textured | RetouchPreset::NeutralGray | RetouchPreset::Blemish) {
                    verify_model(&self.paths.model, self.preset)?;
                } else {
                    verify_artifacts(&self.paths, self.preset)?;
                }
                self.verified_stamp = file_stamp(&self.paths.model);
            }
            crate::session::ensure_ort_dylib()?;
            if self.prefer_cuda {
                self.cuda_fallback_reason = None;
                if std::env::var_os("PM_AI_CPU").is_some() {
                    self.cuda_fallback_reason = Some("PM_AI_CPU is set".into());
                } else {
                    let mut last_err: Option<String> = None;
                    for (kind, ep) in crate::session::accelerated_providers(true) {
                        let attempt = retouch_session_builder_with_ep(Some(ep)).and_then(|mut builder| {
                            builder
                                .commit_from_file(&self.paths.model)
                                .map_err(|e| anyhow::anyhow!("load {} retouch model: {e:?}", kind.label()))
                        });
                        match attempt {
                            Ok(session) => {
                                self.session = Some(session);
                                self.execution_provider = Some(match kind {
                                    crate::session::AcceleratedProvider::Cuda => RetouchExecutionProvider::Cuda,
                                    crate::session::AcceleratedProvider::CoreMl => RetouchExecutionProvider::CoreMl,
                                    crate::session::AcceleratedProvider::DirectMl => RetouchExecutionProvider::DirectMl,
                                });
                                last_err = None;
                                break;
                            }
                            Err(error) => {
                                last_err = Some(format!("{error:#}"));
                            }
                        }
                    }
                    self.cuda_fallback_reason = last_err;
                }
                if let Some(reason) = &self.cuda_fallback_reason {
                    eprintln!("[pm-ai] retouch {} GPU unavailable, using CPU: {reason}", self.preset.key());
                }
            }
            if self.session.is_none() {
                self.session = Some(retouch_session_builder_with_ep(None)?
                    .commit_from_file(&self.paths.model)
                    .map_err(|e| anyhow::anyhow!("load CPU retouch model: {e:?}"))?);
                self.execution_provider = Some(RetouchExecutionProvider::Cpu);
            }
        }
        Ok(self.session.as_mut().expect("initialized above"))
    }

    /// Unmasked RGB3 inference; four-channel presets require prepare_masked.
    /// Raw HXS calls preserve legacy RGB3 semantics and do not certify eye protection.
    pub fn prepare(&mut self, source: &SourceRgb) -> Result<PreparedEndpoint> {
        ensure!(self.preset.input_channels() == 3, "four-channel retouch model requires prepare_masked with an explicit matching mask");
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
    /// resize. Non512 HLSmooth results do not inherit fixed512 reference qualification.
    pub fn prepare_masked_unqualified_sizes(&mut self, source: &SourceRgb, mask: &SourceMask,
                                            preserved_mask: Option<&SourceMask>) -> Result<PreparedEndpoint> {
        self.prepare_masked_inner(source, mask, preserved_mask, true)
    }

    fn prepare_masked_inner(&mut self, source: &SourceRgb, mask: &SourceMask,
                            preserved_mask: Option<&SourceMask>, unqualified_sizes: bool) -> Result<PreparedEndpoint> {
        ensure!(
            matches!(
                self.preset,
                RetouchPreset::FaceSkinUnify
                    | RetouchPreset::EyeHxs
                    | RetouchPreset::BodyNeutralGray
                    | RetouchPreset::BodyHLSmooth
                    | RetouchPreset::Flw
            ) || self.preset.is_batch_masked_v3(),
            "prepare_masked is only for feature retouch models"
        );
        mask.validate_source(source)?;
        if let Some(preserved) = preserved_mask { preserved.validate_source(source)?; }
        ensure!(unqualified_sizes || self.preset != RetouchPreset::BodyHLSmooth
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
        if self.preset == RetouchPreset::BodyNeutralGray { prepared.blend_mask = Some(mask.clone()); }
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
        let value = ort::value::Value::from_array(tensor).map_err(|e| anyhow::anyhow!("retouch tensor: {e:?}"))?;
        let preset = self.preset;
        let (input_name, output_name) = if channels == 4 { ("rgb_mask", "rgb") } else { ("input", "output") };
        let is_cuda = self.execution_provider == Some(RetouchExecutionProvider::Cuda);
        let run_options = if is_cuda {
            // Release per-session CUDA activation workspace back to the driver after each run
            // while keeping model weights resident on GPU, preventing 15-24 concurrent retouch
            // sessions from hoarding >15 GB of idle activation arenas.
            let mut opts = ort::session::RunOptions::new()
                .map_err(|e| anyhow::anyhow!("retouch run options: {e:?}"))?;
            let _ = opts.set("memory.enable_memory_arena_shrinkage", "gpu:0");
            Some(opts)
        } else {
            None
        };
        let outputs = if let Some(opts) = &run_options {
            self.session()?
                .run_with_options(ort::inputs![input_name => value], opts)
                .map_err(|e| anyhow::anyhow!("research retouch inference: {e:?}"))?
        } else {
            self.session()?
                .run(ort::inputs![input_name => value])
                .map_err(|e| anyhow::anyhow!("research retouch inference: {e:?}"))?
        };
        ensure!(outputs.len() == 1, "retouch model must return one output");
        let output = outputs.get(output_name).context("retouch output name mismatch")?;
        let (shape, data) = output.try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("retouch output tensor: {e:?}"))?;
        let dimensions: Vec<i64> = shape.iter().copied().collect();
        ensure!(dimensions == [1, 3, h as i64, w as i64], "unexpected retouch output {dimensions:?}");
        if let Some(zero_mask) = zero_mask {
            // Check the exported exact-zero bypass before clipping/protection can hide a violation.
            for y in 0..h {
                for x in 0..w {
                    if zero_mask[y*w+x] {
                        let base = (y.min(source.height - 1) * source.width + x.min(source.width - 1)) * 3;
                        for c in 0..3 {
                            ensure!(data[c*h*w+y*w+x] == source.pixels[base+c],
                                    "masked retouch changed zero-mask RGB before clipping");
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
    #[ignore = "requires PM_RETOUCH_MODELS, PM_RETOUCH_TEST_IMAGE, ORT_DYLIB_PATH and PM_RETOUCH_PERFORMANCE_OUTPUT"]
    fn accelerated_runtime_provider_accuracy_and_speed() -> Result<()> {
        use std::time::Instant;
        let models = PathBuf::from(std::env::var("PM_RETOUCH_MODELS")?);
        let image_path = PathBuf::from(std::env::var("PM_RETOUCH_TEST_IMAGE")?);
        let output = PathBuf::from(std::env::var("PM_RETOUCH_PERFORMANCE_OUTPUT")?);
        std::fs::create_dir_all(&output)?;
        let edge: u32 = std::env::var("PM_RETOUCH_BENCH_EDGE").unwrap_or_else(|_| "576".into()).parse()?;
        ensure!((64..=1024).contains(&edge), "benchmark edge must be 64..=1024");
        let image = image::open(&image_path)?.resize_exact(edge, edge - 47, image::imageops::FilterType::Triangle).to_rgb32f();
        let src = SourceRgb::new(image.width() as usize, image.height() as usize, image.into_raw())?;
        let require_cuda = std::env::var("PM_RETOUCH_REQUIRE_CUDA").as_deref() == Ok("1");
        let mut results = Vec::new();
        for preset in [
            RetouchPreset::Textured,
            RetouchPreset::NeutralGray,
            RetouchPreset::Blemish,
        ] {
            let paths = crate::model_paths::resolve_retouch_paths(&models, preset.key());
            let mut cpu = RetouchEndpointModel::new_research(preset, paths.clone())?;
            let mut accelerated = RetouchEndpointModel::new_accelerated(preset, paths.clone())?;
            assert_eq!(accelerated.execution_provider(), None);
            assert_eq!(accelerated.process(&src, 0.0)?, src);
            assert!(!accelerated.session_loaded());
            let started = Instant::now();
            let reference = cpu.prepare(&src)?;
            let cpu_first_ms = started.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(cpu.execution_provider(), Some(RetouchExecutionProvider::Cpu));
            let started = Instant::now();
            let actual = accelerated.prepare(&src)?;
            let accelerated_first_ms = started.elapsed().as_secs_f64() * 1000.0;
            let cuda = accelerated.execution_provider() == Some(RetouchExecutionProvider::Cuda);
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
            let ep = if cuda {
                crate::session::accelerated_providers(true).into_iter().next().map(|(_, p)| p)
            } else {
                None
            };
            accelerated.session = Some(retouch_session_builder_with_ep(ep)?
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
        for preset in [RetouchPreset::Textured, RetouchPreset::NeutralGray, RetouchPreset::Blemish] {
            for prefer_cuda in [false, true] {
                let mut model = RetouchEndpointModel { preset,
                    paths: RetouchPaths::from_model("/nonexistent/not-a-model.onnx"), session: None,
                    prefer_cuda, execution_provider: None, cuda_fallback_reason: None,
                    verified_stamp: None };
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
        for preset in [RetouchPreset::Textured, RetouchPreset::NeutralGray, RetouchPreset::Blemish] {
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
        assert!(PreparedEndpoint::from_raw(&source(), vec![0.0, f32::INFINITY, 0.0], RetouchPreset::NeutralGray).is_err());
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
        let prepared = PreparedEndpoint::from_raw(&source(), vec![0.2, 0.6, 0.8], RetouchPreset::NeutralGray).unwrap();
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
        let path = std::env::temp_dir().join(format!("pm-retouch-wrong-model-{}.onnx", std::process::id()));
        let mut file = std::fs::OpenOptions::new().create_new(true).write(true).open(&path).unwrap();
        use std::io::Write;
        file.write_all(b"not an ONNX artifact").unwrap();
        drop(file);
        for preset in [RetouchPreset::Textured, RetouchPreset::NeutralGray, RetouchPreset::Blemish] {
            assert!(verify_model(&path, preset).is_err());
        }
        // Exact owned fixture path, never a computed host project path.
        assert_eq!(path.parent(), Some(std::env::temp_dir().as_path()));
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn fixed_preset_identities_are_distinct_and_only_three_presets_parse() {
        let presets = [RetouchPreset::Textured, RetouchPreset::NeutralGray, RetouchPreset::Blemish];
        for (i, preset) in presets.iter().enumerate() {
            assert_eq!(RetouchPreset::parse(preset.key()).unwrap(), *preset);
            for other in &presets[..i] {
                assert_ne!(preset.identity().model_sha256, other.identity().model_sha256);
                assert_ne!(preset.identity().report_sha256, other.identity().report_sha256);
            }
        }
        assert!(RetouchPreset::parse("blemish_v5").is_err());
        assert_ne!(RetouchPreset::Blemish.identity().reference_manifest_sha256, REFERENCE_MANIFEST_SHA);
    }
}
