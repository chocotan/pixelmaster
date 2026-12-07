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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetouchPreset {
    Textured,
    NeutralGray,
    Blemish,
    BlemishMultiHead,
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
    Bbw,
    Ljw,
    Zzw,
    Yjfg,
    Sypt,
    EyeWhiten,
    BodySkinUnify,
    FootVeins,
    StretchMarks,
    ToothRepair,
    EyelidGen,
    MakeupRemoval,
    ClavicleEnhance,
    Plump,
    JawlineEnhance,
    TattooRemove,
}

impl RetouchPreset {
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "textured" => Ok(Self::Textured),
            "neutral_gray" => Ok(Self::NeutralGray),
            "blemish" => Ok(Self::Blemish),
            "blemish_multihead" => Ok(Self::BlemishMultiHead),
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
            "bbw" => Ok(Self::Bbw),
            "ljw" => Ok(Self::Ljw),
            "zzw" => Ok(Self::Zzw),
            "yjfg" => Ok(Self::Yjfg),
            "sypt" => Ok(Self::Sypt),
            "eye_whiten" => Ok(Self::EyeWhiten),
            "body_skin_unify" => Ok(Self::BodySkinUnify),
            "foot_veins" => Ok(Self::FootVeins),
            "stretch_marks" => Ok(Self::StretchMarks),
            "tooth_repair" => Ok(Self::ToothRepair),
            "eyelid_gen" => Ok(Self::EyelidGen),
            "makeup_removal" => Ok(Self::MakeupRemoval),
            "clavicle_enhance" => Ok(Self::ClavicleEnhance),
            "plump" => Ok(Self::Plump),
            "jawline_enhance" => Ok(Self::JawlineEnhance),
            "tattoo_remove" => Ok(Self::TattooRemove),
            _ => anyhow::bail!("unsupported fixed retouch preset: {value}"),
        }
    }

    pub fn key(self) -> &'static str {
        match self {
            Self::Textured => "textured",
            Self::NeutralGray => "neutral_gray",
            Self::Blemish => "blemish",
            Self::BlemishMultiHead => "blemish_multihead",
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
            Self::Bbw => "bbw",
            Self::Ljw => "ljw",
            Self::Zzw => "zzw",
            Self::Yjfg => "yjfg",
            Self::Sypt => "sypt",
            Self::EyeWhiten => "eye_whiten",
            Self::BodySkinUnify => "body_skin_unify",
            Self::FootVeins => "foot_veins",
            Self::StretchMarks => "stretch_marks",
            Self::ToothRepair => "tooth_repair",
            Self::EyelidGen => "eyelid_gen",
            Self::MakeupRemoval => "makeup_removal",
            Self::ClavicleEnhance => "clavicle_enhance",
            Self::Plump => "plump",
            Self::JawlineEnhance => "jawline_enhance",
            Self::TattooRemove => "tattoo_remove",
        }
    }

    pub fn is_batch_masked_v3(self) -> bool {
        matches!(
            self,
            Self::BlemishMultiHead
                | Self::BodyBlemish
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
                | Self::Bbw
                | Self::Ljw
                | Self::Zzw
                | Self::Yjfg
                | Self::Sypt
                | Self::BodySkinUnify
                | Self::FootVeins
                | Self::StretchMarks
                | Self::ToothRepair
                | Self::EyelidGen
                | Self::MakeupRemoval
                | Self::ClavicleEnhance
                | Self::Plump
                | Self::JawlineEnhance
                | Self::TattooRemove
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
                    | RetouchPreset::EyeWhiten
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

    /// Run a 6-channel multi-head blemish model (`[1,4,H,W] -> [1,6,H,W]`), returning
    /// interleaved repaired RGB (`3 * W * H`) and `[blemish_m, acne_m, spot_m]` tri-masks (`3 * W * H`).
    pub fn prepare_multihead_6ch(
        &mut self,
        source: &SourceRgb,
        mask: &SourceMask,
        preserved_mask: Option<&SourceMask>,
    ) -> Result<PreparedMultiHead6Ch> {
        ensure!(
            self.preset == RetouchPreset::BlemishMultiHead,
            "prepare_multihead_6ch requires RetouchPreset::BlemishMultiHead"
        );
        mask.validate_source(source)?;
        if let Some(preserved) = preserved_mask {
            preserved.validate_source(source)?;
        }
        let tensor = pack_masked_nchw(source, mask)?;
        let (_, _, h, w) = tensor.dim();
        self.session()?;
        let value = ort::value::Value::from_array(tensor)
            .map_err(|e| anyhow::anyhow!("multihead retouch tensor: {e:?}"))?;
        let is_cuda = self.execution_provider == Some(RetouchExecutionProvider::Cuda);
        let run_options = if is_cuda {
            let mut opts = ort::session::RunOptions::new()
                .map_err(|e| anyhow::anyhow!("retouch run options: {e:?}"))?;
            let _ = opts.set("memory.enable_memory_arena_shrinkage", "gpu:0");
            Some(opts)
        } else {
            None
        };
        let outputs = if let Some(opts) = &run_options {
            self.session()?
                .run_with_options(ort::inputs!["rgb_mask" => value], opts)
                .map_err(|e| anyhow::anyhow!("multihead blemish inference: {e:?}"))?
        } else {
            self.session()?
                .run(ort::inputs!["rgb_mask" => value])
                .map_err(|e| anyhow::anyhow!("multihead blemish inference: {e:?}"))?
        };
        let output = outputs
            .get("repair_and_masks")
            .context("multihead blemish output name mismatch")?;
        let (shape, data) = output
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("multihead blemish output tensor: {e:?}"))?;
        let dimensions: Vec<i64> = shape.iter().copied().collect();
        ensure!(
            dimensions == [1, 6, h as i64, w as i64],
            "unexpected multihead blemish output {dimensions:?}"
        );
        let plane = h * w;
        let sw = source.width;
        let sh = source.height;
        let mut repair_rgb = vec![0.0f32; sw * sh * 3];
        let mut tri_masks = vec![0.0f32; sw * sh * 3];
        for y in 0..sh {
            let src_row = y * w;
            let dst_row = y * sw;
            for x in 0..sw {
                let s_idx = src_row + x;
                let d_px = dst_row + x;
                let d3 = d_px * 3;
                let m = mask.pixels[d_px].clamp(0.0, 1.0);
                let blocked = m == 0.0 || preserved_mask.is_some_and(|p| p.pixels[d_px] > 0.0);
                if blocked {
                    repair_rgb[d3..d3 + 3].copy_from_slice(&source.pixels[d3..d3 + 3]);
                } else {
                    repair_rgb[d3] = data[s_idx].clamp(0.0, 1.0);
                    repair_rgb[d3 + 1] = data[plane + s_idx].clamp(0.0, 1.0);
                    repair_rgb[d3 + 2] = data[2 * plane + s_idx].clamp(0.0, 1.0);
                    tri_masks[d3] = (data[3 * plane + s_idx].clamp(0.0, 1.0)) * m;
                    tri_masks[d3 + 1] = (data[4 * plane + s_idx].clamp(0.0, 1.0)) * m;
                    tri_masks[d3 + 2] = (data[5 * plane + s_idx].clamp(0.0, 1.0)) * m;
                }
            }
        }
        Ok(PreparedMultiHead6Ch {
            repair_rgb,
            tri_masks,
        })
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
