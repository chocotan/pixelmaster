//! CPU baseline and CUDA-first executor for strength-100 retouch models.
//!
//! Callers select a preset and model path. Recorded artifact identities are
//! provenance only; compatible replacement ONNX files do not require export reports.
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
use rayon::prelude::*;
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
#[cfg(test)]
mod feature_tests;
#[cfg(test)]
pub(crate) mod digest_tests;

/// Minimum preserved mask strength treated as strict zero-leak core (e.g. iris core).
/// Pixels with `preserved >= PRESERVED_CORE_THRESHOLD` copy `source` identically
/// (`max_abs == 0.0`), while `(0.0, PRESERVED_CORE_THRESHOLD)` forms a smooth rim.
pub const PRESERVED_CORE_THRESHOLD: f32 = 0.85;
const REFERENCE_MANIFEST_SHA: &str =
    "035d899f36a0a9767e27366daa7d9a2d3e9ea283040e21ee65905b5deab8fe8f";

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
    WrinklesV2,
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
            "wrinkles_v2" => Ok(Self::WrinklesV2),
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
            Self::WrinklesV2 => "wrinkles_v2",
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
                | Self::WrinklesV2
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

    pub fn output_channels(self) -> usize {
        if matches!(self, Self::BlemishMultiHead) {
            6
        } else {
            3
        }
    }

    pub fn model_bytes(self) -> u64 {
        match self {
            Self::Textured | Self::NeutralGray | Self::Blemish | Self::FaceSkinUnify => 19_616_960,
            Self::BodyBlemish
            | Self::BodyBlemishDeep
            | Self::Quzhi
            | Self::Ttw
            | Self::Yzw
            | Self::Mow
            | Self::Czw
            | Self::Qwc
            | Self::Wg
            | Self::Lk
            | Self::Ycxc
            | Self::Ycby
            | Self::HairSmooth
            | Self::HairPart
            | Self::HairColPos
            | Self::HairColNeg
            | Self::Bbw
            | Self::Ljw
            | Self::Zzw => 19_620_795,
            Self::BodyNeutralGray
            | Self::BodyHLSmooth
            | Self::Qyd
            | Self::Cw
            | Self::Qhq
            | Self::Qhz
            | Self::Sxb
            | Self::Furu
            | Self::HairGray
            | Self::HandVeins
            | Self::HandNeutral => 22_413_725,
            Self::FootVeins
            | Self::StretchMarks
            | Self::ToothRepair
            | Self::ClavicleEnhance
            | Self::Plump
            | Self::JawlineEnhance
            | Self::TattooRemove => 15_881_047,
            Self::EyeHxs | Self::EyeWhiten => 24_750_465,
            Self::Qsf
            | Self::HairStrand
            | Self::Yjfg
            | Self::Sypt
            | Self::BodySkinUnify
            | Self::EyelidGen
            | Self::MakeupRemoval => 24_753_069,
            Self::Jw | Self::WrinklesV2 => 24_753_859,
            Self::BlemishMultiHead => 27_636_076,
            Self::ClothesDetail | Self::ClothesCoarse => 29_717_466,
            Self::Flw | Self::Hyq | Self::Qyg => 34_880_817,
            Self::HairGloss => 38_241_135,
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

fn padded_shape(source: &SourceRgb) -> Result<(usize, usize)> {
    let h = source.height.checked_add(15).context("height padding overflow")? / 16 * 16;
    let w = source.width.checked_add(15).context("width padding overflow")? / 16 * 16;
    h.checked_mul(w).and_then(|n| n.checked_mul(4)).context("padded tensor overflow")?;
    Ok((h, w))
}

fn fill_rgb_planes(source: &SourceRgb, h: usize, w: usize, item_slice: &mut [f32]) -> Result<()> {
    let plane = h * w;
    ensure!(item_slice.len() >= plane * 3, "noncontiguous NCHW allocation");
    let (r_plane, rest) = item_slice.split_at_mut(plane);
    let (g_plane, rest2) = rest.split_at_mut(plane);
    let b_plane = &mut rest2[..plane];
    let sw = source.width;
    let sh = source.height;
    let pixels = &source.pixels;
    if sh * w >= 65_536 {
        r_plane[..sh * w]
            .par_chunks_exact_mut(w)
            .zip(g_plane[..sh * w].par_chunks_exact_mut(w))
            .zip(b_plane[..sh * w].par_chunks_exact_mut(w))
            .enumerate()
            .for_each(|(y, ((rr, gr), br))| {
                let src_row = &pixels[y * sw * 3..(y + 1) * sw * 3];
                for (x, rgb) in src_row.chunks_exact(3).enumerate() {
                    rr[x] = rgb[0];
                    gr[x] = rgb[1];
                    br[x] = rgb[2];
                }
                if w > sw {
                    let (er, eg, eb) = (rr[sw - 1], gr[sw - 1], br[sw - 1]);
                    rr[sw..w].fill(er);
                    gr[sw..w].fill(eg);
                    br[sw..w].fill(eb);
                }
            });
    } else {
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
    Ok(())
}

fn pack_nchw(source: &SourceRgb) -> Result<Array4<f32>> {
    let (h, w) = padded_shape(source)?;
    // Match Python mode='edge'; never resize or interpolate input pixels.
    let mut array = Array4::<f32>::zeros((1, 3, h, w));
    let slice = array.as_slice_mut().context("noncontiguous NCHW allocation")?;
    fill_rgb_planes(source, h, w, slice)?;
    Ok(array)
}

fn fill_masked_planes(
    source: &SourceRgb,
    mask: &SourceMask,
    h: usize,
    w: usize,
    item_slice: &mut [f32],
) -> Result<()> {
    mask.validate_source(source)?;
    let plane = h * w;
    ensure!(item_slice.len() >= plane * 4, "noncontiguous masked NCHW allocation");
    fill_rgb_planes(source, h, w, &mut item_slice[..plane * 3])?;
    let m_plane = &mut item_slice[plane * 3..plane * 4];
    let sw = source.width;
    let sh = source.height;
    let mask_pixels = &mask.pixels;
    // Mask padding is zero, unlike the edge-repeated RGB channels.
    if sh * w >= 262_144 {
        m_plane[..sh * w]
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, m_row)| {
                m_row[..sw].copy_from_slice(&mask_pixels[y * sw..(y + 1) * sw]);
            });
    } else {
        for y in 0..sh {
            let dst = y * w;
            m_plane[dst..dst + sw].copy_from_slice(&mask_pixels[y * sw..(y + 1) * sw]);
        }
    }
    Ok(())
}

fn pack_masked_nchw(source: &SourceRgb, mask: &SourceMask) -> Result<Array4<f32>> {
    mask.validate_source(source)?;
    let (h, w) = padded_shape(source)?;
    let mut array = Array4::<f32>::zeros((1, 4, h, w));
    let slice = array.as_slice_mut().context("noncontiguous NCHW allocation")?;
    fill_masked_planes(source, mask, h, w, slice)?;
    Ok(array)
}

fn pack_masked_batch_nchw(
    items: &[(&SourceRgb, &SourceMask, Option<&SourceMask>)],
    channels: usize,
    h: usize,
    w: usize,
) -> Result<Array4<f32>> {
    let batch = items.len();
    let item_len = channels * h * w;
    let mut array = Array4::<f32>::zeros((batch, channels, h, w));
    let slice = array.as_slice_mut().context("noncontiguous batched NCHW allocation")?;
    for (idx, (source, mask, _)) in items.iter().enumerate() {
        let item_slice = &mut slice[idx * item_len..(idx + 1) * item_len];
        if channels == 4 {
            fill_masked_planes(source, mask, h, w, item_slice)?;
        } else {
            fill_rgb_planes(source, h, w, item_slice)?;
        }
    }
    Ok(array)
}

fn verify_and_unpack_item(
    source: &SourceRgb,
    mask_plane: Option<&[f32]>,
    h: usize,
    w: usize,
    data: &[f32],
) -> Result<Vec<f32>> {
    if let Some(m_plane) = mask_plane {
        // Check the exported exact-zero bypass before clipping/protection can hide a violation.
        let plane = h * w;
        if plane >= 65_536 {
            (0..h).into_par_iter().try_for_each(|y| -> Result<()> {
                let sy = y.min(source.height - 1);
                for x in 0..w {
                    if m_plane[y * w + x] == 0.0 {
                        let base = (sy * source.width + x.min(source.width - 1)) * 3;
                        for c in 0..3 {
                            ensure!(
                                data[c * plane + y * w + x] == source.pixels[base + c],
                                "masked retouch changed zero-mask RGB before clipping"
                            );
                        }
                    }
                }
                Ok(())
            })?;
        } else {
            for y in 0..h {
                let sy = y.min(source.height - 1);
                for x in 0..w {
                    if m_plane[y * w + x] == 0.0 {
                        let base = (sy * source.width + x.min(source.width - 1)) * 3;
                        for c in 0..3 {
                            ensure!(
                                data[c * plane + y * w + x] == source.pixels[base + c],
                                "masked retouch changed zero-mask RGB before clipping"
                            );
                        }
                    }
                }
            }
        }
    }
    unpack_endpoint(source, h, w, data)
}

fn unpack_endpoint(source: &SourceRgb, h: usize, w: usize, data: &[f32]) -> Result<Vec<f32>> {
    let plane = h.checked_mul(w).context("endpoint shape overflow")?;
    ensure!(data.len() == plane.checked_mul(3).context("endpoint length overflow")?, "retouch output length mismatch");
    let all_finite = if data.len() >= 65_536 {
        data.par_iter().all(|x| x.is_finite())
    } else {
        data.iter().all(|x| x.is_finite())
    };
    ensure!(all_finite, "nonfinite padded retouch output");
    let (r_plane, rest) = data.split_at(plane);
    let (g_plane, b_plane) = rest.split_at(plane);
    let sw = source.width;
    let mut pixels = vec![0.0f32; source.pixels.len()];
    if plane >= 65_536 {
        pixels
            .par_chunks_exact_mut(sw * 3)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src = y * w;
                for (x, out) in dst_row.chunks_exact_mut(3).enumerate() {
                    out[0] = r_plane[src + x];
                    out[1] = g_plane[src + x];
                    out[2] = b_plane[src + x];
                }
            });
    } else {
        for y in 0..source.height {
            let src = y * w;
            let dst_row = &mut pixels[y * sw * 3..(y + 1) * sw * 3];
            for (x, out) in dst_row.chunks_exact_mut(3).enumerate() {
                out[0] = r_plane[src + x];
                out[1] = g_plane[src + x];
                out[2] = b_plane[src + x];
            }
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
    let builder = crate::session::apply_shared_session_options(
        Session::builder().map_err(|e| anyhow::anyhow!("ORT builder: {e:?}"))?,
        is_gpu,
    )?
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
    warmed_shapes: HashSet<WarmedShapeKey>,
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
            warmed_shapes: HashSet::new(),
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

    /// Release the ONNX Runtime session so the model path can be loaded again.
    pub fn unload_session(&mut self) {
        self.session = None;
        self.execution_provider = None;
        self.warmed_shapes.clear();
    }

    pub fn set_cache_store(&mut self, store: Option<Arc<pm_cache::CacheStore>>) {
        self.cache_store = store;
    }

    /// True stage input shape aligned to `StageSpec::RoiPatch.edge` or single-tile contract
    /// (never speculatively runs a 2048px dummy tensor at startup).
    pub fn canonical_prewarm_shape(&self) -> (usize, usize) {
        match self.preset {
            RetouchPreset::EyeHxs
            | RetouchPreset::EyeWhiten
            | RetouchPreset::EyelidGen
            | RetouchPreset::Furu => (256, 256),
            RetouchPreset::Blemish | RetouchPreset::Textured | RetouchPreset::NeutralGray => {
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
            && self.warmed_shapes.contains(&WarmedShapeKey {
                provider: ep.label(),
                channels,
                height,
                width,
                input_name,
            })
    }

    pub fn warmed_shape_count(&self) -> usize {
        self.warmed_shapes.len()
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
        if self.warmed_shapes.contains(&key) {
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
            Some(RetouchExecutionProvider::Cuda) => crate::session::active_cuda_device_id(),
            Some(_) => None,
            None if self.prefer_cuda && std::env::var_os("PM_AI_CPU").is_none() => {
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
            match builder.clone().commit_from_file(&path) {Ok(session)=>return Ok(session),Err(error)=>eprintln!("[pm-ai] discard incompatible optimized graph: {error:?}")}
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
            Err(error)=>{let _=std::fs::remove_file(&temporary);eprintln!("[pm-ai] optimized graph serialization failed: {error:?}");source.load(builder).context("load retouch model")}
        }
    }

    fn session(&mut self) -> Result<&mut Session> {
        if self.session.is_none() {
            self.actual_model_sha256()?;
            crate::session::ensure_ort_dylib()?;
            if self.prefer_cuda {
                self.cuda_fallback_reason = None;
                if std::env::var_os("PM_AI_CPU").is_some() {
                    self.cuda_fallback_reason = Some("PM_AI_CPU is set".into());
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
                                        .filter(|&d| crate::session::ensure_shared_cuda_env_allocator(d))
                                } else {
                                    None
                                };
                                crate::session::record_session_cuda_shrink_device(&session, shrink_dev);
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
    /// allowance for RGB3 FaceSkinUnify/HXS. Preserved core (`>= PRESERVED_CORE_THRESHOLD`)
    /// is copied identically while transition rims blend smoothly (`1 - smooth_preserve`)
    /// so valid sclera edits near iris boundaries survive. Soft masks are never multiplied
    /// into the endpoint a second time. FLW expects a head-local ROI; HLSmooth requires a
    /// qualified 512x512 body ROI.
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
                RetouchPreset::Blemish
                    | RetouchPreset::FaceSkinUnify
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
        apply_preserved_endpoint_transition(source, mask, preserved_mask, &mut prepared.endpoint.pixels);
        if self.preset == RetouchPreset::BodyNeutralGray { prepared.blend_mask = Some(mask.clone()); }
        Ok(prepared)
    }

    /// Batched masked inference across ROIs with matching source extents (chunks of up to 4 on GPU/CPU).
    /// Falls back cleanly per-item within the active device on CUDA OOM for multi-item chunks, never CPU fallback.
    pub fn prepare_masked_batch(
        &mut self,
        items: &[(&SourceRgb, &SourceMask, Option<&SourceMask>)],
    ) -> Result<Vec<PreparedEndpoint>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 1 {
            return Ok(vec![self.prepare_masked(items[0].0, items[0].1, items[0].2)?]);
        }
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
            "prepare_masked_batch is only for feature retouch models"
        );
        let channels = self.preset.input_channels();
        let (h, w) = padded_shape(items[0].0)?;
        let sw = items[0].0.width;
        let sh = items[0].0.height;
        let all_same_shape = items.iter().all(|(src, _, _)| src.width == sw && src.height == sh);
        if !all_same_shape || (self.preset == RetouchPreset::BodyHLSmooth && (sw != 512 || sh != 512)) {
            let mut out = Vec::with_capacity(items.len());
            for &(src, mask, pres) in items {
                out.push(self.prepare_masked(src, mask, pres)?);
            }
            return Ok(out);
        }
        for &(src, mask, pres) in items {
            mask.validate_source(src)?;
            if let Some(p) = pres {
                p.validate_source(src)?;
            }
        }
        let tensor = pack_masked_batch_nchw(items, channels, h, w)?;
        let mask_planes: Vec<Vec<f32>> = if channels == 4 {
            let item_len = channels * h * w;
            let slice = tensor.as_slice().context("noncontiguous batched masked tensor")?;
            (0..items.len())
                .map(|i| slice[i * item_len + 3 * h * w..(i + 1) * item_len].to_vec())
                .collect()
        } else {
            Vec::new()
        };
        let batch_n = items.len();
        let (input_name, output_name) = if channels == 4 {
            ("rgb_mask", "rgb")
        } else {
            ("input", "output")
        };
        let preset = self.preset;
        let unpacked_batch = self.run_with_oom_fallback(
            input_name,
            tensor,
            "research batched retouch inference",
            |outputs| {
                ensure!(outputs.len() == 1, "retouch model must return one output");
                let output = outputs
                    .get(output_name)
                    .context("retouch output name mismatch")?;
                let (shape, data) = output
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("retouch output tensor: {e:?}"))?;
                let dimensions: Vec<i64> = shape.iter().copied().collect();
                ensure!(
                    dimensions == [batch_n as i64, 3, h as i64, w as i64],
                    "unexpected batched retouch output {dimensions:?}"
                );
                let out_item_len = 3 * h * w;
                let mut unpacked_all = Vec::with_capacity(batch_n);
                for (i, &(source, _, _)) in items.iter().enumerate() {
                    let out_slice = &data[i * out_item_len..(i + 1) * out_item_len];
                    let m_plane = mask_planes.get(i).map(|v| v.as_slice());
                    unpacked_all.push(verify_and_unpack_item(source, m_plane, h, w, out_slice)?);
                }
                Ok(unpacked_all)
            },
        );
        match unpacked_batch {
            Ok(unpacked_all) => {
                let mut results = Vec::with_capacity(batch_n);
                for (i, unpacked) in unpacked_all.into_iter().enumerate() {
                    let (source, mask, preserved_mask) = items[i];
                    let mut prepared = PreparedEndpoint::from_raw(source, unpacked, preset)?;
                    apply_preserved_endpoint_transition(
                        source,
                        mask,
                        preserved_mask,
                        &mut prepared.endpoint.pixels,
                    );
                    if preset == RetouchPreset::BodyNeutralGray {
                        prepared.blend_mask = Some(mask.clone());
                    }
                    results.push(prepared);
                }
                Ok(results)
            }
            Err(err) if is_cuda_oom_message(&err.to_string()) => {
                let mut results = Vec::with_capacity(batch_n);
                for &(source, mask, preserved_mask) in items {
                    results.push(self.prepare_masked(source, mask, preserved_mask)?);
                }
                Ok(results)
            }
            Err(err) => Err(err),
        }
    }

    fn run_with_oom_fallback<R>(
        &mut self,
        input_name: &'static str,
        tensor: Array4<f32>,
        err_prefix: &str,
        mut extract: impl FnMut(&ort::session::SessionOutputs<'_>) -> Result<R>,
    ) -> Result<R> {
        let (_, channels, h, w) = tensor.dim();
        let value = ort::value::Value::from_array(tensor)
            .map_err(|e| anyhow::anyhow!("retouch tensor: {e:?}"))?;
        self.session()?;
        let is_cuda = self.execution_provider == Some(RetouchExecutionProvider::Cuda);
        let ep_label = self.execution_provider.map(|ep| ep.label());
        let run_started = std::time::Instant::now();
        let result = {
            let session = self.session()?;
            let shrink_dev = crate::session::session_cuda_shrink_device(session);
            let run = crate::inference_cancellation::InferenceRun::new_with_cuda(shrink_dev)
                .map_err(|e| anyhow::anyhow!("retouch run options: {e:?}"))?;
            let res = session.run_with_options(ort::inputs![input_name => value.view()], &run.options);
            match res {
                Ok(outputs) => extract(&outputs).map_err(|e| format!("{e:#}")),
                Err(e) => Err(format!("{e:?}")),
            }
        };
        self.inference_ms += run_started.elapsed().as_secs_f64() * 1000.0;
        let err_msg = match result {
            Ok(value) => {
                if let Some(provider) = ep_label {
                    self.warmed_shapes.insert(WarmedShapeKey {
                        provider,
                        channels,
                        height: h,
                        width: w,
                        input_name,
                    });
                }
                return Ok(value);
            }
            Err(error) => error,
        };
        if is_cuda && is_cuda_oom_message(&err_msg) {
            self.unload_session();
            self.cuda_fallback_reason = Some(format!("CUDA VRAM exhausted: {err_msg}"));
            return Err(anyhow::anyhow!(
                "{err_prefix} CUDA VRAM exhausted (CPU fallback disabled): {err_msg}"
            ));
        }
        Err(anyhow::anyhow!("{err_prefix}: {err_msg}"))
    }

    fn infer(&mut self, source: &SourceRgb, tensor: Array4<f32>) -> Result<PreparedEndpoint> {
        let (_, channels, h, w) = tensor.dim();
        let mask_plane = if channels == 4 {
            Some(
                tensor
                    .as_slice()
                    .context("noncontiguous masked input")?[3 * h * w..]
                    .to_vec(),
            )
        } else {
            None
        };
        let preset = self.preset;
        let (input_name, output_name) = if channels == 4 { ("rgb_mask", "rgb") } else { ("input", "output") };
        let unpacked = self.run_with_oom_fallback(
            input_name,
            tensor,
            "research retouch inference",
            |outputs| {
                ensure!(outputs.len() == 1, "retouch model must return one output");
                let output = outputs.get(output_name).context("retouch output name mismatch")?;
                let (shape, data) = output.try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("retouch output tensor: {e:?}"))?;
                let dimensions: Vec<i64> = shape.iter().copied().collect();
                ensure!(dimensions == [1, 3, h as i64, w as i64], "unexpected retouch output {dimensions:?}");
                verify_and_unpack_item(source, mask_plane.as_deref(), h, w, data)
            },
        )?;
        PreparedEndpoint::from_raw(source, unpacked, preset)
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
        let sw = source.width;
        let sh = source.height;
        let (repair_rgb, tri_masks) = self.run_with_oom_fallback(
            "rgb_mask",
            tensor,
            "multihead blemish inference",
            |outputs| {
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
                        let keep = if m == 0.0 {
                            0.0
                        } else {
                            preserved_mask.map_or(1.0, |p| preserve_keep_edit(p.pixels[d_px]))
                        };
                        if keep <= 0.0 {
                            repair_rgb[d3..d3 + 3].copy_from_slice(&source.pixels[d3..d3 + 3]);
                        } else {
                            let pred = [
                                data[s_idx].clamp(0.0, 1.0),
                                data[plane + s_idx].clamp(0.0, 1.0),
                                data[2 * plane + s_idx].clamp(0.0, 1.0),
                            ];
                            for c in 0..3 {
                                let s = source.pixels[d3 + c];
                                repair_rgb[d3 + c] = if keep >= 1.0 {
                                    pred[c]
                                } else {
                                    s + (pred[c] - s) * keep
                                };
                            }
                            let eff_m = m * keep;
                            tri_masks[d3] = (data[3 * plane + s_idx].clamp(0.0, 1.0)) * eff_m;
                            tri_masks[d3 + 1] = (data[4 * plane + s_idx].clamp(0.0, 1.0)) * eff_m;
                            tri_masks[d3 + 2] = (data[5 * plane + s_idx].clamp(0.0, 1.0)) * eff_m;
                        }
                    }
                }
                Ok((repair_rgb, tri_masks))
            },
        )?;
        Ok(PreparedMultiHead6Ch {
            repair_rgb,
            tri_masks,
        })
    }
}

fn is_cuda_oom_message(msg: &str) -> bool {
    let lower = msg.to_ascii_lowercase();
    lower.contains("bfc_arena")
        || lower.contains("allocaterawinternal")
        || lower.contains("failed to allocate memory")
        || lower.contains("out of memory")
        || lower.contains("cudaerrormemoryallocation")
        || lower.contains("cudnn_status_alloc_failed")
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
