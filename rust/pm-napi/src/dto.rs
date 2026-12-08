use napi::bindgen_prelude::*;
use napi_derive::napi;
use pm_sdk::{AdjustParams, CurveBank, Recipe};
use std::path::PathBuf;

pub(crate) fn napi_err<E: std::fmt::Display>(err: E) -> Error {
    Error::from_reason(err.to_string())
}

pub(crate) fn sdk_err(err: anyhow::Error) -> Error {
    Error::new(
        if err.is::<pm_sdk::SdkCancellation>() { Status::Cancelled } else { Status::GenericFailure },
        format!("{err:#}"),
    )
}

pub(crate) fn dto<T: serde::de::DeserializeOwned>(v: impl serde::Serialize) -> anyhow::Result<T> {
    Ok(serde_json::from_value(serde_json::to_value(v)?)?)
}

pub(crate) fn parse_params(json: &str) -> anyhow::Result<AdjustParams> {
    if json.trim().is_empty() {
        Ok(AdjustParams::default())
    } else {
        Ok(serde_json::from_str(json)?)
    }
}

pub(crate) fn parse_curves(json: Option<&str>) -> anyhow::Result<CurveBank> {
    match json.filter(|s| !s.trim().is_empty()) {
        Some(s) => Ok(serde_json::from_str(s)?),
        None => Ok(Recipe::default().curves),
    }
}

pub(crate) fn legacy_recipe(
    params: &str,
    curves: Option<&str>,
    local: Option<&str>,
    profile: Option<PathBuf>,
) -> anyhow::Result<Recipe> {
    Ok(Recipe {
        params: parse_params(params)?,
        curves: parse_curves(curves)?,
        local_curves: local
            .filter(|s| !s.trim().is_empty())
            .map(serde_json::from_str)
            .transpose()?
            .unwrap_or_default(),
        dcp_profile_path: profile,
        ..Recipe::default()
    })
}

#[napi(object)]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendInfo {
    pub backend: String,
    pub device_name: String,
    pub worker_path: String,
    pub ptx_target: String,
}

#[napi(object)]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadedPhotoInfo {
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub camera: String,
    pub camera_make: String,
    pub camera_model: String,
    pub is_raw: bool,
    pub lens: String,
    pub iso: String,
    pub aperture: String,
    pub shutter: String,
    pub focal: String,
    pub exposure_bias: f64,
    pub as_shot_wb: Option<Vec<f64>>,
    /// Analysis restored from the persistent cache for this photo, if any.
    pub ai_analysis: Option<AiAnalysisSummary>,
}

#[napi(object)]
pub struct DcpProfileDto {
    pub id: String,
    pub name: String,
    pub camera_model: String,
    pub path: String,
    pub matched: bool,
    pub dual_illuminant: bool,
    pub has_hue_sat: bool,
    pub has_look_table: bool,
    pub has_tone_curve: bool,
}

#[napi(object)]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AiAnalysisSummary {
    pub source_width: u32,
    pub source_height: u32,
    pub proxy_width: u32,
    pub proxy_height: u32,
    pub faces_count: u32,
    pub poses_count: u32,
    pub has_masks: bool,
    /// True when no model ran: the result came from the persistent cache.
    pub from_cache: bool,
    pub has_retouch_patches: bool,
    pub warnings: Vec<String>,
}

#[napi(object)]
pub struct RenderOutput {
    pub width: u32,
    pub height: u32,
    pub rgba: Buffer,
    pub gpu_ms: f64,
    pub row_stride: u32,
    pub pixel_format: String,
    pub color_space: String,
    pub alpha_mode: String,
    pub hist_r: Vec<u32>,
    pub hist_g: Vec<u32>,
    pub hist_b: Vec<u32>,
    pub hist_luma: Vec<u32>,
}

#[napi(object)]
pub struct RegionOutput {
    pub origin_x: u32,
    pub origin_y: u32,
    pub width: u32,
    pub height: u32,
    pub full_width: u32,
    pub full_height: u32,
    pub rgba: Buffer,
    pub gpu_ms: f64,
}

#[napi(object)]
pub struct OverlayOutput {
    pub width: u32,
    pub height: u32,
    pub rgba: Buffer,
}

#[napi(object)]
pub struct WarpGridOutput {
    pub width: u32,
    pub height: u32,
    pub data: Buffer,
}

#[napi(object)]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HdrColorMetadata {
    pub primaries: Vec<Vec<f64>>,
    pub white_xy: Vec<f64>,
    pub reference_white_nits: f64,
    pub peak_linear: f64,
    pub transfer: String,
}

#[napi(object)]
#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ExportResult {
    pub out_path: String,
    pub width: u32,
    pub height: u32,
    pub ms: f64,
    pub bytes_written: f64,
    pub hdr_color_metadata: Option<HdrColorMetadata>,
}

#[napi(object)]
pub struct ProjectSummaryDto {
    pub path: String,
    pub name: String,
    pub photo_count: u32,
    pub cover_path: Option<String>,
}

#[napi(object)]
pub struct PresetDto {
    pub path: String,
    pub name: String,
    pub params_json: String,
    pub curves_json: String,
}

pub(crate) fn render_output(f: pm_sdk::RenderedFrame) -> RenderOutput {
    RenderOutput {
        width: f.width,
        height: f.height,
        rgba: Buffer::from(f.rgba),
        gpu_ms: f.gpu_ms,
        row_stride: f.width.saturating_mul(4),
        pixel_format: "rgba8".into(),
        color_space: "srgb".into(),
        alpha_mode: "straight".into(),
        hist_r: f.histogram_r,
        hist_g: f.histogram_g,
        hist_b: f.histogram_b,
        hist_luma: f.histogram_luma,
    }
}

pub(crate) fn region_output(f: pm_sdk::RegionFrame) -> RegionOutput {
    RegionOutput {
        origin_x: f.origin_x,
        origin_y: f.origin_y,
        width: f.width,
        height: f.height,
        full_width: f.full_width,
        full_height: f.full_height,
        rgba: Buffer::from(f.rgba),
        gpu_ms: f.gpu_ms,
    }
}

pub(crate) fn overlay_output(f: pm_sdk::OverlayFrame) -> OverlayOutput {
    OverlayOutput {
        width: f.width,
        height: f.height,
        rgba: Buffer::from(f.rgba),
    }
}

pub(crate) fn warp_grid_output((width, height, floats): (u32, u32, Vec<f32>)) -> WarpGridOutput {
    let mut bytes = Vec::with_capacity(floats.len() * 4);
    for v in floats {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    WarpGridOutput {
        width,
        height,
        data: Buffer::from(bytes),
    }
}
