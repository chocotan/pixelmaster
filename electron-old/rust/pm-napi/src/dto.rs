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
    pub raw_denoise_ready: bool,
    pub raw_denoise_unavailable_reason: Option<String>,
    pub source_sha256: Option<String>,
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
    pub timings: serde_json::Value,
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
    pub body_support: Option<BodySupportReport>,
    pub timings: serde_json::Value,
    pub origin_x: u32,
    pub origin_y: u32,
    pub width: u32,
    pub height: u32,
    pub pixel_width: u32,
    pub pixel_height: u32,
    pub full_width: u32,
    pub full_height: u32,
    pub rgba: Buffer,
    pub gpu_ms: f64,
}

#[napi(object)]
pub struct GlobalHistogramDto {
    pub hist_r: Vec<u32>,
    pub hist_g: Vec<u32>,
    pub hist_b: Vec<u32>,
    pub hist_luma: Vec<u32>,
    pub gpu_ms: f64,
    pub timings: serde_json::Value,
}

#[napi(object)]
pub struct OverlayOutput {
    pub width: u32,
    pub height: u32,
    pub rgba: Buffer,
}

#[napi(object)]
pub struct BodyFeatureSupport {
    pub feature_key: String,
    pub status: String,
    pub applied: bool,
    pub reason: String,
    pub requested_value: f64,
}

#[napi(object)]
pub struct BodySupportReport {
    pub features: Vec<BodyFeatureSupport>,
}

impl From<pm_sdk::BodySupportReport> for BodySupportReport {
    fn from(report: pm_sdk::BodySupportReport) -> Self {
        Self {
            features: report.features.into_iter().map(|feature| BodyFeatureSupport {
                feature_key: feature.feature_key.to_owned(),
                status: match feature.status {
                    pm_sdk::BodySupportStatus::Inactive => "inactive",
                    pm_sdk::BodySupportStatus::Applied => "applied",
                    pm_sdk::BodySupportStatus::NotApplicable => "notApplicable",
                }.to_owned(),
                applied: feature.applied,
                reason: feature.reason,
                requested_value: f64::from(feature.raw_value),
            }).collect(),
        }
    }
}

impl From<pm_render_contract::BodySupportReport> for BodySupportReport {
    fn from(report: pm_render_contract::BodySupportReport) -> Self {
        Self {
            features: report.features.into_iter().map(|feature| BodyFeatureSupport {
                feature_key: feature.feature_key,
                status: match feature.status {
                    pm_render_contract::BodySupportStatus::Inactive => "inactive",
                    pm_render_contract::BodySupportStatus::Applied => "applied",
                    pm_render_contract::BodySupportStatus::NotApplicable => "notApplicable",
                }.to_owned(),
                applied: feature.applied,
                reason: feature.reason,
                requested_value: f64::from(feature.requested_value),
            }).collect(),
        }
    }
}

#[napi(object)]
pub struct WarpGridOutput {
    pub width: u32,
    pub height: u32,
    pub data: Buffer,
    pub body_support: Option<BodySupportReport>,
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
        timings: serde_json::to_value(f.timings).expect("finite render timings"),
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
        body_support: None,
        timings: serde_json::to_value(f.timings).expect("finite render timings"),
        origin_x: f.origin_x,
        origin_y: f.origin_y,
        width: f.width,
        height: f.height,
        pixel_width: f.pixel_width.max(1),
        pixel_height: f.pixel_height.max(1),
        full_width: f.full_width,
        full_height: f.full_height,
        rgba: Buffer::from(f.rgba),
        gpu_ms: f.gpu_ms,
    }
}

fn viewport_render_timings(
    vp: &pm_render_contract::ViewportResult,
    legacy: &pm_sdk::RenderStageTimings,
) -> serde_json::Value {
    let mut timings = serde_json::to_value(&vp.timings).unwrap_or(serde_json::Value::Null);
    if let serde_json::Value::Object(ref mut obj) = timings {
        obj.insert("cacheStatus".into(), serde_json::Value::String(legacy.cache_status.clone()));
        obj.insert("provider".into(), serde_json::to_value(&legacy.provider).unwrap_or(serde_json::Value::Null));
        obj.insert("deviceName".into(), serde_json::to_value(&legacy.device_name).unwrap_or(serde_json::Value::Null));
        obj.insert("backendWallMs".into(), serde_json::json!(legacy.backend_wall_ms));
        obj.insert("cpuComposeMs".into(), serde_json::json!(vp.timings.l2_compose_ms));
        obj.insert("ortMs".into(), serde_json::json!(vp.timings.ort_run_ms));
        obj.insert(
            "executionContract".into(),
            serde_json::to_value(&vp.execution_contract).unwrap_or(serde_json::Value::Null),
        );
    }
    timings
}

pub(crate) fn viewport_region_output(
    vp: pm_render_contract::ViewportResult,
    legacy: &pm_sdk::RenderStageTimings,
) -> RegionOutput {
    let timings = viewport_render_timings(&vp, legacy);
    RegionOutput {
        body_support: vp.body_support.map(Into::into),
        timings,
        origin_x: vp.render_rect.x,
        origin_y: vp.render_rect.y,
        width: vp.render_rect.width,
        height: vp.render_rect.height,
        pixel_width: vp.width.max(1),
        pixel_height: vp.height.max(1),
        full_width: vp.canvas_size.width,
        full_height: vp.canvas_size.height,
        rgba: Buffer::from(vp.pixels),
        gpu_ms: vp.timings.wgpu_ms,
    }
}

#[cfg(test)]
#[path = "dto_raw_timing_tests.rs"]
mod raw_timing_tests;

pub(crate) fn global_histogram_dto(h: pm_render_contract::GlobalHistogramResult) -> GlobalHistogramDto {
    GlobalHistogramDto {
        hist_r: h.bins_r,
        hist_g: h.bins_g,
        hist_b: h.bins_b,
        hist_luma: h.bins_luma,
        gpu_ms: h.histogram_ms,
        timings: serde_json::json!({
            "sourceDigest": h.source_digest,
            "recipeDigest": h.recipe_digest,
            "geometryDigest": h.geometry_digest,
            "mipLevel": h.mip_level,
            "sampleWidth": h.sample_width,
            "sampleHeight": h.sample_height,
            "histogramMs": h.histogram_ms,
        }),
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
        body_support: None,
    }
}
