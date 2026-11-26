#![allow(clippy::too_many_arguments)]

mod masks;

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Context};
use napi::bindgen_prelude::*;
use napi_derive::napi;
use pm_ai::analyzer::{NativePhotoAnalyzer, PhotoAnalysis};
use pm_engine::crop::CropSettings;
use pm_engine::point_color::PointColor;
use pm_engine::presets::{self, EditPreset};
use pm_engine::project::{
    list_projects, remove_project, rename_project, CurveBank, PhotoEntry, Project,
};
use pm_engine::{
    auto_geometry, decode_file, encode_jpeg_turbo, thumbnail, AdjustParams, ProductHalideEngine,
};

fn napi_err<E: std::fmt::Display>(err: E) -> Error {
    Error::from_reason(err.to_string())
}

fn candidate_worker_paths() -> Vec<PathBuf> {
    let mut paths = Vec::new();
    if let Ok(explicit) = std::env::var("PM_HALIDE_WORKER") {
        if !explicit.is_empty() {
            paths.push(PathBuf::from(explicit));
            return paths;
        }
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    let mut bases = vec![cwd.clone()];
    if let Some(parent) = cwd.parent() {
        bases.push(parent.to_path_buf());
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            bases.push(dir.to_path_buf());
            if let Some(parent) = dir.parent() {
                bases.push(parent.to_path_buf());
            }
        }
    }
    for base in bases {
        for ver in ["backend-workers-v49", "halide-workers"] {
            let dir = base.join("build").join(ver);
            for bin in [
                "pm-halide-worker-cuda",
                "pm-halide-worker-opencl",
                "pm-halide-worker-cpu",
            ] {
                paths.push(dir.join(bin));
            }
            let direct = base.join(ver);
            for bin in [
                "pm-halide-worker-cuda",
                "pm-halide-worker-opencl",
                "pm-halide-worker-cpu",
            ] {
                paths.push(direct.join(bin));
            }
        }
        paths.push(
            base.join("build")
                .join("dev")
                .join("halide-cuda-pixcake")
                .join("pm-halide-worker-cuda-dev"),
        );
    }
    paths
}

fn spawn_best_worker() -> anyhow::Result<(ProductHalideEngine, String)> {
    let mut errors = Vec::new();
    for path in candidate_worker_paths() {
        if !path.is_file() {
            continue;
        }
        match ProductHalideEngine::spawn(&path) {
            Ok(engine) => return Ok((engine, path.display().to_string())),
            Err(err) => errors.push(format!("{}: {err:#}", path.display())),
        }
    }
    match ProductHalideEngine::resolve_worker() {
        Ok(resolved) => {
            let path = resolved.path.display().to_string();
            let engine = ProductHalideEngine::spawn_resolved(resolved)?;
            Ok((engine, path))
        }
        Err(err) => Err(anyhow!(
            "no usable Halide worker ({}); fallback error: {err:#}",
            errors.join("; ")
        )),
    }
}

fn models_directory() -> PathBuf {
    if let Ok(path) = std::env::var("PM_MODELS") {
        if !path.is_empty() {
            return PathBuf::from(path);
        }
    }
    let cwd = std::env::current_dir().unwrap_or_default();
    for base in [
        Some(cwd.as_path()),
        cwd.parent(),
        std::env::current_exe().ok().as_deref().and_then(Path::parent),
    ]
    .into_iter()
    .flatten()
    {
        let cand = base.join("models");
        if cand.join("scrfd_2.5g_bnkps.onnx").is_file() {
            return cand;
        }
    }
    cwd.join("models")
}

#[napi(object)]
pub struct BackendInfo {
    pub backend: String,
    pub device_name: String,
    pub worker_path: String,
    pub ptx_target: String,
}

#[napi(object)]
pub struct LoadedPhotoInfo {
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub camera: String,
    pub lens: String,
    pub iso: String,
    pub aperture: String,
    pub shutter: String,
    pub focal: String,
    pub exposure_bias: f64,
    pub as_shot_wb: Option<Vec<f64>>,
}

#[napi(object)]
pub struct AiAnalysisSummary {
    pub source_width: u32,
    pub source_height: u32,
    pub proxy_width: u32,
    pub proxy_height: u32,
    pub faces_count: u32,
    pub poses_count: u32,
    pub has_masks: bool,
    pub warnings: Vec<String>,
}

#[napi(object)]
pub struct RenderOutput {
    pub width: u32,
    pub height: u32,
    pub rgba: Buffer,
    pub gpu_ms: f64,
    pub hist_r: Vec<u32>,
    pub hist_g: Vec<u32>,
    pub hist_b: Vec<u32>,
    pub hist_luma: Vec<u32>,
}

#[napi(object)]
pub struct OverlayOutput {
    pub width: u32,
    pub height: u32,
    pub rgba: Buffer,
}

#[napi(object)]
pub struct ExportResult {
    pub out_path: String,
    pub width: u32,
    pub height: u32,
    pub ms: f64,
    pub bytes_written: u32,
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

struct SessionState {
    engine: Option<ProductHalideEngine>,
    worker_path: String,
    current_path: Option<PathBuf>,
    current_decoded: Option<Arc<pm_engine::DecodedImage>>,
    analysis: Option<Arc<PhotoAnalysis>>,
    last_active_face: f32,
    last_geometry_sig: Vec<f32>,
    last_curves_sig: String,
}

impl SessionState {
    fn new() -> Self {
        Self {
            engine: None,
            worker_path: String::new(),
            current_path: None,
            current_decoded: None,
            analysis: None,
            last_active_face: -2.0,
            last_geometry_sig: Vec::new(),
            last_curves_sig: String::new(),
        }
    }

    fn ensure_engine(&mut self) -> anyhow::Result<&ProductHalideEngine> {
        if self.engine.is_none() {
            let (engine, path) = spawn_best_worker()?;
            self.engine = Some(engine);
            self.worker_path = path;
        }
        self.engine
            .as_ref()
            .ok_or_else(|| anyhow!("Halide engine missing"))
    }
}

fn parse_params(params_json: &str) -> anyhow::Result<AdjustParams> {
    if params_json.trim().is_empty() {
        return Ok(AdjustParams::default());
    }
    serde_json::from_str(params_json).context("parse AdjustParams JSON")
}

fn parse_curves(curves_json: Option<&str>) -> anyhow::Result<CurveBank> {
    let Some(raw) = curves_json else {
        return Ok(std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]));
    };
    if raw.trim().is_empty() {
        return Ok(std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]));
    }
    serde_json::from_str(raw).context("parse CurveBank JSON")
}

fn geometry_sig(params: &AdjustParams) -> Vec<f32> {
    vec![
        params.active_face,
        params.face_slim,
        params.face_small,
        params.v_face,
        params.chin_len,
        params.chin_sharp,
        params.eye_size,
        params.eye_dist,
        params.nose_size,
        params.mouth_size,
        params.mouth_width,
        params.body_slim,
    ]
}

fn apply_curves_if_changed(
    state: &mut SessionState,
    curves: &CurveBank,
    local_curves: &HashMap<u8, CurveBank>,
) -> anyhow::Result<()> {
    let sig = serde_json::to_string(&(curves, local_curves))?;
    if sig == state.last_curves_sig {
        return Ok(());
    }
    let engine = state
        .engine
        .as_ref()
        .ok_or_else(|| anyhow!("Halide engine missing"))?;
    for (channel, points) in curves.iter().enumerate() {
        engine.set_curve_points(channel as u8, points)?;
    }
    for (record, bank) in local_curves {
        for (channel, points) in bank.iter().enumerate() {
            engine.set_local_curve_points(*record, channel as u8, points)?;
        }
    }
    state.last_curves_sig = sig;
    Ok(())
}

fn upload_analysis_to_engine(
    engine: &ProductHalideEngine,
    analysis: &PhotoAnalysis,
    active_face: f32,
) -> anyhow::Result<()> {
    if let (Some(bank), w, h) = (
        analysis.local_tone_bank.as_deref(),
        analysis.proxy_width,
        analysis.proxy_height,
    ) {
        if w > 0 && h > 0 {
            engine.set_local_mask_bank(w, h, 68, bank)?;
        }
    }
    if let Some((w, h, rgba)) = masks::build_portrait_mask_rgba(analysis, active_face) {
        engine.set_face_mask_rgba(w, h, &rgba)?;
    }
    if !analysis.retouch_patches.is_empty() {
        let patches: Vec<_> = analysis
            .retouch_patches
            .iter()
            .map(|patch| (patch.source_rect, patch.rgba.as_slice()))
            .collect();
        engine.replace_automatic_inpaint_patches(&patches)?;
    }
    Ok(())
}

#[napi]
pub struct PixelMasterBridge {
    state: Arc<Mutex<SessionState>>,
}

#[napi]
impl PixelMasterBridge {
    #[napi(constructor)]
    pub fn new() -> Result<Self> {
        Ok(Self {
            state: Arc::new(Mutex::new(SessionState::new())),
        })
    }

    #[napi]
    pub async fn probe_backend(&self) -> Result<BackendInfo> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<BackendInfo> {
            let mut guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
            let path = {
                let engine = guard.ensure_engine()?;
                let id = engine.backend_identity().clone();
                (id, guard.worker_path.clone())
            };
            let (id, worker_path) = path;
            Ok(BackendInfo {
                backend: id.backend,
                device_name: id.name,
                worker_path,
                ptx_target: id.ptx_target,
            })
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)
    }

    #[napi]
    pub async fn load_photo(&self, path: String) -> Result<LoadedPhotoInfo> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<LoadedPhotoInfo> {
            let path_buf = PathBuf::from(&path);
            let decoded = Arc::new(decode_file(&path_buf)?);
            let info = LoadedPhotoInfo {
                path,
                width: decoded.width,
                height: decoded.height,
                format: decoded.format.clone(),
                camera: decoded.exif.camera.clone(),
                lens: decoded.exif.lens.clone(),
                iso: decoded.exif.iso.clone(),
                aperture: decoded.exif.aperture.clone(),
                shutter: decoded.exif.shutter.clone(),
                focal: decoded.exif.focal.clone(),
                exposure_bias: decoded.exif.exposure_bias as f64,
                as_shot_wb: decoded
                    .as_shot_wb
                    .map(|wb| vec![wb.kelvin as f64, wb.tint as f64]),
            };
            let mut guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
            {
                let engine = guard.ensure_engine()?;
                engine.load_source(&decoded)?;
            }
            guard.current_path = Some(path_buf);
            guard.current_decoded = Some(decoded);
            guard.analysis = None;
            guard.last_active_face = -2.0;
            guard.last_geometry_sig.clear();
            guard.last_curves_sig.clear();
            Ok(info)
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)
    }

    #[napi]
    pub async fn analyze_current_photo(&self) -> Result<AiAnalysisSummary> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<AiAnalysisSummary> {
            let (decoded, expected_path) = {
                let guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
                let decoded = guard
                    .current_decoded
                    .clone()
                    .ok_or_else(|| anyhow!("no photo loaded"))?;
                let path = guard.current_path.clone();
                (decoded, path)
            };
            let models_dir = models_directory();
            let analysis = Arc::new({
                let mut analyzer = NativePhotoAnalyzer::new(models_dir);
                analyzer.analyze(&decoded)?
            });
            let mut guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
            if guard.current_path != expected_path {
                return Err(anyhow!("photo changed while analysis was running"));
            }
            if let Some(engine) = guard.engine.as_ref() {
                upload_analysis_to_engine(engine, &analysis, -1.0)?;
                guard.last_active_face = -1.0;
            }
            let summary = AiAnalysisSummary {
                source_width: analysis.source_width,
                source_height: analysis.source_height,
                proxy_width: analysis.proxy_width,
                proxy_height: analysis.proxy_height,
                faces_count: analysis.context.faces.len() as u32,
                poses_count: analysis.context.poses.len() as u32,
                has_masks: analysis.local_tone_bank.is_some()
                    || analysis.face_mask_rgba.is_some(),
                warnings: Vec::new(),
            };
            guard.analysis = Some(analysis);
            Ok(summary)
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)
    }

    #[napi]
    pub async fn render_preview(
        &self,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        max_width: u32,
        max_height: u32,
        neutral_compare: Option<bool>,
    ) -> Result<RenderOutput> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<RenderOutput> {
            let mut params = parse_params(&params_json)?;
            let curves = parse_curves(curves_json.as_deref())?;
            let local_curves: HashMap<u8, CurveBank> = match local_curves_json {
                Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw)?,
                _ => HashMap::new(),
            };
            let compare_before = neutral_compare.unwrap_or(false);
            let mut guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
            let active_curves = if compare_before {
                std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)])
            } else {
                curves
            };
            let active_local = if compare_before {
                HashMap::new()
            } else {
                local_curves
            };
            apply_curves_if_changed(&mut guard, &active_curves, &active_local)?;

            if compare_before {
                params = AdjustParams {
                    crop: params.crop,
                    rotate: params.rotate,
                    zoom: params.zoom,
                    ..AdjustParams::default()
                };
            }

            if let Some(analysis) = guard.analysis.clone() {
                let active_face_changed = (params.active_face - guard.last_active_face).abs() > 0.1;
                let gsig = geometry_sig(&params);
                let geo_changed = gsig != guard.last_geometry_sig;
                {
                    let engine = guard
                        .engine
                        .as_ref()
                        .ok_or_else(|| anyhow!("Halide engine missing"))?;
                    if active_face_changed {
                        if let Some((w, h, rgba)) =
                            masks::build_portrait_mask_rgba(&analysis, params.active_face)
                        {
                            engine.set_face_mask_rgba(w, h, &rgba)?;
                        }
                    }
                    if geo_changed {
                        masks::upload_geometry_anchors(engine, &analysis, &params)?;
                    }
                }
                if active_face_changed {
                    guard.last_active_face = params.active_face;
                }
                if geo_changed {
                    guard.last_geometry_sig = gsig;
                }
            }

            let engine = guard
                .engine
                .as_ref()
                .ok_or_else(|| anyhow!("Halide engine missing"))?;
            let (out_w, out_h) = engine
                .output_size(&params)
                .unwrap_or((max_width.max(1), max_height.max(1)));
            let full_res = (max_width == 0 && max_height == 0)
                || (max_width >= out_w && max_height >= out_h);
            let frame = if full_res {
                let exceeds_preview = out_w > pm_render_contract::MAX_PREVIEW_WIDTH
                    || out_h > pm_render_contract::MAX_PREVIEW_HEIGHT
                    || u64::from(out_w) * u64::from(out_h) > pm_render_contract::MAX_PREVIEW_PIXELS;
                if exceeds_preview {
                    engine.export_rgba(&params)?
                } else {
                    engine.render_rgba(out_w, out_h, &params)?
                }
            } else {
                let cap_w = if max_width == 0 {
                    pm_render_contract::MAX_PREVIEW_WIDTH
                } else {
                    max_width.min(pm_render_contract::MAX_PREVIEW_WIDTH)
                };
                let cap_h = if max_height == 0 {
                    pm_render_contract::MAX_PREVIEW_HEIGHT
                } else {
                    max_height.min(pm_render_contract::MAX_PREVIEW_HEIGHT)
                };
                let mut scale = (cap_w as f64 / out_w.max(1) as f64)
                    .min(cap_h as f64 / out_h.max(1) as f64)
                    .min(1.0);
                let est_pixels = (out_w as f64 * scale) * (out_h as f64 * scale);
                if est_pixels > pm_render_contract::MAX_PREVIEW_PIXELS as f64 {
                    scale *= (pm_render_contract::MAX_PREVIEW_PIXELS as f64 / est_pixels).sqrt()
                        * 0.999;
                }
                let target_w = ((out_w as f64 * scale).floor() as u32)
                    .clamp(1, pm_render_contract::MAX_PREVIEW_WIDTH);
                let target_h = ((out_h as f64 * scale).floor() as u32)
                    .clamp(1, pm_render_contract::MAX_PREVIEW_HEIGHT);
                engine.render_rgba(target_w, target_h, &params)?
            };
            let (hist_r, hist_g, hist_b, hist_luma) =
                masks::histogram_rgba_bins(&frame.rgba, frame.width, frame.height);
            Ok(RenderOutput {
                width: frame.width,
                height: frame.height,
                rgba: Buffer::from(frame.rgba),
                gpu_ms: frame.gpu_ms,
                hist_r,
                hist_g,
                hist_b,
                hist_luma,
            })
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)
    }

    #[napi]
    pub async fn get_local_overlay(
        &self,
        mask: u32,
        semantic: u32,
    ) -> Result<Option<OverlayOutput>> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<Option<OverlayOutput>> {
            let guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
            let Some(analysis) = guard.analysis.as_ref() else {
                return Ok(None);
            };
            Ok(
                masks::build_local_overlay_rgba(analysis, mask as u8, semantic as u8).map(
                    |(width, height, rgba)| OverlayOutput {
                        width,
                        height,
                        rgba: Buffer::from(rgba),
                    },
                ),
            )
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)
    }

    #[napi]
    pub async fn apply_custom_masks(&self, document_json: String, crop_json: Option<String>) -> Result<bool> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<bool> {
            let doc: pm_render_contract::CustomMaskDocument = serde_json::from_str(&document_json)?;
            doc.validate()?;
            let crop: Option<CropSettings> = match crop_json {
                Some(raw) if !raw.trim().is_empty() => Some(serde_json::from_str(&raw)?),
                _ => None,
            };
            let guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
            let engine = guard
                .engine
                .as_ref()
                .ok_or_else(|| anyhow!("Halide engine missing"))?;
            engine.set_custom_mask_document_for_crop(doc, None, crop)?;
            Ok(true)
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)
    }

    #[napi]
    pub async fn apply_remove_operation(&self, operation_json: String) -> Result<u32> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<u32> {
            let op: pm_render_contract::RemoveOperation = serde_json::from_str(&operation_json)?;
            let guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
            let engine = guard
                .engine
                .as_ref()
                .ok_or_else(|| anyhow!("Halide engine missing"))?;
            let rev = engine.apply_remove_operation(&op)?;
            Ok(rev as u32)
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)
    }

    #[napi]
    pub async fn auto_straighten(&self, params_json: String) -> Result<f64> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<f64> {
            let params = parse_params(&params_json)?;
            let guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
            let engine = guard
                .engine
                .as_ref()
                .ok_or_else(|| anyhow!("Halide engine missing"))?;
            let frame = engine.render_rgba(512, 512, &params)?;
            auto_geometry::straighten_angle(&frame.rgba, frame.width, frame.height)
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)
    }

    #[napi]
    pub async fn pick_point_color(
        &self,
        nx: f64,
        ny: f64,
        params_json: String,
    ) -> Result<Vec<f64>> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<f64>> {
            let params = parse_params(&params_json)?;
            let guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
            let engine = guard
                .engine
                .as_ref()
                .ok_or_else(|| anyhow!("Halide engine missing"))?;
            let frame = engine.render_rgba(512, 512, &params)?;
            let px = ((nx.clamp(0.0, 1.0) * (frame.width.saturating_sub(1)) as f64).round())
                as usize;
            let py = ((ny.clamp(0.0, 1.0) * (frame.height.saturating_sub(1)) as f64).round())
                as usize;
            let off = (py * frame.width as usize + px) * 4;
            let r = frame.rgba.get(off).copied().unwrap_or(0) as f32 / 255.0;
            let g = frame.rgba.get(off + 1).copied().unwrap_or(0) as f32 / 255.0;
            let b = frame.rgba.get(off + 2).copied().unwrap_or(0) as f32 / 255.0;
            let pc = PointColor::from_encoded([r, g, b]);
            Ok(vec![
                pc.hue as f64,
                pc.chroma as f64,
                pc.lum as f64,
                r as f64,
                g as f64,
                b as f64,
            ])
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)
    }

    #[napi]
    pub async fn export_photo(
        &self,
        out_path: String,
        params_json: String,
        curves_json: Option<String>,
        local_curves_json: Option<String>,
        format: String,
        quality: u32,
    ) -> Result<ExportResult> {
        let state = self.state.clone();
        tokio::task::spawn_blocking(move || -> anyhow::Result<ExportResult> {
            let t0 = std::time::Instant::now();
            let params = parse_params(&params_json)?;
            let curves = parse_curves(curves_json.as_deref())?;
            let local_curves: HashMap<u8, CurveBank> = match local_curves_json {
                Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw)?,
                _ => HashMap::new(),
            };
            let mut guard = state.lock().map_err(|_| anyhow!("session poisoned"))?;
            apply_curves_if_changed(&mut guard, &curves, &local_curves)?;
            if let Some(analysis) = guard.analysis.clone() {
                let engine = guard
                    .engine
                    .as_ref()
                    .ok_or_else(|| anyhow!("Halide engine missing"))?;
                masks::upload_geometry_anchors(engine, &analysis, &params)?;
            }
            let engine = guard
                .engine
                .as_ref()
                .ok_or_else(|| anyhow!("Halide engine missing"))?;
            let out = PathBuf::from(&out_path);
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            let frame = engine.export_rgba(&params)?;
            let bytes_written = match format.to_ascii_lowercase().as_str() {
                "jpg" | "jpeg" => {
                    let q = (quality.clamp(1, 100)) as i32;
                    let (bytes, _) = encode_jpeg_turbo(&frame, q)?;
                    fs::write(&out, &bytes)?;
                    bytes.len() as u32
                }
                "png" | "tiff" | "tif" => {
                    image::save_buffer(
                        &out,
                        &frame.rgba,
                        frame.width,
                        frame.height,
                        image::ColorType::Rgba8,
                    )?;
                    fs::metadata(&out)?.len() as u32
                }
                other => {
                    return Err(anyhow!("unsupported export format: {other}"));
                }
            };
            Ok(ExportResult {
                out_path,
                width: frame.width,
                height: frame.height,
                ms: t0.elapsed().as_secs_f64() * 1000.0,
                bytes_written,
            })
        })
        .await
        .map_err(napi_err)?
        .map_err(napi_err)
    }
}

#[napi]
pub fn default_adjust_params_json() -> Result<String> {
    serde_json::to_string(&AdjustParams::default()).map_err(napi_err)
}

#[napi]
pub fn read_thumbnail_jpeg(path: String, max_edge: u32) -> Result<Buffer> {
    let bytes = thumbnail(Path::new(&path), max_edge.max(64)).map_err(napi_err)?;
    Ok(Buffer::from(bytes))
}

#[napi]
pub fn list_projects_summary() -> Result<Vec<ProjectSummaryDto>> {
    let items = list_projects().map_err(napi_err)?;
    Ok(items
        .into_iter()
        .map(|p| ProjectSummaryDto {
            path: p.path.display().to_string(),
            name: p.name,
            photo_count: p.photo_count as u32,
            cover_path: p.cover_path.map(|c| c.display().to_string()),
        })
        .collect())
}

#[napi]
pub fn create_project_file(name: String) -> Result<String> {
    let project = Project::create(&name).map_err(napi_err)?;
    let path = project
        .path
        .as_ref()
        .ok_or_else(|| napi_err("created project has no path"))?;
    Ok(path.display().to_string())
}

#[napi]
pub fn load_project_json(path: String) -> Result<String> {
    let project = Project::load(Path::new(&path)).map_err(napi_err)?;
    serde_json::to_string(&project).map_err(napi_err)
}

#[napi]
pub fn save_project_json(path: String, project_json: String) -> Result<bool> {
    let mut project: Project = serde_json::from_str(&project_json).map_err(napi_err)?;
    project.path = Some(PathBuf::from(path));
    project.save().map_err(napi_err)?;
    Ok(true)
}

#[napi]
pub fn append_photos_to_project(path: String, photo_paths: Vec<String>) -> Result<String> {
    let mut project = Project::load(Path::new(&path)).map_err(napi_err)?;
    project.append_photos(photo_paths.into_iter().map(PathBuf::from));
    project.save().map_err(napi_err)?;
    serde_json::to_string(&project).map_err(napi_err)
}

#[napi]
pub fn rename_project_file(path: String, new_name: String) -> Result<String> {
    let updated = rename_project(Path::new(&path), &new_name).map_err(napi_err)?;
    Ok(updated.display().to_string())
}

#[napi]
pub fn delete_project_file(path: String) -> Result<bool> {
    remove_project(Path::new(&path)).map_err(napi_err)?;
    Ok(true)
}

#[napi]
pub fn default_photo_entry_json(path: String) -> Result<String> {
    serde_json::to_string(&PhotoEntry::new(PathBuf::from(path))).map_err(napi_err)
}

#[napi]
pub fn list_presets_all() -> Result<Vec<PresetDto>> {
    let items = presets::list().map_err(napi_err)?;
    Ok(items
        .into_iter()
        .map(|(path, preset)| {
            let params_json = serde_json::to_string(&preset.adjustments).unwrap_or_default();
            let curves_json = serde_json::to_string(&preset.curves).unwrap_or_default();
            PresetDto {
                path: path.display().to_string(),
                name: preset.name,
                params_json,
                curves_json,
            }
        })
        .collect())
}

#[napi]
pub fn save_preset_file(
    name: String,
    params_json: String,
    curves_json: Option<String>,
) -> Result<PresetDto> {
    let params = parse_params(&params_json).map_err(napi_err)?;
    let curves = parse_curves(curves_json.as_deref()).map_err(napi_err)?;
    let preset = EditPreset::capture(name.clone(), params, curves).map_err(napi_err)?;
    let safe_name: String = name
        .trim()
        .chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
            other => other,
        })
        .collect();
    let dir = presets::directory();
    fs::create_dir_all(&dir).map_err(napi_err)?;
    let path = dir.join(format!("{}.pmpreset", if safe_name.is_empty() { "preset" } else { &safe_name }));
    preset.save(&path).map_err(napi_err)?;
    Ok(PresetDto {
        path: path.display().to_string(),
        name: preset.name,
        params_json: serde_json::to_string(&preset.adjustments).map_err(napi_err)?,
        curves_json: serde_json::to_string(&preset.curves).map_err(napi_err)?,
    })
}

#[napi]
pub fn apply_preset_file(preset_path: String, current_params_json: String) -> Result<PresetDto> {
    let current = parse_params(&current_params_json).map_err(napi_err)?;
    let preset = EditPreset::load(Path::new(&preset_path)).map_err(napi_err)?;
    let (next_params, next_curves) = preset.apply(current).map_err(napi_err)?;
    Ok(PresetDto {
        path: preset_path,
        name: preset.name,
        params_json: serde_json::to_string(&next_params).map_err(napi_err)?,
        curves_json: serde_json::to_string(&next_curves).map_err(napi_err)?,
    })
}

#[napi]
pub fn delete_preset_file(preset_path: String) -> Result<bool> {
    fs::remove_file(Path::new(&preset_path)).map_err(napi_err)?;
    Ok(true)
}
