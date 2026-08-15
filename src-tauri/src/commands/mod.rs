use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, State};

use crate::core::analysis_scheduler::{AnalysisJob, AnalysisPriority, AnalysisSeed};
use crate::core::region_repository::{
    recompute_source_fingerprint, snapshot_source, LoadedRegionSnapshot, RegionLoadOutcome,
    RegionRepositoryCommit, SourceFingerprintRevisions,
};
#[cfg(test)]
use crate::core::regions::describe_regions;
use crate::core::regions::{
    describe_regions_with_context, identity_context_is_complete, identity_lineage_matches,
    overlay_region_identity, remove_dangling_parents, runtime_masks_for_context,
    validate_region_graph, validate_region_identity, validate_runtime_masks,
};
use crate::{
    AppState, EngineSourceIdentity, RuntimeInpaintAsset, RuntimeInpaintAssets, RuntimeMasks,
};

#[cfg(test)]
fn test_temp_dir(prefix: &str) -> tempfile::TempDir {
    let root = std::env::var_os("PM_BUILD_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&root).expect("create app-test temp root");
    tempfile::Builder::new()
        .prefix(prefix)
        .tempdir_in(root)
        .expect("create app-test temp directory")
}

pub type RenderRequest = pm_engine::AdjustParams;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PhotoMeta {
    pub index: usize,
    pub path: String,
    pub name: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceInfo {
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub exif: pm_engine::ExifInfo,
    pub as_shot_wb: Option<pm_engine::AsShotWb>,
    pub mip_levels: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RendererStatus {
    pub state: pm_engine::RendererState,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceRgbStatistics {
    pub rgb: [f32; 3],
    pub samples: u32,
}

impl RendererStatus {
    fn current(product: &pm_engine::ProductHalideEngine) -> Result<Self, String> {
        product
            .renderer_state()
            .map(|state| Self { state })
            .map_err(|error| format!("renderer state query failed: {error:#}"))
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SelectResult {
    pub index: usize,
    pub info: SourceInfo,
    pub params: pm_engine::AdjustParams,
    /// 0=master(RGB) 1=R 2=G 3=B
    pub curves: [Vec<(f32, f32)>; 4],
    /// Content identity of the exact source loaded into the Engine.
    pub source_key: String,
    pub region_revision: u64,
    /// Stable selection target, independent of the current detector order.
    pub active_instance_id: Option<pm_domain::InstanceId>,
    /// AI 分析结果（无模型时 None）
    pub ai: Option<pm_ai::AIContext>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SelectionFailureKind {
    SourceFile,
    RendererUnavailable,
    SelectionRuntime,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SelectionFailure {
    pub index: usize,
    pub kind: SelectionFailureKind,
    pub message: String,
}

#[derive(Debug, Serialize)]
#[serde(tag = "status", rename_all = "kebab-case")]
pub enum SelectPhotoOutcome {
    Selected { result: Box<SelectResult> },
    Failed { failure: SelectionFailure },
}

#[derive(Debug)]
struct SelectionError {
    kind: SelectionFailureKind,
    message: String,
}

impl SelectionError {
    fn source_file(message: impl Into<String>) -> Self {
        Self {
            kind: SelectionFailureKind::SourceFile,
            message: message.into(),
        }
    }
}

impl From<String> for SelectionError {
    fn from(message: String) -> Self {
        Self {
            kind: SelectionFailureKind::SelectionRuntime,
            message,
        }
    }
}

impl From<&str> for SelectionError {
    fn from(message: &str) -> Self {
        message.to_owned().into()
    }
}

fn classify_selection_failure(
    requested_index: usize,
    error: SelectionError,
    state: &AppState,
) -> SelectionFailure {
    let unavailable = state
        .product
        .renderer_state()
        .is_ok_and(|renderer| renderer == pm_engine::RendererState::Unavailable);
    let kind = if unavailable {
        SelectionFailureKind::RendererUnavailable
    } else {
        error.kind
    };
    let index = if unavailable {
        state
            .library
            .lock()
            .unwrap()
            .current
            .unwrap_or(requested_index)
    } else {
        requested_index
    };
    SelectionFailure {
        index,
        kind,
        message: error.message,
    }
}

fn renderer_accepts_photo_selection(state: &AppState) -> bool {
    match state.product.renderer_state() {
        Ok(pm_engine::RendererState::Ready) => true,
        Ok(pm_engine::RendererState::Starting) => state.product.source_identity().is_none(),
        _ => false,
    }
}

fn model_path(name: &str) -> Option<String> {
    let validate = |path: std::path::PathBuf| {
        if !path.exists() {
            return None;
        }
        if let Err(error) = pm_ai::model_manifest::verify_model_path(name, &path) {
            eprintln!("[model] 拒绝加载 {}: {error:#}", path.display());
            return None;
        }
        Some(path.to_string_lossy().into_owned())
    };

    if let Ok(directory) = std::env::var("PM_MODELS") {
        if let Some(path) = validate(std::path::Path::new(&directory).join(name)) {
            return Some(path);
        }
    }
    let exe = std::env::current_exe().ok()?.parent()?.to_path_buf();
    for candidate in [
        exe.join(format!("../../../models/{name}")),
        exe.join(format!("models/{name}")),
    ] {
        if let Some(path) = validate(candidate) {
            return Some(path);
        }
    }
    None
}

type SharedModel<T> = Arc<Mutex<Option<Arc<Mutex<T>>>>>;

#[derive(Clone)]
struct AnalysisResources {
    scrfd: SharedModel<pm_ai::scrfd::Scrfd>,
    landmark: SharedModel<pm_ai::landmark::Landmark106>,
    parser: SharedModel<pm_ai::parser::FaceParser>,
    body_parser: SharedModel<pm_ai::body_parser::BodyParser>,
    pose: SharedModel<pm_ai::pose::PoseEstimator>,
}

impl From<&AppState> for AnalysisResources {
    fn from(state: &AppState) -> Self {
        Self {
            scrfd: state.scrfd.clone(),
            landmark: state.landmark.clone(),
            parser: state.parser.clone(),
            body_parser: state.body_parser.clone(),
            pose: state.pose.clone(),
        }
    }
}

fn decoded_rgb_channel(decoded: &pm_engine::DecodedImage, x: u32, y: u32, channel: usize) -> f32 {
    let offset = (y as usize * decoded.width as usize + x as usize) * 8 + channel * 2;
    let mut value =
        half::f16::from_le_bytes([decoded.pixels_f16[offset], decoded.pixels_f16[offset + 1]])
            .to_f32()
            .clamp(0.0, 1.0);
    if decoded.is_linear() {
        value = pm_engine::linear_to_srgb(value);
    }
    value
}

/// Build a bounded immutable proxy directly from the already-decoded source. Aligning the first
/// and last sample centers covers the complete source extent instead of sampling each cell's
/// upper-left pixel.
fn analysis_proxy(decoded: &pm_engine::DecodedImage) -> anyhow::Result<image::RgbImage> {
    let (source_width, source_height) = (decoded.width, decoded.height);
    anyhow::ensure!(source_width > 0 && source_height > 0, "分析源图尺寸无效");
    let longest = source_width.max(source_height);
    let (width, height) = if longest <= 1024 {
        (source_width, source_height)
    } else {
        (
            ((source_width as u64 * 1024 + longest as u64 / 2) / longest as u64).max(1) as u32,
            ((source_height as u64 * 1024 + longest as u64 / 2) / longest as u64).max(1) as u32,
        )
    };
    let source_coordinate = |destination: u32, destination_len: u32, source_len: u32| {
        if destination_len <= 1 {
            (source_len.saturating_sub(1) as f32) * 0.5
        } else {
            destination as f32 * source_len.saturating_sub(1) as f32
                / destination_len.saturating_sub(1) as f32
        }
    };
    let mut rgb = image::RgbImage::new(width, height);
    for y in 0..height {
        let source_y = source_coordinate(y, height, source_height);
        let y0 = source_y.floor() as u32;
        let y1 = (y0 + 1).min(source_height - 1);
        let ty = source_y - y0 as f32;
        for x in 0..width {
            let source_x = source_coordinate(x, width, source_width);
            let x0 = source_x.floor() as u32;
            let x1 = (x0 + 1).min(source_width - 1);
            let tx = source_x - x0 as f32;
            let mut pixel = [0u8; 3];
            for (channel, output) in pixel.iter_mut().enumerate() {
                let top = decoded_rgb_channel(decoded, x0, y0, channel) * (1.0 - tx)
                    + decoded_rgb_channel(decoded, x1, y0, channel) * tx;
                let bottom = decoded_rgb_channel(decoded, x0, y1, channel) * (1.0 - tx)
                    + decoded_rgb_channel(decoded, x1, y1, channel) * tx;
                *output = ((top * (1.0 - ty) + bottom * ty) * 255.0).round() as u8;
            }
            rgb.put_pixel(x, y, image::Rgb(pixel));
        }
    }
    Ok(rgb)
}

#[derive(Debug, Clone, Copy)]
struct ProxyTransform {
    scale_x: f32,
    scale_y: f32,
    offset_x: f32,
    offset_y: f32,
}

impl ProxyTransform {
    fn new(source_width: u32, source_height: u32, proxy_width: u32, proxy_height: u32) -> Self {
        let axis = |source: u32, proxy: u32| {
            if proxy <= 1 {
                (0.0, source.saturating_sub(1) as f32 * 0.5)
            } else {
                (
                    source.saturating_sub(1) as f32 / proxy.saturating_sub(1) as f32,
                    0.0,
                )
            }
        };
        let (scale_x, offset_x) = axis(source_width, proxy_width);
        let (scale_y, offset_y) = axis(source_height, proxy_height);
        Self {
            scale_x,
            scale_y,
            offset_x,
            offset_y,
        }
    }

    fn source_x(self, value: f32) -> f32 {
        value * self.scale_x + self.offset_x
    }

    fn source_y(self, value: f32) -> f32 {
        value * self.scale_y + self.offset_y
    }

    fn proxy_x(self, value: f32) -> f32 {
        if self.scale_x > 0.0 {
            (value - self.offset_x) / self.scale_x
        } else {
            0.0
        }
    }

    fn proxy_y(self, value: f32) -> f32 {
        if self.scale_y > 0.0 {
            (value - self.offset_y) / self.scale_y
        } else {
            0.0
        }
    }

    fn face_to_source(self, face: &mut pm_ai::Face) {
        transform_bbox(&mut face.bbox, |x| self.source_x(x), |y| self.source_y(y));
        for point in &mut face.kps {
            point[0] = self.source_x(point[0]);
            point[1] = self.source_y(point[1]);
        }
        for point in &mut face.landmarks {
            point[0] = self.source_x(point[0]);
            point[1] = self.source_y(point[1]);
        }
        if let Some(regions) = face.regions.as_mut() {
            regions.eye_l[0] = self.source_x(regions.eye_l[0]);
            regions.eye_l[1] = self.source_y(regions.eye_l[1]);
            regions.eye_l[2] *= self.scale_x;
            regions.eye_r[0] = self.source_x(regions.eye_r[0]);
            regions.eye_r[1] = self.source_y(regions.eye_r[1]);
            regions.eye_r[2] *= self.scale_x;
            regions.mouth[0] = self.source_x(regions.mouth[0]);
            regions.mouth[1] = self.source_y(regions.mouth[1]);
            regions.mouth[2] *= self.scale_x;
            regions.mouth[3] *= self.scale_y;
        }
    }

    fn face_to_proxy(self, face: &mut pm_ai::Face) {
        transform_bbox(&mut face.bbox, |x| self.proxy_x(x), |y| self.proxy_y(y));
        for point in &mut face.kps {
            point[0] = self.proxy_x(point[0]);
            point[1] = self.proxy_y(point[1]);
        }
        for point in &mut face.landmarks {
            point[0] = self.proxy_x(point[0]);
            point[1] = self.proxy_y(point[1]);
        }
        if let Some(regions) = face.regions.as_mut() {
            regions.eye_l[0] = self.proxy_x(regions.eye_l[0]);
            regions.eye_l[1] = self.proxy_y(regions.eye_l[1]);
            regions.eye_l[2] = if self.scale_x > 0.0 {
                regions.eye_l[2] / self.scale_x
            } else {
                0.0
            };
            regions.eye_r[0] = self.proxy_x(regions.eye_r[0]);
            regions.eye_r[1] = self.proxy_y(regions.eye_r[1]);
            regions.eye_r[2] = if self.scale_x > 0.0 {
                regions.eye_r[2] / self.scale_x
            } else {
                0.0
            };
            regions.mouth[0] = self.proxy_x(regions.mouth[0]);
            regions.mouth[1] = self.proxy_y(regions.mouth[1]);
            regions.mouth[2] = if self.scale_x > 0.0 {
                regions.mouth[2] / self.scale_x
            } else {
                0.0
            };
            regions.mouth[3] = if self.scale_y > 0.0 {
                regions.mouth[3] / self.scale_y
            } else {
                0.0
            };
        }
    }

    fn pose_to_source(self, pose: &mut pm_ai::pose::PoseInstance) {
        transform_bbox(&mut pose.bbox, |x| self.source_x(x), |y| self.source_y(y));
        for point in &mut pose.keypoints {
            point[0] = self.source_x(point[0]);
            point[1] = self.source_y(point[1]);
        }
    }

    fn pose_to_proxy(self, pose: &mut pm_ai::pose::PoseInstance) {
        transform_bbox(&mut pose.bbox, |x| self.proxy_x(x), |y| self.proxy_y(y));
        for point in &mut pose.keypoints {
            point[0] = self.proxy_x(point[0]);
            point[1] = self.proxy_y(point[1]);
        }
    }
}

fn transform_bbox(
    bbox: &mut [f32; 4],
    transform_x: impl Fn(f32) -> f32,
    transform_y: impl Fn(f32) -> f32,
) {
    bbox[0] = transform_x(bbox[0]);
    bbox[1] = transform_y(bbox[1]);
    bbox[2] = transform_x(bbox[2]);
    bbox[3] = transform_y(bbox[3]);
}

fn get_scrfd(resources: &AnalysisResources) -> Option<Arc<Mutex<pm_ai::scrfd::Scrfd>>> {
    let mut guard = resources.scrfd.lock().unwrap();
    if guard.is_none() {
        let path = model_path("scrfd_2.5g_bnkps.onnx")?;
        *guard = pm_ai::scrfd::Scrfd::new(&path)
            .ok()
            .map(|detector| Arc::new(Mutex::new(detector)));
    }
    guard.clone()
}

fn get_parser(
    resources: &AnalysisResources,
) -> Result<Option<Arc<Mutex<pm_ai::parser::FaceParser>>>, &'static str> {
    let mut guard = resources.parser.lock().unwrap();
    if let Some(parser) = guard.as_ref() {
        return Ok(Some(parser.clone()));
    }
    let Some(path) = model_path("face_parsing_resnet18.onnx") else {
        return Ok(None);
    };
    let parser = pm_ai::parser::FaceParser::new(&path).map_err(|error| {
        eprintln!("[ai] face parser initialization failed: {error:#}");
        "face-parser-init"
    })?;
    let parser = Arc::new(Mutex::new(parser));
    *guard = Some(parser.clone());
    Ok(Some(parser))
}

fn get_body_parser(
    resources: &AnalysisResources,
) -> Result<Option<Arc<Mutex<pm_ai::body_parser::BodyParser>>>, &'static str> {
    let mut guard = resources.body_parser.lock().unwrap();
    if let Some(parser) = guard.as_ref() {
        return Ok(Some(parser.clone()));
    }
    let Some(path) = model_path("schp_atr18_int8.onnx") else {
        return Ok(None);
    };
    let parser = pm_ai::body_parser::BodyParser::new(&path).map_err(|error| {
        eprintln!("[ai] body parser initialization failed: {error:#}");
        "body-parser-init"
    })?;
    let parser = Arc::new(Mutex::new(parser));
    *guard = Some(parser.clone());
    Ok(Some(parser))
}

fn get_pose(resources: &AnalysisResources) -> Option<Arc<Mutex<pm_ai::pose::PoseEstimator>>> {
    let mut guard = resources.pose.lock().unwrap();
    if guard.is_none() {
        let path = model_path("yolov8n_pose.onnx")?;
        *guard = pm_ai::pose::PoseEstimator::new(&path)
            .ok()
            .map(|estimator| Arc::new(Mutex::new(estimator)));
    }
    guard.clone()
}

#[derive(Debug)]
enum ArtifactOutcome<T> {
    Ready(T),
    Empty,
    Missing,
    Failed { code: &'static str },
}

impl<T> ArtifactOutcome<T> {
    fn as_ref(&self) -> Option<&T> {
        match self {
            Self::Ready(value) => Some(value),
            _ => None,
        }
    }

    fn map<U>(self, map: impl FnOnce(T) -> U) -> ArtifactOutcome<U> {
        match self {
            Self::Ready(value) => ArtifactOutcome::Ready(map(value)),
            Self::Empty => ArtifactOutcome::Empty,
            Self::Missing => ArtifactOutcome::Missing,
            Self::Failed { code } => ArtifactOutcome::Failed { code },
        }
    }

    fn into_runtime_parts(self) -> (Option<T>, pm_domain::RegionState) {
        match self {
            // RuntimeMasks::from_analysis derives the Ready coverage state from this payload.
            Self::Ready(value) => (Some(value), pm_domain::RegionState::Missing),
            Self::Empty => (None, pm_domain::RegionState::Empty),
            Self::Missing => (None, pm_domain::RegionState::Missing),
            Self::Failed { code } => (None, pm_domain::RegionState::Failed { code: code.into() }),
        }
    }
}

/// 合成 RGBA 语义 mask：R=皮肤/鼻，G=口腔，B=眼/眉，A=唇(255)/头发(128)。
fn build_mask(
    resources: &AnalysisResources,
    img: &image::RgbImage,
    faces: &[pm_ai::Face],
) -> ArtifactOutcome<Vec<u8>> {
    if faces.is_empty() {
        return ArtifactOutcome::Empty;
    }
    let parser = match get_parser(resources) {
        Ok(Some(parser)) => parser,
        Ok(None) => return ArtifactOutcome::Missing,
        Err(code) => return ArtifactOutcome::Failed { code },
    };
    let (aw, ah) = (img.width(), img.height());
    let mut mask = vec![0u8; (aw * ah * 4) as usize];
    let mut parser = parser.lock().unwrap();
    for f in faces {
        let fm = match parser.parse(img, &f.bbox) {
            Ok(mask) => mask,
            Err(error) => {
                eprintln!("[ai] face parser execution failed: {error:#}");
                return ArtifactOutcome::Failed {
                    code: "face-parser-run",
                };
            }
        };
        let [rx, ry, side] = fm.rect;
        let n = (fm.classes.len() as f32).sqrt() as u32; // 512
        for y in 0..side {
            let sy = ((y * n) / side) as usize;
            for x in 0..side {
                let c = fm.classes[sy * n as usize + ((x * n) / side) as usize];
                let i = (((ry + y) * aw + (rx + x)) * 4) as usize;
                match c {
                    pm_ai::parser::CLS_SKIN | pm_ai::parser::CLS_NOSE => mask[i] = 255,
                    pm_ai::parser::CLS_TEETH => mask[i + 1] = 255,
                    pm_ai::parser::CLS_EYE_L
                    | pm_ai::parser::CLS_EYE_R
                    | pm_ai::parser::CLS_BROW_L
                    | pm_ai::parser::CLS_BROW_R => mask[i + 2] = 255,
                    pm_ai::parser::CLS_LIP_U | pm_ai::parser::CLS_LIP_L => mask[i + 3] = 255,
                    // Alpha 半值保留给液化 hair protection；与 lips=255 可区分。
                    pm_ai::parser::CLS_HAIR => mask[i + 3] = 128,
                    _ => {}
                }
            }
        }
    }
    ArtifactOutcome::Ready(mask)
}

fn build_body_mask(
    resources: &AnalysisResources,
    img: &image::RgbImage,
) -> ArtifactOutcome<pm_ai::body_parser::BodySemanticMasks> {
    let parser = match get_body_parser(resources) {
        Ok(Some(parser)) => parser,
        Ok(None) => return ArtifactOutcome::Missing,
        Err(code) => return ArtifactOutcome::Failed { code },
    };
    let result = {
        let mut parser = parser.lock().unwrap();
        parser.parse(img)
    };
    match result {
        Ok(mask) => ArtifactOutcome::Ready(mask),
        Err(error) => {
            eprintln!("[ai] body parser execution failed: {error:#}");
            ArtifactOutcome::Failed {
                code: "body-parser-run",
            }
        }
    }
}

fn runtime_masks_from_artifacts_with_source(
    source_width: u32,
    source_height: u32,
    width: u32,
    height: u32,
    face: ArtifactOutcome<Vec<u8>>,
    body: ArtifactOutcome<pm_ai::body_parser::BodyInstances>,
) -> RuntimeMasks {
    let (face_rgba, face_absent_state) = face.into_runtime_parts();
    let (body_instances, body_absent_state) = body.into_runtime_parts();
    let (body_rgba, local_tone_bank, body_mode, body_slot_face_indices) = match body_instances {
        Some(instances) => {
            let pm_ai::body_parser::BodyInstances {
                rgba,
                local_tone_bank,
                slot_face_indices,
                legacy,
            } = instances;
            (
                Some(rgba),
                Some(local_tone_bank),
                if legacy { 1 } else { 2 },
                slot_face_indices,
            )
        }
        None => (None, None, 0, [-1; 4]),
    };
    RuntimeMasks::from_analysis_with_source_and_local(
        source_width,
        source_height,
        width,
        height,
        face_rgba,
        face_absent_state,
        body_rgba,
        body_absent_state.clone(),
        local_tone_bank,
        body_absent_state,
        body_mode,
        body_slot_face_indices,
    )
}

#[cfg(test)]
fn runtime_masks_from_artifacts(
    width: u32,
    height: u32,
    face: ArtifactOutcome<Vec<u8>>,
    body: ArtifactOutcome<pm_ai::body_parser::BodyInstances>,
) -> RuntimeMasks {
    runtime_masks_from_artifacts_with_source(width, height, width, height, face, body)
}

/// Robust face reference from semantic skin pixels. A trimmed channel mean
/// rejects specular highlights, deep shadows, eyes and lips while remaining
/// stable enough to reuse for face/body chroma normalization.
fn estimate_skin_tone(img: &image::RgbImage, mask: &[u8], bbox: &[f32; 4]) -> [f32; 3] {
    let (w, h) = (img.width(), img.height());
    let x0 = bbox[0].max(0.0) as u32;
    let y0 = bbox[1].max(0.0) as u32;
    let x1 = bbox[2].min(w as f32) as u32;
    let y1 = bbox[3].min(h as f32) as u32;
    let step = (((x1.saturating_sub(x0)) / 160).max(1)) as usize;
    let mut channels = [Vec::new(), Vec::new(), Vec::new()];
    for y in (y0..y1).step_by(step) {
        for x in (x0..x1).step_by(step) {
            let mi = ((y * w + x) * 4) as usize;
            if mask.get(mi).copied().unwrap_or(0) < 192 {
                continue;
            }
            let px = img.get_pixel(x, y).0;
            let luma =
                (0.2126 * px[0] as f32 + 0.7152 * px[1] as f32 + 0.0722 * px[2] as f32) / 255.0;
            if !(0.16..=0.92).contains(&luma) {
                continue;
            }
            for c in 0..3 {
                channels[c].push(px[c] as f32 / 255.0);
            }
        }
    }
    if channels[0].len() < 32 {
        return [0.0; 3];
    }
    let mut out = [0.0; 3];
    for c in 0..3 {
        channels[c].sort_by(f32::total_cmp);
        let lo = channels[c].len() / 5;
        let hi = channels[c].len() - lo;
        out[c] = channels[c][lo..hi].iter().sum::<f32>() / (hi - lo) as f32;
    }
    out
}

#[cfg(test)]
mod skin_tone_tests {
    use super::estimate_skin_tone;

    #[test]
    fn trimmed_skin_tone_ignores_highlights_shadows_and_mask_outliers() {
        let mut img = image::RgbImage::from_pixel(20, 20, image::Rgb([180, 130, 110]));
        let mut mask = vec![0u8; 20 * 20 * 4];
        for y in 0..20u32 {
            for x in 0..20u32 {
                let i = ((y * 20 + x) * 4) as usize;
                mask[i] = 255;
                if y == 0 {
                    img.put_pixel(x, y, image::Rgb([255, 255, 255]));
                } else if y == 1 {
                    img.put_pixel(x, y, image::Rgb([0, 0, 0]));
                }
            }
        }
        // Bright green is inside bbox but outside the semantic skin mask.
        img.put_pixel(10, 10, image::Rgb([0, 255, 0]));
        mask[((10 * 20 + 10) * 4) as usize] = 0;
        let tone = estimate_skin_tone(&img, &mask, &[0.0, 0.0, 20.0, 20.0]);
        for (actual, expected) in tone
            .iter()
            .zip([180.0f32 / 255.0, 130.0 / 255.0, 110.0 / 255.0])
        {
            assert!((actual - expected).abs() < 0.01, "{tone:?}");
        }
    }

    #[test]
    fn too_few_skin_samples_returns_invalid_sentinel() {
        let img = image::RgbImage::from_pixel(5, 5, image::Rgb([180, 130, 110]));
        let mut mask = vec![0u8; 5 * 5 * 4];
        for i in (0..mask.len()).step_by(4) {
            mask[i] = 255;
        }
        assert_eq!(
            estimate_skin_tone(&img, &mask, &[0.0, 0.0, 5.0, 5.0]),
            [0.0; 3]
        );
    }
}

#[cfg(test)]
mod artifact_outcome_tests {
    use super::{runtime_masks_from_artifacts, ArtifactOutcome};
    use pm_domain::{CoverageSummary, RegionState};

    fn body(rgba: Vec<u8>) -> pm_ai::body_parser::BodyInstances {
        pm_ai::body_parser::BodyInstances {
            rgba,
            local_tone_bank: vec![0; 2 * pm_ai::body_parser::LOCAL_TONE_CHANNELS],
            slot_face_indices: [-1; 4],
            legacy: true,
        }
    }

    #[test]
    fn artifact_outcomes_preserve_empty_missing_and_failed_states() {
        let empty =
            runtime_masks_from_artifacts(2, 1, ArtifactOutcome::Empty, ArtifactOutcome::Empty);
        assert_eq!(empty.face_state, RegionState::Empty);
        assert_eq!(empty.body_state, RegionState::Empty);
        assert!(empty.is_completed_cache_hit());

        let missing =
            runtime_masks_from_artifacts(2, 1, ArtifactOutcome::Missing, ArtifactOutcome::Missing);
        assert_eq!(missing.face_state, RegionState::Missing);
        assert_eq!(missing.body_state, RegionState::Missing);
        assert!(!missing.is_completed_cache_hit());

        let failed = runtime_masks_from_artifacts(
            2,
            1,
            ArtifactOutcome::Failed {
                code: "face-parser-run",
            },
            ArtifactOutcome::Failed {
                code: "body-parser-run",
            },
        );
        assert_eq!(
            failed.face_state,
            RegionState::Failed {
                code: "face-parser-run".into()
            }
        );
        assert_eq!(
            failed.body_state,
            RegionState::Failed {
                code: "body-parser-run".into()
            }
        );
        assert!(!failed.is_completed_cache_hit());
    }

    #[test]
    fn successful_zero_coverage_artifacts_remain_ready() {
        let masks = runtime_masks_from_artifacts(
            2,
            1,
            ArtifactOutcome::Ready(vec![0; 8]),
            ArtifactOutcome::Ready(body(vec![0; 8])),
        );
        assert_eq!(
            masks.face_state,
            RegionState::Ready {
                coverage: CoverageSummary::Zero
            }
        );
        assert_eq!(
            masks.body_state,
            RegionState::Ready {
                coverage: CoverageSummary::Zero
            }
        );
        assert!(masks.is_completed_cache_hit());
    }
}

fn get_landmark(state: &AnalysisResources) -> Option<Arc<Mutex<pm_ai::landmark::Landmark106>>> {
    let mut guard = state.landmark.lock().unwrap();
    if guard.is_none() {
        let path = model_path("landmark_2d106.onnx")?;
        *guard = pm_ai::landmark::Landmark106::new(&path)
            .ok()
            .map(|detector| Arc::new(Mutex::new(detector)));
    }
    guard.clone()
}

fn ai_debug_output_path(file_name: &str) -> Option<PathBuf> {
    let directory = std::env::var_os("PM_AI_DEBUG_OUTPUT_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("PM_BUILD_ROOT").map(|root| PathBuf::from(root).join("debug/ai"))
        })
        .unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join("build/debug/ai")
        });
    std::fs::create_dir_all(&directory).ok()?;
    Some(directory.join(file_name))
}

/// Analyze one immutable per-photo proxy. This function never reads or mutates the shared Engine.
fn analyze_photo(
    state: &AnalysisResources,
    input: &AnalysisSeed,
    job: &AnalysisJob,
) -> Option<(pm_ai::AIContext, RuntimeMasks)> {
    if job.is_cancelled() {
        return None;
    }
    let det = get_scrfd(state)?;
    if job.is_cancelled() {
        return None;
    }
    let img = &input.rgb;
    let (aw, ah) = img.dimensions();
    let transform = ProxyTransform::new(input.source_width, input.source_height, aw, ah);
    let t0 = std::time::Instant::now();
    let mut faces = match det.lock().unwrap().detect(img) {
        Ok(faces) => faces,
        Err(error) => {
            eprintln!("[ai] SCRFD execution failed: {error:#}");
            return None;
        }
    };
    if job.is_cancelled() {
        return None;
    }
    let mut poses = get_pose(state)
        .and_then(|pose| pose.lock().unwrap().detect(img).ok())
        .unwrap_or_default();
    if job.is_cancelled() {
        return None;
    }
    pm_ai::pose::associate_faces(&mut faces, &mut poses);
    if std::env::var("PM_AI_DEBUG").is_ok() {
        for pose in &poses {
            eprintln!(
                "[pose] id={} face={:?} reliability={:.3} bbox={:?}",
                pose.person_id, pose.face_index, pose.reliability, pose.bbox
            );
        }
    }
    // 语义分割 mask（分析图坐标系）；同时提取每脸稳定肤色参考。
    let semantic_mask = build_mask(state, img, &faces);
    if job.is_cancelled() {
        return None;
    }
    if let Some(mask) = semantic_mask.as_ref() {
        for face in &mut faces {
            face.skin_tone = estimate_skin_tone(&img, mask, &face.bbox);
        }
        if std::env::var("PM_AI_DEBUG").is_ok() {
            if let Some(path) = ai_debug_output_path("pm_mask.png") {
                let _ = image::save_buffer(path, mask, aw, ah, image::ExtendedColorType::Rgba8);
            }
        }
    }
    // SCHP generates five semantic fields, then one pose-ownership field splits
    // every semantic into at most four stable person slots.
    let body_instances = build_body_mask(state, img).map(|masks| {
        let instances = pm_ai::body_parser::split_body_semantics(aw, ah, &masks, &poses, &faces);
        if std::env::var("PM_AI_DEBUG").is_ok() {
            let all_skin = masks
                .interleaved
                .chunks_exact(pm_ai::body_parser::LOCAL_TONE_SEMANTICS)
                .map(|pixel| pixel[pm_ai::body_parser::LocalToneSemantic::AllSkin as usize])
                .collect::<Vec<_>>();
            if let Some(path) = ai_debug_output_path("pm_body_mask.png") {
                let _ = image::save_buffer(path, &all_skin, aw, ah, image::ExtendedColorType::L8);
            }
            if let Some(path) = ai_debug_output_path("pm_body_instances.png") {
                let _ = image::save_buffer(
                    path,
                    &instances.rgba,
                    aw,
                    ah,
                    image::ExtendedColorType::Rgba8,
                );
            }
        }
        instances
    });
    if job.is_cancelled() {
        return None;
    }
    // 106 关键点（分析图坐标系），随 bbox 一起换算回源图
    if let Some(lmk) = get_landmark(state) {
        let mut lmk = lmk.lock().unwrap();
        for f in faces.iter_mut() {
            if job.is_cancelled() {
                return None;
            }
            f.landmarks = lmk.infer(img, &f.kps).unwrap_or_default();
            f.regions = pm_ai::derive_regions(f);
        }
    }
    for face in &mut faces {
        transform.face_to_source(face);
    }
    for pose in &mut poses {
        transform.pose_to_source(pose);
    }
    if std::env::var("PM_AI_DEBUG").is_ok() {
        eprintln!(
            "[ai] {} face(s), {} person(s) in {}ms",
            faces.len(),
            poses.len(),
            t0.elapsed().as_millis()
        );
    }
    let masks = runtime_masks_from_artifacts_with_source(
        input.source_width,
        input.source_height,
        aw,
        ah,
        semantic_mask,
        body_instances,
    );
    Some((
        pm_ai::AIContext {
            faces,
            poses,
            model: "scrfd_2.5g+lm106+pose17+person-mask-v3".into(),
            source_key: None,
            identity_ledger: Vec::new(),
        },
        masks,
    ))
}

/// Rebuild pixel masks for a cached geometry context after switching photos.
/// Geometry stays cached; masks are uploaded through GPU textures and never JSON.
fn needs_pose_analysis(context: &pm_ai::AIContext) -> bool {
    context.poses.is_empty() && !context.model.contains("+pose17+")
}

fn refresh_cached_context(
    state: &AnalysisResources,
    input: &AnalysisSeed,
    ai: &mut pm_ai::AIContext,
    refresh_face: bool,
    refresh_body: bool,
    job: &AnalysisJob,
) -> Option<RuntimeMasks> {
    if job.is_cancelled() {
        return None;
    }
    let img = &input.rgb;
    let (aw, ah) = img.dimensions();
    let transform = ProxyTransform::new(input.source_width, input.source_height, aw, ah);
    let mut analysis_faces = ai.faces.clone();
    for face in &mut analysis_faces {
        transform.face_to_proxy(face);
    }
    let mut analysis_poses = ai.poses.clone();
    if refresh_body && needs_pose_analysis(ai) {
        analysis_poses = get_pose(state)
            .and_then(|pose| pose.lock().unwrap().detect(img).ok())
            .unwrap_or_default();
        if job.is_cancelled() {
            return None;
        }
        pm_ai::pose::associate_faces(&mut analysis_faces, &mut analysis_poses);
        for (face, analysis_face) in ai.faces.iter_mut().zip(&analysis_faces) {
            face.person_id = analysis_face.person_id;
        }
        ai.poses = analysis_poses.clone();
        for pose in &mut ai.poses {
            transform.pose_to_source(pose);
        }
    } else {
        for pose in &mut analysis_poses {
            transform.pose_to_proxy(pose);
        }
    }
    let face_mask = if refresh_face {
        build_mask(state, img, &analysis_faces)
    } else {
        ArtifactOutcome::Missing
    };
    if job.is_cancelled() {
        return None;
    }
    if let Some(mask) = face_mask.as_ref() {
        for (face, analysis_face) in ai.faces.iter_mut().zip(&analysis_faces) {
            face.skin_tone = estimate_skin_tone(&img, mask, &analysis_face.bbox);
        }
    }
    let body_instances = if refresh_body {
        build_body_mask(state, img).map(|masks| {
            pm_ai::body_parser::split_body_semantics(
                aw,
                ah,
                &masks,
                &analysis_poses,
                &analysis_faces,
            )
        })
    } else {
        ArtifactOutcome::Missing
    };
    if job.is_cancelled() {
        return None;
    }
    ai.model = "scrfd_2.5g+lm106+pose17+person-mask-v3".into();
    Some(runtime_masks_from_artifacts_with_source(
        input.source_width,
        input.source_height,
        aw,
        ah,
        face_mask,
        body_instances,
    ))
}

const INPAINT_CACHE_BUDGET_BYTES: usize = 128 * 1024 * 1024;

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InpaintStrokeMode {
    Add,
    Erase,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InpaintPoint {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InpaintStroke {
    pub mode: InpaintStrokeMode,
    pub radius: f32,
    pub points: Vec<InpaintPoint>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InpaintRequest {
    /// Absolute photo path captured by the frontend when the operation starts.
    pub photo_path: String,
    /// Source-image pixel coordinates: x, y, width, height.
    pub roi: [u32; 4],
    pub strokes: Vec<InpaintStroke>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct InpaintSummary {
    pub id: String,
    pub roi: [u32; 4],
    pub stroke_count: usize,
    pub bytes: usize,
    pub elapsed_ms: u64,
}

fn validate_inpaint_request(
    request: &InpaintRequest,
    source_width: u32,
    source_height: u32,
) -> Result<(), String> {
    let [x, y, width, height] = request.roi;
    if !(32..=1024).contains(&width) || !(32..=1024).contains(&height) {
        return Err("修复 ROI 宽高必须在 32..1024 像素".into());
    }
    if x > source_width
        || y > source_height
        || width > source_width - x
        || height > source_height - y
    {
        return Err("修复 ROI 超出源图边界".into());
    }
    if request.strokes.is_empty() {
        return Err("没有修复笔刷".into());
    }
    let point_count = request
        .strokes
        .iter()
        .map(|stroke| stroke.points.len())
        .sum::<usize>();
    if point_count == 0 || point_count > 4096 {
        return Err("笔刷点数量必须在 1..4096".into());
    }
    let x2 = (x + width) as f32;
    let y2 = (y + height) as f32;
    for stroke in &request.strokes {
        if !(1.0..=256.0).contains(&stroke.radius) || !stroke.radius.is_finite() {
            return Err("笔刷半径必须在 1..256 源图像素".into());
        }
        if stroke.points.is_empty() {
            return Err("笔刷轨迹不能为空".into());
        }
        for point in &stroke.points {
            if !point.x.is_finite()
                || !point.y.is_finite()
                || point.x < x as f32
                || point.x > x2
                || point.y < y as f32
                || point.y > y2
            {
                return Err("笔刷点超出 ROI".into());
            }
        }
    }
    Ok(())
}

fn rasterize_inpaint_mask(request: &InpaintRequest) -> image::GrayImage {
    let [roi_x, roi_y, width, height] = request.roi;
    let mut mask = image::GrayImage::from_pixel(width, height, image::Luma([0]));
    for stroke in &request.strokes {
        let value = match stroke.mode {
            InpaintStrokeMode::Add => 255,
            InpaintStrokeMode::Erase => 0,
        };
        for segment in stroke.points.windows(2) {
            let start = segment[0];
            let end = segment[1];
            let distance = (end.x - start.x).hypot(end.y - start.y);
            let steps = (distance / (stroke.radius * 0.35).max(1.0)).ceil().max(1.0) as usize;
            for step in 0..=steps {
                let t = step as f32 / steps as f32;
                draw_mask_circle(
                    &mut mask,
                    start.x + (end.x - start.x) * t - roi_x as f32,
                    start.y + (end.y - start.y) * t - roi_y as f32,
                    stroke.radius,
                    value,
                );
            }
        }
        if stroke.points.len() == 1 {
            let point = stroke.points[0];
            draw_mask_circle(
                &mut mask,
                point.x - roi_x as f32,
                point.y - roi_y as f32,
                stroke.radius,
                value,
            );
        }
    }
    mask
}

fn draw_mask_circle(
    mask: &mut image::GrayImage,
    center_x: f32,
    center_y: f32,
    radius: f32,
    value: u8,
) {
    let x0 = (center_x - radius).floor().max(0.0) as u32;
    let y0 = (center_y - radius).floor().max(0.0) as u32;
    let x1 = (center_x + radius).ceil().min(mask.width() as f32 - 1.0) as u32;
    let y1 = (center_y + radius).ceil().min(mask.height() as f32 - 1.0) as u32;
    let radius_squared = radius * radius;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let dx = x as f32 + 0.5 - center_x;
            let dy = y as f32 + 0.5 - center_y;
            if dx * dx + dy * dy <= radius_squared {
                mask.put_pixel(x, y, image::Luma([value]));
            }
        }
    }
}

fn inpaint_summary(asset: &RuntimeInpaintAsset, elapsed_ms: u64) -> InpaintSummary {
    InpaintSummary {
        id: asset.id.clone(),
        roi: asset.rect,
        stroke_count: asset.stroke_count,
        bytes: asset.rgba.len(),
        elapsed_ms,
    }
}

fn inpaint_assets_bytes(assets: &RuntimeInpaintAssets) -> usize {
    assets.assets.iter().map(|asset| asset.rgba.len()).sum()
}

fn cached_inpaint_assets_in(
    cache: &mut std::collections::VecDeque<(String, Arc<RuntimeInpaintAssets>)>,
    path: &str,
) -> Option<Arc<RuntimeInpaintAssets>> {
    let position = cache.iter().position(|(key, _)| key == path)?;
    let entry = cache.remove(position)?;
    let assets = entry.1.clone();
    cache.push_back(entry);
    Some(assets)
}

fn cached_inpaint_assets(state: &AppState, path: &str) -> Option<Arc<RuntimeInpaintAssets>> {
    cached_inpaint_assets_in(&mut state.inpaint_cache.lock().unwrap(), path)
}

fn upload_product_inpaint_assets(
    state: &AppState,
    assets: &RuntimeInpaintAssets,
) -> Result<(), String> {
    let patches: Vec<([u32; 4], &[u8])> = assets
        .assets
        .iter()
        .map(|asset| (asset.rect, asset.rgba.as_slice()))
        .collect();
    state
        .product
        .set_inpaint_patches(&patches)
        .map_err(|error| format!("halide inpaint upload failed: {error:#}"))
}

fn upload_product_face_mask(state: &AppState, masks: &RuntimeMasks) -> Result<(), String> {
    match masks.face_rgba.as_deref() {
        Some(face) => state
            .product
            .set_face_mask_rgba(masks.width, masks.height, face)
            .map_err(|error| format!("halide face mask upload failed: {error:#}")),
        None => state
            .product
            .clear_face_mask()
            .map_err(|error| format!("halide face mask clear failed: {error:#}")),
    }
}

fn upload_product_local_mask(state: &AppState, masks: &RuntimeMasks) -> Result<(), String> {
    match masks.local_tone_bank.as_deref() {
        Some(bank) => state
            .product
            .set_local_mask_bank(
                masks.width,
                masks.height,
                pm_ai::body_parser::LOCAL_TONE_CHANNELS as u16,
                bank,
            )
            .map_err(|error| format!("halide local mask upload failed: {error:#}")),
        None => state
            .product
            .set_local_mask(1, 1, &[0])
            .map_err(|error| format!("halide local mask clear failed: {error:#}")),
    }
}

fn inpaint_assets_fit_atlas(assets: &RuntimeInpaintAssets) -> bool {
    let (mut cursor_x, mut cursor_y, mut row_height) = (0u32, 0u32, 0u32);
    for asset in &assets.assets {
        let width = asset.rect[2];
        let height = asset.rect[3];
        if width > 2048 || height > 2048 {
            return false;
        }
        if cursor_x + width > 2048 {
            cursor_x = 0;
            cursor_y += row_height;
            row_height = 0;
        }
        if cursor_y + height > 2048 {
            return false;
        }
        cursor_x += width;
        row_height = row_height.max(height);
    }
    true
}

fn cache_inpaint_asset_in(
    cache: &mut std::collections::VecDeque<(String, Arc<RuntimeInpaintAssets>)>,
    path: String,
    asset: RuntimeInpaintAsset,
    budget_bytes: usize,
) -> Result<Arc<RuntimeInpaintAssets>, String> {
    let previous = cache
        .iter()
        .position(|(key, _)| key == &path)
        .and_then(|position| cache.remove(position));
    let mut assets = previous
        .as_ref()
        .map(|(_, assets)| (**assets).clone())
        .unwrap_or_default();
    if assets.assets.len() >= 16 {
        assets.assets.remove(0);
    }
    assets.assets.push(asset);
    if !inpaint_assets_fit_atlas(&assets) {
        if let Some(previous) = previous {
            cache.push_back(previous);
        }
        return Err("修复 atlas 已满，请清除部分旧修复后重试".into());
    }
    let assets = Arc::new(assets);
    cache.push_back((path, assets.clone()));
    while cache.len() > 1
        && cache
            .iter()
            .map(|(_, assets)| inpaint_assets_bytes(assets))
            .sum::<usize>()
            > budget_bytes
    {
        cache.pop_front();
    }
    Ok(assets)
}

fn cache_inpaint_asset(
    state: &AppState,
    path: String,
    asset: RuntimeInpaintAsset,
) -> Result<Arc<RuntimeInpaintAssets>, String> {
    cache_inpaint_asset_in(
        &mut state.inpaint_cache.lock().unwrap(),
        path,
        asset,
        INPAINT_CACHE_BUDGET_BYTES,
    )
}

fn current_photo_path(state: &AppState) -> Option<String> {
    let library = state.library.lock().unwrap();
    let index = library.current?;
    library.entries.get(index).map(|entry| entry.path.clone())
}

fn ensure_current_photo(state: &AppState, photo_path: &str) -> Result<(), String> {
    match current_photo_path(state) {
        Some(current) if current == photo_path => Ok(()),
        Some(_) => Err("照片已切换，请在当前照片上重试".into()),
        None => Err("当前没有照片".into()),
    }
}

fn get_lama(
    cache: &Arc<Mutex<Option<Arc<Mutex<pm_ai::inpaint::LamaInpaint>>>>>,
) -> Result<Arc<Mutex<pm_ai::inpaint::LamaInpaint>>, String> {
    let mut guard = cache.lock().unwrap();
    if let Some(model) = guard.as_ref() {
        return Ok(model.clone());
    }
    let path = model_path("lama_fp32_512.onnx")
        .ok_or("LaMa 模型缺失或校验失败，请运行 pnpm models:verify")?;
    let model = pm_ai::inpaint::LamaInpaint::new(&path)
        .map_err(|error| format!("加载 LaMa 模型失败: {error}"))?;
    let model = Arc::new(Mutex::new(model));
    *guard = Some(model.clone());
    Ok(model)
}

#[tauri::command]
pub async fn inpaint_prepare(
    request: InpaintRequest,
    state: State<'_, AppState>,
) -> Result<InpaintSummary, String> {
    let _inpaint_guard = state.inpaint_lock.lock().await;
    let requested_photo_path = request.photo_path.clone();
    let (photo_path, source_image) = {
        let _selection_guard = state.selection_lock.lock().await;
        ensure_current_photo(&state, &requested_photo_path)?;
        let (source_width, source_height) = state.product.source_size().ok_or("源图未加载")?;
        validate_inpaint_request(&request, source_width, source_height)?;
        let [x, y, width, height] = request.roi;
        let source_image = state
            .product
            .read_source_roi_rgb8(x, y, width, height)
            .map_err(|error| format!("读取源图 ROI 失败: {error:#}"))?;
        (requested_photo_path, source_image)
    };
    let mask = rasterize_inpaint_mask(&request);
    if !mask.pixels().any(|pixel| pixel[0] > 0) {
        return Err("擦除后修复蒙版为空".into());
    }
    let lama_cache = state.lama.clone();
    let started = std::time::Instant::now();
    let rgba = tauri::async_runtime::spawn_blocking(move || {
        let lama = get_lama(&lama_cache)?;
        let patch = lama
            .lock()
            .unwrap()
            .infer(&source_image, &mask)
            .map_err(|error| format!("LaMa 推理失败: {error}"))?;
        Ok::<Vec<u8>, String>(patch.into_raw())
    })
    .await
    .map_err(|error| format!("LaMa task failed: {error}"))??;
    let elapsed_ms = started.elapsed().as_millis() as u64;
    let id = format!(
        "repair-{}",
        state
            .inpaint_sequence
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    );
    let asset = RuntimeInpaintAsset {
        id: id.clone(),
        rect: request.roi,
        stroke_count: request.strokes.len(),
        rgba,
    };
    let summary = inpaint_summary(&asset, elapsed_ms);
    let assets = cache_inpaint_asset(&state, photo_path.clone(), asset)?;
    {
        let _selection_guard = state.selection_lock.lock().await;
        if current_photo_path(&state).as_deref() == Some(photo_path.as_str()) {
            upload_product_inpaint_assets(&state, &assets)?;
        }
    }
    Ok(summary)
}

#[tauri::command]
pub fn inpaint_list(
    photo_path: String,
    state: State<'_, AppState>,
) -> Result<Vec<InpaintSummary>, String> {
    ensure_current_photo(&state, &photo_path)?;
    Ok(cached_inpaint_assets(&state, &photo_path)
        .map(|assets| {
            assets
                .assets
                .iter()
                .map(|asset| inpaint_summary(asset, 0))
                .collect()
        })
        .unwrap_or_default())
}

#[tauri::command]
pub async fn inpaint_remove(
    photo_path: String,
    id: String,
    state: State<'_, AppState>,
) -> Result<Vec<InpaintSummary>, String> {
    let _inpaint_guard = state.inpaint_lock.lock().await;
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    let assets = {
        let mut cache = state.inpaint_cache.lock().unwrap();
        let position = cache.iter().position(|(key, _)| key == &photo_path);
        let mut assets = position
            .and_then(|position| cache.remove(position))
            .map(|(_, assets)| (*assets).clone())
            .unwrap_or_default();
        assets.assets.retain(|asset| asset.id != id);
        let assets = Arc::new(assets);
        cache.push_back((photo_path, assets.clone()));
        assets
    };
    upload_product_inpaint_assets(&state, &assets)?;
    Ok(assets
        .assets
        .iter()
        .map(|asset| inpaint_summary(asset, 0))
        .collect())
}

#[tauri::command]
pub async fn inpaint_clear(photo_path: String, state: State<'_, AppState>) -> Result<(), String> {
    let _inpaint_guard = state.inpaint_lock.lock().await;
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    state
        .inpaint_cache
        .lock()
        .unwrap()
        .retain(|(key, _)| key != &photo_path);
    state
        .product
        .set_inpaint_patches(&[])
        .map_err(|error| format!("清空修复 atlas 失败: {error:#}"))
}

#[cfg(test)]
mod inpaint_request_tests {
    use super::*;

    #[test]
    fn rasterizer_respects_add_then_erase_order() {
        let request = InpaintRequest {
            photo_path: "/tmp/a.jpg".into(),
            roi: [100, 200, 32, 32],
            strokes: vec![
                InpaintStroke {
                    mode: InpaintStrokeMode::Add,
                    radius: 6.0,
                    points: vec![
                        InpaintPoint { x: 108.0, y: 216.0 },
                        InpaintPoint { x: 124.0, y: 216.0 },
                    ],
                },
                InpaintStroke {
                    mode: InpaintStrokeMode::Erase,
                    radius: 2.0,
                    points: vec![InpaintPoint { x: 116.0, y: 216.0 }],
                },
            ],
        };
        validate_inpaint_request(&request, 1000, 1000).unwrap();
        let mask = rasterize_inpaint_mask(&request);
        assert_eq!(mask.get_pixel(16, 16)[0], 0);
        assert_eq!(mask.get_pixel(8, 16)[0], 255);
        assert_eq!(mask.get_pixel(24, 16)[0], 255);
        assert_eq!(mask.get_pixel(0, 0)[0], 0);
    }

    #[test]
    fn atlas_budget_rejects_unrenderable_asset_set() {
        let asset = |id: &str| RuntimeInpaintAsset {
            id: id.into(),
            rect: [0, 0, 1024, 1024],
            stroke_count: 1,
            rgba: Vec::new(),
        };
        let four = RuntimeInpaintAssets {
            assets: (0..4).map(|index| asset(&index.to_string())).collect(),
        };
        let five = RuntimeInpaintAssets {
            assets: (0..5).map(|index| asset(&index.to_string())).collect(),
        };
        assert!(inpaint_assets_fit_atlas(&four));
        assert!(!inpaint_assets_fit_atlas(&five));
    }

    #[test]
    fn runtime_cache_enforces_budget_mru_and_per_photo_limit() {
        let asset = |id: usize, size: u32| RuntimeInpaintAsset {
            id: format!("repair-{id}"),
            rect: [0, 0, size, size],
            stroke_count: 1,
            rgba: vec![id as u8; (size * size * 4) as usize],
        };
        let mut cache = std::collections::VecDeque::new();
        cache_inpaint_asset_in(&mut cache, "a".into(), asset(1, 4), 128).unwrap();
        cache_inpaint_asset_in(&mut cache, "b".into(), asset(2, 4), 128).unwrap();
        assert_eq!(cache.len(), 2);
        assert!(cached_inpaint_assets_in(&mut cache, "a").is_some());
        assert_eq!(cache.back().unwrap().0, "a");

        cache_inpaint_asset_in(&mut cache, "c".into(), asset(3, 4), 128).unwrap();
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.front().unwrap().0, "a");
        assert_eq!(cache.back().unwrap().0, "c");

        for id in 4..=20 {
            cache_inpaint_asset_in(&mut cache, "c".into(), asset(id, 4), usize::MAX).unwrap();
        }
        let current = cached_inpaint_assets_in(&mut cache, "c").unwrap();
        assert_eq!(current.assets.len(), 16);
        assert_eq!(current.assets.first().unwrap().id, "repair-5");
        assert_eq!(current.assets.last().unwrap().id, "repair-20");
    }

    #[test]
    fn runtime_cache_restores_previous_assets_when_atlas_is_full() {
        let mut cache = std::collections::VecDeque::new();
        for id in 0..4 {
            let asset = RuntimeInpaintAsset {
                id: format!("repair-{id}"),
                rect: [0, 0, 1024, 1024],
                stroke_count: 1,
                rgba: vec![0; 1024 * 1024 * 4],
            };
            cache_inpaint_asset_in(&mut cache, "a".into(), asset, usize::MAX).unwrap();
        }
        let rejected = RuntimeInpaintAsset {
            id: "repair-4".into(),
            rect: [0, 0, 1024, 1024],
            stroke_count: 1,
            rgba: vec![0; 1024 * 1024 * 4],
        };
        assert!(cache_inpaint_asset_in(&mut cache, "a".into(), rejected, usize::MAX).is_err());
        let restored = cached_inpaint_assets_in(&mut cache, "a").unwrap();
        assert_eq!(restored.assets.len(), 4);
        assert_eq!(restored.assets.last().unwrap().id, "repair-3");
    }

    #[test]
    fn validation_rejects_out_of_bounds_and_excess_points() {
        let mut request = InpaintRequest {
            photo_path: "/tmp/a.jpg".into(),
            roi: [0, 0, 32, 32],
            strokes: vec![InpaintStroke {
                mode: InpaintStrokeMode::Add,
                radius: 5.0,
                points: vec![InpaintPoint { x: 16.0, y: 16.0 }],
            }],
        };
        assert!(validate_inpaint_request(&request, 32, 32).is_ok());
        request.strokes[0].points = vec![InpaintPoint { x: 16.0, y: 16.0 }; 4097];
        assert!(validate_inpaint_request(&request, 32, 32).is_err());
        request.roi = [16, 16, 32, 32];
        request.strokes[0].points.truncate(1);
        assert!(validate_inpaint_request(&request, 32, 32).is_err());
    }
}

/// Import photos into the library (deduped by path). Does not decode —
/// decoding happens lazily on select_photo.
#[tauri::command]
pub fn import_files(paths: Vec<String>, state: State<'_, AppState>) -> Vec<PhotoMeta> {
    let mut lib = state.library.lock().unwrap();
    let mut out = Vec::new();
    for p in paths {
        if let Some(i) = lib.entries.iter().position(|e| e.path == p) {
            out.push(PhotoMeta {
                index: i,
                path: lib.entries[i].path.clone(),
                name: lib.entries[i].name.clone(),
            });
            continue;
        }
        let name = std::path::Path::new(&p)
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| p.clone());
        lib.entries.push(crate::PhotoEntry {
            path: p.clone(),
            name: name.clone(),
            params: pm_engine::AdjustParams::default(),
            curves: crate::linear_curves(),
            ai: None,
            active_instance_id: None,
            region_revision: 0,
        });
        out.push(PhotoMeta {
            index: lib.entries.len() - 1,
            path: p,
            name,
        });
    }
    out
}

fn source_fingerprint_revisions() -> SourceFingerprintRevisions<'static> {
    SourceFingerprintRevisions {
        decoder_revision: pm_engine::SOURCE_DECODER_REVISION,
        profile_revision: "pm-display-profile-v1",
        crop_revision: "pm-source-crop-v1",
    }
}

fn absolute_photo_path(path: &str) -> Result<PathBuf, String> {
    let path = Path::new(path);
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        std::env::current_dir()
            .map(|directory| directory.join(path))
            .map_err(|error| format!("resolve absolute photo path failed: {error}"))
    }
}

fn absolute_photo_path_string(path: &str) -> Result<String, String> {
    Ok(absolute_photo_path(path)?.to_string_lossy().into_owned())
}

struct PreparedRegionAnalysis {
    source: pm_domain::SourceFingerprint,
    ai_context: Option<pm_ai::AIContext>,
    masks: RuntimeMasks,
    graph: pm_domain::RegionGraph,
}

fn geometry_success_state(context: &pm_ai::AIContext) -> pm_domain::RegionState {
    if context.faces.is_empty() && context.poses.is_empty() {
        pm_domain::RegionState::Empty
    } else {
        pm_domain::RegionState::Ready {
            coverage: pm_domain::CoverageSummary::Unknown,
        }
    }
}

fn failed_analysis(
    input: &AnalysisSeed,
    code: &str,
) -> (
    pm_domain::RegionState,
    Option<pm_ai::AIContext>,
    RuntimeMasks,
) {
    let failed = pm_domain::RegionState::Failed { code: code.into() };
    (
        failed.clone(),
        None,
        RuntimeMasks::from_analysis_with_source(
            input.source_width,
            input.source_height,
            input.rgb.width(),
            input.rgb.height(),
            None,
            failed.clone(),
            None,
            failed,
            0,
            [-1; 4],
        ),
    )
}

fn merge_refreshed_artifacts(
    existing: RuntimeMasks,
    computed: RuntimeMasks,
    refresh_face: bool,
    refresh_body: bool,
) -> RuntimeMasks {
    let keep_face = !refresh_face && existing.face_state.is_completed_cache_hit();
    let keep_body = !refresh_body
        && existing.body_state.is_completed_cache_hit()
        && existing.local_tone_state.is_completed_cache_hit();
    RuntimeMasks {
        source_width: computed.source_width,
        source_height: computed.source_height,
        width: computed.width,
        height: computed.height,
        face_rgba: if keep_face {
            existing.face_rgba
        } else {
            computed.face_rgba
        },
        face_state: if keep_face {
            existing.face_state
        } else {
            computed.face_state
        },
        body_rgba: if keep_body {
            existing.body_rgba
        } else {
            computed.body_rgba
        },
        body_state: if keep_body {
            existing.body_state
        } else {
            computed.body_state
        },
        local_tone_bank: if keep_body {
            existing.local_tone_bank
        } else {
            computed.local_tone_bank
        },
        local_tone_state: if keep_body {
            existing.local_tone_state
        } else {
            computed.local_tone_state
        },
        body_mode: if keep_body {
            existing.body_mode
        } else {
            computed.body_mode
        },
        body_slot_face_indices: if keep_body {
            existing.body_slot_face_indices
        } else {
            computed.body_slot_face_indices
        },
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RegionAnalysisDecision {
    analyze_photo: bool,
    refresh_face: bool,
    refresh_body: bool,
}

fn region_analysis_decision(
    snapshot: Option<&LoadedRegionSnapshot>,
    project_context: Option<&pm_ai::AIContext>,
    source_key: &str,
) -> RegionAnalysisDecision {
    let Some(snapshot) = snapshot else {
        return RegionAnalysisDecision {
            analyze_photo: true,
            refresh_face: true,
            refresh_body: true,
        };
    };
    if !snapshot.geometry_state.is_completed_cache_hit() {
        return RegionAnalysisDecision {
            analyze_photo: true,
            refresh_face: true,
            refresh_body: true,
        };
    }

    let project_graph_mismatch = project_context.is_some_and(|context| {
        !identity_context_is_complete(context, source_key)
            || !identity_lineage_matches(&snapshot.graph, context)
    });
    RegionAnalysisDecision {
        analyze_photo: false,
        refresh_face: !snapshot.masks.face_state.is_completed_cache_hit(),
        refresh_body: !snapshot.masks.body_state.is_completed_cache_hit()
            || !snapshot.masks.local_tone_state.is_completed_cache_hit()
            || project_graph_mismatch,
    }
}

fn region_bundle_needs_analysis(
    context: Option<&pm_ai::AIContext>,
    masks: &RuntimeMasks,
    graph: &pm_domain::RegionGraph,
    source_key: &str,
) -> bool {
    let Some(context) = context else {
        return true;
    };
    !identity_context_is_complete(context, source_key)
        || !masks.is_completed_cache_hit()
        || !identity_lineage_matches(graph, context)
}

fn project_display_region_bundle(
    masks: &RuntimeMasks,
    graph: &pm_domain::RegionGraph,
    context: &pm_ai::AIContext,
    source_key: &str,
    lineage_matches: bool,
) -> Result<(RuntimeMasks, pm_domain::RegionGraph), String> {
    let overlaid = overlay_region_identity(graph, context);
    let adapted = if lineage_matches && identity_context_is_complete(context, source_key) {
        runtime_masks_for_context(masks, &overlaid, Some(context))
    } else {
        let mut disabled = masks.clone();
        disabled.body_slot_face_indices = [-1; 4];
        disabled
    };
    validate_runtime_masks(&adapted)?;
    validate_region_graph(&overlaid, &adapted)?;
    if lineage_matches && identity_context_is_complete(context, source_key) {
        validate_region_identity(&overlaid, &adapted, Some(context), source_key)?;
    }
    Ok((adapted, overlaid))
}

fn merge_refreshed_graph(
    mut canonical: pm_domain::RegionGraph,
    refreshed: pm_domain::RegionGraph,
    refresh_face: bool,
    refresh_body: bool,
) -> Result<pm_domain::RegionGraph, pm_domain::RegionGraphError> {
    canonical.schema_version = refreshed.schema_version;
    canonical.instances = refreshed.instances.clone();
    let refreshes = |node: &pm_domain::RegionNode| {
        node.provenance.producer == crate::core::regions::LEGACY_RUNTIME_PRODUCER
            && match node.kind {
                pm_domain::RegionKind::BodySkin => refresh_body,
                _ => refresh_face,
            }
    };
    let refreshed_ids = refreshed
        .nodes
        .iter()
        .filter(|node| refreshes(node))
        .map(|node| node.id)
        .collect::<std::collections::HashSet<_>>();
    canonical
        .nodes
        .retain(|node| !refreshes(node) || refreshed_ids.contains(&node.id));
    for fresh in refreshed.nodes.into_iter().filter(|node| refreshes(node)) {
        if let Some(existing) = canonical.nodes.iter_mut().find(|node| node.id == fresh.id) {
            if refreshes(existing) {
                let parents = std::mem::take(&mut existing.parents);
                *existing = fresh;
                existing.parents = parents;
            }
        } else {
            canonical.nodes.push(fresh);
        }
    }
    let active_instance_ids = canonical
        .instances
        .iter()
        .filter(|instance| instance.state == pm_domain::InstanceState::Active)
        .map(|instance| instance.id)
        .collect::<std::collections::HashSet<_>>();
    canonical.nodes.retain(|node| {
        node.owner
            .is_none_or(|owner| active_instance_ids.contains(&owner))
    });
    remove_dangling_parents(&mut canonical);
    canonical.validate()?;
    Ok(canonical)
}

fn preferred_hydrated_context(
    project: Option<pm_ai::AIContext>,
    derived: Option<pm_ai::AIContext>,
) -> Option<pm_ai::AIContext> {
    project.or(derived)
}

fn context_for_source(
    context: Option<pm_ai::AIContext>,
    source_key: &str,
) -> Option<pm_ai::AIContext> {
    context.filter(|context| context.source_key.as_deref() == Some(source_key))
}

fn prepare_region_analysis(
    job: &AnalysisJob,
    seed: Option<Arc<AnalysisSeed>>,
    resources: &AnalysisResources,
    repository: &crate::core::region_repository::RegionRepository,
    dependencies: &crate::core::region_repository::RegionArtifactDependencies,
    scheduler: &Mutex<crate::core::analysis_scheduler::AnalysisScheduler>,
) -> anyhow::Result<Option<PreparedRegionAnalysis>> {
    let is_latest = || {
        !job.is_cancelled()
            && scheduler
                .lock()
                .unwrap()
                .is_latest(&job.absolute_path, job.generation)
    };
    if !is_latest() {
        return Ok(None);
    }
    let path = Path::new(&job.absolute_path);
    // Current jobs reuse selection's immutable fingerprint/proxy. Prefetch jobs first copy the
    // source so their fingerprint and decoded pixels are guaranteed to name the same bytes.
    let snapshot = if seed.is_none() {
        Some(snapshot_source(path, source_fingerprint_revisions())?)
    } else {
        None
    };
    let source = seed
        .as_ref()
        .map(|seed| seed.source.clone())
        .or_else(|| {
            snapshot
                .as_ref()
                .map(|snapshot| snapshot.fingerprint.clone())
        })
        .expect("analysis source identity must exist");
    if !is_latest() {
        return Ok(None);
    }
    let source_key = source.cache_key();
    let seeded_project_context = context_for_source(
        seed.as_ref().and_then(|seed| seed.project_ai.clone()),
        &source_key,
    );
    let loaded = repository.load(&source, dependencies);
    let direct_identity_hit = seeded_project_context.is_none()
        && matches!(
            &loaded,
            RegionLoadOutcome::Hit(snapshot)
                if snapshot.ai_context.as_ref().is_some_and(|context| {
                    identity_context_is_complete(context, &source_key)
                })
        );

    if direct_identity_hit {
        let RegionLoadOutcome::Hit(snapshot) = loaded else {
            unreachable!()
        };
        if !is_latest() {
            return Ok(None);
        }
        let current = recompute_source_fingerprint(path, source_fingerprint_revisions())?;
        if current != source || !is_latest() {
            return Ok(None);
        }
        let context = snapshot
            .ai_context
            .expect("an identity-complete hit must contain geometry");
        let masks = runtime_masks_for_context(&snapshot.masks, &snapshot.graph, Some(&context));
        return Ok(Some(PreparedRegionAnalysis {
            source,
            ai_context: Some(context),
            masks,
            graph: snapshot.graph,
        }));
    }

    // Identity-incomplete hits deliberately take the refresh path. Their completed pixel artifacts
    // remain reusable, while geometry is reconciled and the canonical graph is upgraded.
    let stale = match loaded {
        RegionLoadOutcome::Hit(snapshot) | RegionLoadOutcome::Stale { snapshot, .. } => {
            Some(snapshot)
        }
        RegionLoadOutcome::Miss { .. } => None,
    };
    if !is_latest() {
        return Ok(None);
    }
    let input = match seed {
        Some(seed) => seed,
        None => {
            let decoded = pm_engine::decode_file(
                snapshot
                    .as_ref()
                    .expect("prefetch source snapshot must exist")
                    .path(),
            )?;
            if !is_latest() {
                return Ok(None);
            }
            Arc::new(AnalysisSeed {
                source: source.clone(),
                source_width: decoded.width,
                source_height: decoded.height,
                rgb: analysis_proxy(&decoded)?,
                project_ai: None,
            })
        }
    };
    if !is_latest() {
        return Ok(None);
    }
    let project_context = context_for_source(input.project_ai.clone(), &source_key);
    let project_matches_raw_lineage =
        project_context
            .as_ref()
            .zip(stale.as_ref())
            .is_some_and(|(context, snapshot)| {
                identity_context_is_complete(context, &source_key)
                    && identity_lineage_matches(&snapshot.graph, context)
            });
    let decision = region_analysis_decision(stale.as_ref(), project_context.as_ref(), &source_key);
    let refresh_face = decision.refresh_face;
    let refresh_body = decision.refresh_body;
    let previous_context = project_context.clone().or_else(|| {
        stale.as_ref().and_then(|snapshot| {
            context_for_source(snapshot.previous_identity_context.clone(), &source_key)
        })
    });
    let sidecar_context = stale
        .as_ref()
        .and_then(|snapshot| context_for_source(snapshot.ai_context.clone(), &source_key));
    let reusable_context = if project_matches_raw_lineage {
        project_context.clone()
    } else {
        sidecar_context.or_else(|| project_context.clone())
    };
    let (geometry_state, mut ai_context, masks) = if decision.analyze_photo {
        match analyze_photo(resources, &input, job) {
            Some((context, computed)) => {
                let state = geometry_success_state(&context);
                let masks = stale.as_ref().map_or(computed.clone(), |snapshot| {
                    merge_refreshed_artifacts(
                        snapshot.masks.clone(),
                        computed,
                        refresh_face,
                        refresh_body,
                    )
                });
                (state, Some(context), masks)
            }
            None if job.is_cancelled() => return Ok(None),
            None => {
                let (state, context, computed) =
                    failed_analysis(&input, "geometry-analysis-failed");
                let masks = stale.as_ref().map_or(computed.clone(), |snapshot| {
                    merge_refreshed_artifacts(
                        snapshot.masks.clone(),
                        computed,
                        refresh_face,
                        refresh_body,
                    )
                });
                (state, context, masks)
            }
        }
    } else if let Some(mut context) = reusable_context {
        match refresh_cached_context(
            resources,
            &input,
            &mut context,
            refresh_face,
            refresh_body,
            job,
        ) {
            Some(computed) => {
                let masks = stale.as_ref().map_or(computed.clone(), |snapshot| {
                    merge_refreshed_artifacts(
                        snapshot.masks.clone(),
                        computed,
                        refresh_face,
                        refresh_body,
                    )
                });
                (geometry_success_state(&context), Some(context), masks)
            }
            None if job.is_cancelled() => return Ok(None),
            None => {
                let (state, failed_context, computed) =
                    failed_analysis(&input, "region-refresh-failed");
                let masks = stale.as_ref().map_or(computed.clone(), |snapshot| {
                    merge_refreshed_artifacts(
                        snapshot.masks.clone(),
                        computed,
                        refresh_face,
                        refresh_body,
                    )
                });
                (state, failed_context, masks)
            }
        }
    } else {
        failed_analysis(&input, "geometry-context-missing")
    };
    if let Some(context) = ai_context.as_mut() {
        pm_ai::reconcile::reconcile_context(previous_context.as_ref(), context, &source_key)?;
    }
    if !is_latest() {
        return Ok(None);
    }
    let refreshed_graph = describe_regions_with_context(&masks, ai_context.as_ref());
    let mut graph = match stale.as_ref() {
        Some(snapshot) => {
            let identity_upgrade = snapshot.graph.schema_version < 2
                && ai_context
                    .as_ref()
                    .is_some_and(|context| identity_context_is_complete(context, &source_key));
            merge_refreshed_graph(
                snapshot.graph.clone(),
                refreshed_graph,
                refresh_face || identity_upgrade,
                refresh_body || identity_upgrade,
            )
            .map_err(|error| {
                anyhow::anyhow!(
                    "canonical region graph merge invalid; full recomputation required: {error}"
                )
            })?
        }
        None => refreshed_graph,
    };
    if project_context.is_some() {
        if let Some(context) = ai_context.as_ref() {
            graph = overlay_region_identity(&graph, context);
        }
    }
    let masks = runtime_masks_for_context(&masks, &graph, ai_context.as_ref());
    if let Some(context) = ai_context.as_ref() {
        validate_region_identity(&graph, &masks, Some(context), &source_key)
            .map_err(anyhow::Error::msg)?;
    }
    if !is_latest() {
        return Ok(None);
    }
    let current = recompute_source_fingerprint(path, source_fingerprint_revisions())?;
    if current != source || !is_latest() {
        return Ok(None);
    }
    // Project identity history may contain user edits. Publish the reconciled result in-memory,
    // but never write a project-seeded analysis into the global derived cache.
    if project_context.is_none() {
        if !is_latest() {
            return Ok(None);
        }
        // Sidecar publication is content-addressed and remains valid if selection changes after
        // this check. Do not hold the scheduler mutex across compression and filesystem I/O.
        validate_runtime_masks(&masks).map_err(anyhow::Error::msg)?;
        validate_region_graph(&graph, &masks).map_err(anyhow::Error::msg)?;
        if let Err(error) = repository.commit(&RegionRepositoryCommit {
            source: &source,
            dependencies,
            geometry_state: geometry_state.clone(),
            ai_context: ai_context.as_ref(),
            graph: &graph,
            masks: &masks,
        }) {
            eprintln!(
                "[region] sidecar commit failed for {}: {error:#}",
                job.absolute_path
            );
        }
    }
    Ok(Some(PreparedRegionAnalysis {
        source,
        ai_context,
        masks,
        graph,
    }))
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct AnalysisCompletedPayload {
    index: usize,
    photo_path: String,
    source_key: String,
    revision: u64,
    ai: pm_ai::AIContext,
}

fn engine_source_matches(
    identity: Option<&EngineSourceIdentity>,
    absolute_path: &str,
    source_key: &str,
) -> bool {
    identity.is_some_and(|identity| {
        identity.absolute_path == absolute_path && identity.source_key == source_key
    })
}

fn selected_library_identity(state: &AppState, absolute_path: &str) -> Option<(usize, String)> {
    let library = state.library.lock().unwrap();
    let index = library.current?;
    let original_path = library.entries.get(index)?.path.clone();
    let current_absolute = absolute_photo_path_string(&original_path).ok()?;
    (current_absolute == absolute_path).then_some((index, original_path))
}

#[tauri::command]
pub async fn confirm_region_analysis_event(
    index: usize,
    photo_path: String,
    source_key: String,
    revision: u64,
    state: State<'_, AppState>,
) -> Result<bool, String> {
    let _selection_guard = state.selection_lock.lock().await;
    let absolute_path = absolute_photo_path_string(&photo_path)?;
    if !engine_source_matches(
        state.engine_source.lock().unwrap().as_ref(),
        &absolute_path,
        &source_key,
    ) {
        return Ok(false);
    }
    let library = state.library.lock().unwrap();
    Ok(library.current == Some(index)
        && library
            .entries
            .get(index)
            .is_some_and(|entry| entry.path == photo_path && entry.region_revision == revision))
}

async fn publish_region_analysis(
    app: &AppHandle,
    job: &AnalysisJob,
    prepared: PreparedRegionAnalysis,
) {
    let state = app.state::<AppState>();
    if !state
        .analysis_scheduler
        .lock()
        .unwrap()
        .is_latest(&job.absolute_path, job.generation)
    {
        return;
    }
    let _selection_guard = state.selection_lock.lock().await;
    if !state
        .analysis_scheduler
        .lock()
        .unwrap()
        .is_latest(&job.absolute_path, job.generation)
    {
        return;
    }
    let source_key = prepared.source.cache_key();
    if !engine_source_matches(
        state.engine_source.lock().unwrap().as_ref(),
        &job.absolute_path,
        &source_key,
    ) {
        return;
    }
    let Some((index, library_path)) = selected_library_identity(&state, &job.absolute_path) else {
        return;
    };
    let display_context = prepared
        .ai_context
        .as_ref()
        .filter(|context| context.source_key.as_deref() == Some(source_key.as_str()));
    let runtime_masks =
        runtime_masks_for_context(&prepared.masks, &prepared.graph, display_context);
    let snapshot = match state.region_store.lock().unwrap().hydrate_persisted(
        library_path.clone(),
        Some(source_key.clone()),
        runtime_masks,
        prepared.graph,
    ) {
        Ok(snapshot) => snapshot,
        Err(error) => {
            eprintln!("[region] runtime hydration failed: {error}");
            return;
        }
    };
    // Product Halide owns face/local sidecars; legacy wgpu face/body textures are no longer product inputs.
    if let Err(error) = upload_product_face_mask(&state, &snapshot.masks) {
        eprintln!("[region] product face mask upload failed: {error}");
        return;
    }
    if let Err(error) = upload_product_local_mask(&state, &snapshot.masks) {
        eprintln!("[region] product local mask upload failed: {error}");
        return;
    }
    let _ = display_context; // face landmark geometry is consumed only for warp anchors on demand
    let revision = {
        let mut library = state.library.lock().unwrap();
        library.entries.get_mut(index).and_then(|entry| {
            if entry.path == library_path {
                entry.ai = prepared
                    .ai_context
                    .clone()
                    .filter(|context| context.source_key.as_deref() == Some(source_key.as_str()));
                Some(entry.region_revision)
            } else {
                None
            }
        })
    };
    if let (Some(ai), Some(revision)) = (prepared.ai_context, revision) {
        let payload = AnalysisCompletedPayload {
            index,
            photo_path: library_path,
            source_key,
            revision,
            ai,
        };
        if let Err(error) = app.emit("region-analysis-completed", payload) {
            eprintln!("[region] completion event failed: {error}");
        }
    }
}

fn start_analysis_worker(app: AppHandle) {
    tauri::async_runtime::spawn(async move {
        loop {
            let job = {
                let state = app.state::<AppState>();
                let job = state
                    .analysis_scheduler
                    .lock()
                    .unwrap()
                    .pop_or_release_worker();
                job
            };
            let Some(job) = job else { break };
            let (resources, repository, dependencies, scheduler, seed) = {
                let state = app.state::<AppState>();
                let scheduler = state.analysis_scheduler.clone();
                let seed = job.seed();
                (
                    AnalysisResources::from(state.inner()),
                    state.region_repository.clone(),
                    state.region_dependencies.clone(),
                    scheduler,
                    seed,
                )
            };
            let blocking_job = job.clone();
            let outcome = tauri::async_runtime::spawn_blocking(move || {
                prepare_region_analysis(
                    &blocking_job,
                    seed,
                    &resources,
                    repository.as_ref(),
                    dependencies.as_ref(),
                    scheduler.as_ref(),
                )
            })
            .await;
            match outcome {
                Ok(Ok(Some(prepared))) => publish_region_analysis(&app, &job, prepared).await,
                Ok(Ok(None)) => eprintln!(
                    "[region] source changed during analysis: {}",
                    job.absolute_path
                ),
                Ok(Err(error)) => eprintln!(
                    "[region] analysis failed for {}: {error:#}",
                    job.absolute_path
                ),
                Err(error) => eprintln!("[region] blocking worker failed: {error}"),
            }
            app.state::<AppState>()
                .analysis_scheduler
                .lock()
                .unwrap()
                .finish(&job);
        }
    });
}

fn schedule_selection_analysis(
    app: &AppHandle,
    state: &AppState,
    current_path: &str,
    current_index: usize,
    current_needs_analysis: bool,
    current_seed: Option<AnalysisSeed>,
) {
    let neighbors = {
        let library = state.library.lock().unwrap();
        [current_index.checked_sub(1), current_index.checked_add(1)]
            .into_iter()
            .flatten()
            .filter_map(|index| library.entries.get(index))
            .filter_map(|entry| absolute_photo_path_string(&entry.path).ok())
            .collect::<Vec<_>>()
    };
    let should_start = {
        let mut scheduler = state.analysis_scheduler.lock().unwrap();
        if current_needs_analysis {
            scheduler.enqueue_with_seed(
                current_path.into(),
                AnalysisPriority::Current,
                current_seed,
            );
        } else {
            scheduler.supersede_without_enqueue(current_path);
        }
        for neighbor in neighbors {
            if neighbor != current_path {
                scheduler.enqueue(neighbor, AnalysisPriority::Neighbor);
            }
        }
        scheduler.claim_worker()
    };
    if should_start {
        start_analysis_worker(app.clone());
    }
}

/// Decode and select a library photo; returns its stored params + curve.
async fn select_photo_inner_locked(
    index: usize,
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<SelectResult, SelectionError> {
    if !renderer_accepts_photo_selection(&state) {
        return Err(SelectionError::from(
            "renderer must recover before another photo can be selected",
        ));
    }
    let (library_path, params, curves, project_ai, active_instance_id, region_revision) = {
        let mut lib = state.library.lock().unwrap();
        let entry = lib
            .entries
            .get(index)
            .ok_or_else(|| SelectionError::from("no such photo"))?;
        let result = (
            entry.path.clone(),
            entry.params,
            entry.curves.clone(),
            entry.ai.clone(),
            entry.active_instance_id,
            entry.region_revision,
        );
        // 损坏/丢失照片仍是合法选择：即使解码失败，工程 current
        // 也必须与前端占位项一致，自动保存不能回退到上一张。
        lib.current = Some(index);
        result
    };
    let absolute_path =
        absolute_photo_path_string(&library_path).map_err(SelectionError::source_file)?;
    *state.engine_source.lock().unwrap() = None;
    let cache_key = library_path.clone();
    let decode_path = absolute_path.clone();
    let repository = state.region_repository.clone();
    let dependencies = state.region_dependencies.clone();
    let (img, fingerprint, persisted, proxy) = tauri::async_runtime::spawn_blocking(move || {
        let snapshot =
            snapshot_source(&decode_path, source_fingerprint_revisions()).map_err(|error| {
                SelectionError::source_file(format!("source snapshot failed: {error:#}"))
            })?;
        let before = snapshot.fingerprint.clone();
        let image = pm_engine::decode_file(snapshot.path())
            .map_err(|error| SelectionError::source_file(error.to_string()))?;
        let after = recompute_source_fingerprint(&decode_path, source_fingerprint_revisions())
            .map_err(|error| {
                SelectionError::source_file(format!("fingerprint recheck failed: {error:#}"))
            })?;
        if before != after {
            return Err(SelectionError::source_file(
                "source changed while selecting photo",
            ));
        }
        let persisted = repository.load(&before, dependencies.as_ref());
        let proxy = if matches!(&persisted, RegionLoadOutcome::Hit(_)) {
            None
        } else {
            Some(analysis_proxy(&image).map_err(|error| format!("proxy failed: {error:#}"))?)
        };
        Ok::<_, SelectionError>((image, before, persisted, proxy))
    })
    .await
    .map_err(|error| SelectionError::from(format!("decode task failed: {error}")))??;
    let info = SourceInfo {
        width: img.width,
        height: img.height,
        format: img.format.clone(),
        exif: img.exif.clone(),
        as_shot_wb: img.as_shot_wb,
        mip_levels: 0,
    };
    let source_key = fingerprint.cache_key();
    state
        .product
        .load_source(&img)
        .map_err(|error| format!("halide source load failed: {error:#}"))?;
    *state.engine_source.lock().unwrap() = Some(EngineSourceIdentity {
        absolute_path: absolute_path.clone(),
        source_key: source_key.clone(),
    });
    state
        .product
        .set_geometry_anchors(&[])
        .map_err(|error| format!("halide geometry clear failed: {error:#}"))?;
    state
        .product
        .clear_face_mask()
        .map_err(|error| format!("halide face mask clear failed: {error:#}"))?;
    state
        .product
        .set_local_mask(1, 1, &[0])
        .map_err(|error| format!("halide local mask clear failed: {error:#}"))?;
    if let Some(assets) = cached_inpaint_assets(&state, &cache_key) {
        upload_product_inpaint_assets(&state, &assets)?;
    } else {
        state
            .product
            .set_inpaint_patches(&[])
            .map_err(|error| format!("halide inpaint clear failed: {error:#}"))?;
    }
    for ch in 0..4u8 {
        state
            .product
            .set_curve_points(ch, &curves[ch as usize])
            .map_err(|error| format!("halide curve upload failed: {error:#}"))?;
    }

    let source_key = fingerprint.cache_key();
    let project_ai = context_for_source(project_ai, &source_key);
    let mut ai = project_ai.clone();
    let mut needs_analysis = true;
    let mut runtime_snapshot = state
        .region_store
        .lock()
        .unwrap()
        .get_for_source(&cache_key, &source_key);
    if let Some(existing) = runtime_snapshot.take() {
        needs_analysis = region_bundle_needs_analysis(
            ai.as_ref(),
            &existing.masks,
            &existing.graph,
            &source_key,
        );
        if let Some(context) = project_ai.as_ref() {
            let lineage_matches = identity_lineage_matches(&existing.graph, context);
            let (adapted, overlaid) = project_display_region_bundle(
                &existing.masks,
                &existing.graph,
                context,
                &source_key,
                lineage_matches,
            )?;
            if lineage_matches && identity_context_is_complete(context, &source_key) {
                runtime_snapshot = Some(state.region_store.lock().unwrap().hydrate_persisted(
                    cache_key.clone(),
                    Some(source_key.clone()),
                    adapted,
                    overlaid,
                )?);
            } else {
                runtime_snapshot = Some(crate::core::regions::RuntimeRegionSnapshot {
                    source_key: Some(source_key.clone()),
                    masks: Arc::new(adapted),
                    graph: Arc::new(overlaid),
                });
            }
        } else {
            let adapted = runtime_masks_for_context(&existing.masks, &existing.graph, ai.as_ref());
            runtime_snapshot = Some(state.region_store.lock().unwrap().hydrate_persisted(
                cache_key.clone(),
                Some(source_key.clone()),
                adapted,
                existing.graph.as_ref().clone(),
            )?);
        }
    } else {
        let loaded = match persisted {
            RegionLoadOutcome::Hit(snapshot) => Some((snapshot, false)),
            RegionLoadOutcome::Stale { snapshot, .. } => Some((snapshot, true)),
            RegionLoadOutcome::Miss { .. } => None,
        };
        if let Some((loaded, stale)) = loaded {
            let project_lineage_matches = project_ai
                .as_ref()
                .is_some_and(|context| identity_lineage_matches(&loaded.graph, context));
            let derived = context_for_source(loaded.ai_context.clone(), &source_key);
            ai = preferred_hydrated_context(ai, derived);
            needs_analysis = stale
                || !loaded.geometry_state.is_completed_cache_hit()
                || region_bundle_needs_analysis(
                    ai.as_ref(),
                    &loaded.masks,
                    &loaded.graph,
                    &source_key,
                );
            if let Some(context) = project_ai.as_ref() {
                let (adapted, overlaid) = project_display_region_bundle(
                    &loaded.masks,
                    &loaded.graph,
                    context,
                    &source_key,
                    project_lineage_matches,
                )?;
                if project_lineage_matches && identity_context_is_complete(context, &source_key) {
                    runtime_snapshot = Some(state.region_store.lock().unwrap().hydrate_persisted(
                        cache_key.clone(),
                        Some(source_key.clone()),
                        adapted,
                        overlaid,
                    )?);
                } else {
                    state.region_store.lock().unwrap().hydrate_persisted(
                        cache_key.clone(),
                        Some(source_key.clone()),
                        loaded.masks,
                        loaded.graph,
                    )?;
                    runtime_snapshot = Some(crate::core::regions::RuntimeRegionSnapshot {
                        source_key: Some(source_key.clone()),
                        masks: Arc::new(adapted),
                        graph: Arc::new(overlaid),
                    });
                }
            } else {
                let adapted = runtime_masks_for_context(&loaded.masks, &loaded.graph, ai.as_ref());
                runtime_snapshot = Some(state.region_store.lock().unwrap().hydrate_persisted(
                    cache_key.clone(),
                    Some(source_key.clone()),
                    adapted,
                    loaded.graph,
                )?);
            }
        }
    }
    state.library.lock().unwrap().entries[index].ai = ai.clone();

    if let Some(snapshot) = runtime_snapshot.as_ref() {
        upload_product_face_mask(&state, &snapshot.masks)?;
        upload_product_local_mask(&state, &snapshot.masks)?;
    }
    let mut params = params;
    params.active_face = resolve_active_face(active_instance_id, ai.as_ref(), params.active_face);
    let current_seed = if needs_analysis {
        Some(AnalysisSeed {
            source: fingerprint,
            source_width: img.width,
            source_height: img.height,
            rgb: match proxy {
                Some(proxy) => proxy,
                None => analysis_proxy(&img).map_err(|error| format!("proxy failed: {error:#}"))?,
            },
            project_ai: project_ai.clone(),
        })
    } else {
        None
    };
    schedule_selection_analysis(
        &app,
        &state,
        &absolute_path,
        index,
        needs_analysis,
        current_seed,
    );

    Ok(SelectResult {
        index,
        info: SourceInfo {
            mip_levels: state.product.mip_count(),
            ..info
        },
        params,
        curves,
        source_key,
        region_revision,
        active_instance_id,
        ai,
    })
}

#[tauri::command]
pub async fn select_photo(
    index: usize,
    expected_photo_path: String,
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<SelectPhotoOutcome, String> {
    let _selection_guard = state.selection_lock.lock().await;
    let actual = {
        let library = state.library.lock().unwrap();
        library.entries.get(index).map(|entry| entry.path.clone())
    };
    if actual.as_deref() != Some(expected_photo_path.as_str()) {
        return Ok(SelectPhotoOutcome::Failed {
            failure: SelectionFailure {
                index,
                kind: SelectionFailureKind::SelectionRuntime,
                message: "photo identity changed before selection".into(),
            },
        });
    }
    if !renderer_accepts_photo_selection(&state) {
        let unavailable = state
            .product
            .renderer_state()
            .is_ok_and(|renderer| renderer == pm_engine::RendererState::Unavailable);
        let retained_index = state.library.lock().unwrap().current.unwrap_or(index);
        return Ok(SelectPhotoOutcome::Failed {
            failure: SelectionFailure {
                index: if unavailable { retained_index } else { index },
                kind: if unavailable {
                    SelectionFailureKind::RendererUnavailable
                } else {
                    SelectionFailureKind::SelectionRuntime
                },
                message: "renderer must recover before another photo can be selected".into(),
            },
        });
    }
    Ok(
        match select_photo_inner_locked(index, state.clone(), app).await {
            Ok(result) => SelectPhotoOutcome::Selected {
                result: Box::new(result),
            },
            Err(error) => SelectPhotoOutcome::Failed {
                failure: classify_selection_failure(index, error, &state),
            },
        },
    )
}

/// Embedded-preview / downscaled JPEG thumbnail (binary IPC, never JSON).
#[tauri::command]
pub async fn get_thumbnail(path: String) -> Result<tauri::ipc::Response, String> {
    let jpg = tauri::async_runtime::spawn_blocking(move || {
        pm_engine::thumbnail(std::path::Path::new(&path), 320)
    })
    .await
    .map_err(|e| format!("thumb task failed: {e}"))?
    .map_err(|e| format!("{e}"))?;
    Ok(tauri::ipc::Response::new(jpg))
}

fn resolve_active_face(
    active_instance_id: Option<pm_domain::InstanceId>,
    context: Option<&pm_ai::AIContext>,
    legacy_active_face: f32,
) -> f32 {
    let Some(target) = active_instance_id else {
        return legacy_active_face;
    };
    let Some(context) = context else {
        return 255.0;
    };
    let active = context
        .identity_ledger
        .iter()
        .any(|record| record.id == target && record.state == pm_domain::InstanceState::Active);
    if !active {
        return 255.0;
    }
    context
        .faces
        .iter()
        .take(8)
        .position(|face| face.instance_id == Some(target))
        .map_or(255.0, |index| index as f32)
}

/// Atomically persist the current photo's request and stable target.
fn sync_render_target(
    state: &AppState,
    params: &pm_engine::AdjustParams,
    active_instance_id: Option<pm_domain::InstanceId>,
) {
    let mut lib = state.library.lock().unwrap();
    if let Some(i) = lib.current {
        if let Some(entry) = lib.entries.get_mut(i) {
            entry.params = *params;
            entry.active_instance_id = active_instance_id;
        }
    }
}

/// Switch tone curve preset: "linear" | "s" | "fade"
#[tauri::command]
pub async fn set_curve(
    preset: String,
    photo_path: String,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    let curve = pm_engine::CurvePreset::from_str(&preset);
    state
        .product
        .set_curve(curve)
        .map_err(|error| format!("halide curve preset upload failed: {error:#}"))?;
    Ok(())
}

/// Upload custom tone-curve control points for one channel (0=master,1=R,2=G,3=B).
#[tauri::command]
pub async fn set_curve_points(
    channel: u8,
    points: Vec<(f32, f32)>,
    photo_path: String,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    state
        .product
        .set_curve_points(channel, &points)
        .map_err(|error| format!("halide curve upload failed: {error:#}"))?;
    let mut lib = state.library.lock().unwrap();
    if let Some(i) = lib.current {
        if let Some(e) = lib.entries.get_mut(i) {
            e.curves[(channel as usize).min(3)] = points;
        }
    }
    Ok(())
}

/// Headless-friendly startup: PM_OPEN env var preloads a file without the dialog.
#[tauri::command]
pub fn startup_file() -> Option<String> {
    std::env::var("PM_OPEN").ok()
}

/// Headless regression: "k=v,k=v" params applied after load.
#[tauri::command]
pub fn startup_set() -> Option<String> {
    std::env::var("PM_SET").ok()
}

/// Headless regression: initial right tab ("develop" | "local" | "beauty").
#[tauri::command]
pub fn startup_tab() -> Option<String> {
    std::env::var("PM_TAB").ok()
}

/// Headless regression: export current photo to this path right after load.
#[tauri::command]
pub fn startup_export() -> Option<String> {
    std::env::var("PM_EXPORT").ok()
}

/// Headless regression: save project to this path right after load.
#[tauri::command]
pub fn startup_save() -> Option<String> {
    std::env::var("PM_SAVE").ok()
}

fn perf_logging_enabled() -> bool {
    std::env::var("PM_PERF_LOG").ok().is_some_and(|value| {
        matches!(
            value.to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Render one adjusted frame. Returns JPEG bytes via Tauri's binary IPC
/// channel (no JSON serialization of pixel data).
#[tauri::command]
pub async fn render_frame(
    req: RenderRequest,
    width: u32,
    height: u32,
    photo_path: String,
    persist_params: bool,
    active_instance_id: Option<pm_domain::InstanceId>,
    state: State<'_, AppState>,
) -> Result<tauri::ipc::Response, String> {
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    let context = {
        let library = state.library.lock().unwrap();
        library
            .current
            .and_then(|index| library.entries.get(index))
            .and_then(|entry| entry.ai.clone())
    };
    let mut effective = req;
    effective.active_face =
        resolve_active_face(active_instance_id, context.as_ref(), req.active_face);
    let (w, h) = (
        if width == 0 { 1920 } else { width },
        if height == 0 { 1080 } else { height },
    );
    let t_start = std::time::Instant::now();
    if perf_logging_enabled() {
        eprintln!("[perf] render_frame start {w}x{h} persist={persist_params}");
    }
    update_warp(&state, &effective);
    let t_warp = t_start.elapsed();
    let frame = state.product.render_rgba(w, h, &effective).map_err(|e| {
        if perf_logging_enabled() {
            eprintln!("[perf] render_frame error {w}x{h}: {e:#}");
        }
        format!("halide render failed: {e:#}")
    })?;
    let t_render = t_start.elapsed();
    ensure_current_photo(&state, &photo_path)?;
    if persist_params {
        sync_render_target(&state, &req, active_instance_id);
    }
    let (jpeg, _) =
        pm_engine::encode_jpeg(&frame, 90).map_err(|e| format!("encode failed: {e}"))?;
    let t_encode = t_start.elapsed();
    if perf_logging_enabled() {
        eprintln!(
            "[perf] {w}x{h} warp={:.1}ms gpu={:.1}ms render_wait={:.1}ms encode={:.1}ms total={:.1}ms",
            t_warp.as_secs_f64() * 1000.0,
            frame.gpu_ms,
            (t_render - t_warp).as_secs_f64() * 1000.0,
            (t_encode - t_render).as_secs_f64() * 1000.0,
            t_encode.as_secs_f64() * 1000.0,
        );
    }
    Ok(tauri::ipc::Response::new(jpeg))
}

fn white_balance_picker_region(
    x: u32,
    y: u32,
    source_width: u32,
    source_height: u32,
) -> Result<pm_engine::SourceRgbStatisticsRegion, String> {
    if x >= source_width || y >= source_height {
        return Err("white-balance picker is outside the active source".into());
    }
    const EDGE: u32 = 16;
    let origin_x = x.saturating_sub(EDGE / 2);
    let origin_y = y.saturating_sub(EDGE / 2);
    Ok(pm_engine::SourceRgbStatisticsRegion::SourceRoi {
        x: origin_x,
        y: origin_y,
        width: EDGE.min(source_width - origin_x),
        height: EDGE.min(source_height - origin_y),
    })
}

/// Return one parameter-independent scene-linear RGB aggregate from the active Halide source.
#[tauri::command]
pub async fn source_rgb_statistics(
    photo_path: String,
    source_key: String,
    x: Option<u32>,
    y: Option<u32>,
    state: State<'_, AppState>,
) -> Result<SourceRgbStatistics, String> {
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    let absolute_path = absolute_photo_path_string(&photo_path)?;
    if !engine_source_matches(
        state.engine_source.lock().unwrap().as_ref(),
        &absolute_path,
        &source_key,
    ) {
        return Err("white-balance statistics source identity is stale".into());
    }
    let region = match (x, y) {
        (None, None) => pm_engine::SourceRgbStatisticsRegion::WholeSourceAnalysis,
        (Some(x), Some(y)) => {
            let (source_width, source_height) = state
                .product
                .source_size()
                .ok_or_else(|| "no active Halide source".to_owned())?;
            white_balance_picker_region(x, y, source_width, source_height)?
        }
        _ => return Err("white-balance picker coordinates must be supplied together".into()),
    };
    let statistics = state
        .product
        .source_rgb_statistics(region)
        .map_err(|error| format!("source RGB statistics failed: {error:#}"))?;
    ensure_current_photo(&state, &photo_path)?;
    if !engine_source_matches(
        state.engine_source.lock().unwrap().as_ref(),
        &absolute_path,
        &source_key,
    ) {
        return Err("white-balance statistics source changed during analysis".into());
    }
    Ok(SourceRgbStatistics {
        rgb: statistics.rgb,
        samples: statistics.samples,
    })
}

/// Return the renderer lifecycle without requiring the UI to parse error prose.
#[tauri::command]
pub fn renderer_status(state: State<'_, AppState>) -> Result<RendererStatus, String> {
    RendererStatus::current(&state.product)
}

/// Explicitly restart and replay the retained product source after terminal renderer failure.
#[tauri::command]
pub async fn retry_renderer(
    expected_index: usize,
    expected_photo_path: String,
    state: State<'_, AppState>,
) -> Result<RendererStatus, String> {
    let _selection_guard = state.selection_lock.lock().await;
    let identity_matches = {
        let library = state.library.lock().unwrap();
        library.current == Some(expected_index)
            && library
                .entries
                .get(expected_index)
                .is_some_and(|entry| entry.path == expected_photo_path)
    };
    if !identity_matches {
        return Err("renderer retry photo identity changed before recovery".into());
    }
    state
        .product
        .explicit_retry_renderer()
        .map_err(|error| format!("renderer retry failed: {error:#}"))?;
    let status = RendererStatus::current(&state.product)?;
    if status.state != pm_engine::RendererState::Ready {
        return Err(format!(
            "renderer retry completed in unexpected state {:?}",
            status.state
        ));
    }
    Ok(status)
}

#[cfg(test)]
mod renderer_status_tests {
    use super::{
        white_balance_picker_region, RendererStatus, SelectPhotoOutcome, SelectionError,
        SelectionFailure, SelectionFailureKind, SourceRgbStatistics,
    };
    use pm_engine::RendererState;

    #[test]
    fn white_balance_statistics_are_scalar_scene_linear_json() {
        let value = serde_json::to_value(SourceRgbStatistics {
            rgb: [0.125, 0.5, 1.25],
            samples: 64,
        })
        .unwrap();
        assert_eq!(
            value,
            serde_json::json!({ "rgb": [0.125, 0.5, 1.25], "samples": 64 })
        );
    }

    #[test]
    fn white_balance_picker_region_is_bounded_at_source_edges() {
        use pm_engine::SourceRgbStatisticsRegion;
        assert_eq!(
            white_balance_picker_region(0, 0, 100, 80).unwrap(),
            SourceRgbStatisticsRegion::SourceRoi {
                x: 0,
                y: 0,
                width: 16,
                height: 16,
            }
        );
        assert_eq!(
            white_balance_picker_region(99, 79, 100, 80).unwrap(),
            SourceRgbStatisticsRegion::SourceRoi {
                x: 91,
                y: 71,
                width: 9,
                height: 9,
            }
        );
        assert!(white_balance_picker_region(100, 0, 100, 80).is_err());
    }

    #[test]
    fn renderer_status_serializes_exact_kebab_case_lifecycle() {
        let value = serde_json::to_value(RendererStatus {
            state: RendererState::Unavailable,
        })
        .unwrap();
        assert_eq!(value, serde_json::json!({ "state": "unavailable" }));
    }

    #[test]
    fn selection_failure_serializes_as_tagged_typed_outcome() {
        let value = serde_json::to_value(SelectPhotoOutcome::Failed {
            failure: SelectionFailure {
                index: 7,
                kind: SelectionFailureKind::RendererUnavailable,
                message: "retained".into(),
            },
        })
        .unwrap();
        assert_eq!(
            value,
            serde_json::json!({
                "status": "failed",
                "failure": {
                    "index": 7,
                    "kind": "renderer-unavailable",
                    "message": "retained"
                }
            })
        );
    }

    #[test]
    fn selection_error_preserves_source_file_vs_runtime_phase() {
        assert_eq!(
            SelectionError::source_file("decode").kind,
            SelectionFailureKind::SourceFile
        );
        assert_eq!(
            SelectionError::from("sidecar").kind,
            SelectionFailureKind::SelectionRuntime
        );
    }
}

// ---------- project file (.pmp) ----------

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProjectPhoto {
    path: String,
    params: pm_engine::AdjustParams,
    /// legacy single master curve (v1)
    #[serde(default)]
    curve: Vec<(f32, f32)>,
    /// v2: [master, R, G, B]
    #[serde(default)]
    curves: Vec<Vec<(f32, f32)>>,
    /// v2 geometry and identity only; pixel masks and region graphs remain runtime/sidecar data.
    #[serde(default)]
    ai: Option<pm_ai::AIContext>,
    #[serde(default)]
    active_instance_id: Option<pm_domain::InstanceId>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ProjectFile {
    version: u32,
    current: usize,
    photos: Vec<ProjectPhoto>,
}

#[cfg(test)]
mod project_file_tests {
    use super::{
        atomic_write_project, project_photo_curves, sync_save_snapshot, test_temp_dir,
        validate_project_version, ProjectFile, ProjectPhoto,
    };

    fn linear() -> Vec<(f32, f32)> {
        vec![(0.0, 0.0), (1.0, 1.0)]
    }

    #[test]
    fn v1_project_uses_legacy_master_curve_and_default_rgb_curves() {
        let project: ProjectFile = serde_json::from_str(
            r#"{
                "version": 1,
                "current": 0,
                "photos": [{
                    "path": "/tmp/legacy.jpg",
                    "params": {},
                    "curve": [[0.0, 0.1], [1.0, 0.9]]
                }]
            }"#,
        )
        .unwrap();

        assert_eq!(project.version, 1);
        assert!(project.photos[0].ai.is_none());
        assert!(project.photos[0].active_instance_id.is_none());
        assert_eq!(project.photos[0].params.apply_curve, 1.0);
        let curves = project_photo_curves(&project.photos[0]);
        assert_eq!(curves[0], vec![(0.0, 0.1), (1.0, 0.9)]);
        assert_eq!(curves[1], linear());
        assert_eq!(curves[2], linear());
        assert_eq!(curves[3], linear());
    }

    #[test]
    fn v2_roundtrip_preserves_identity_ledger_and_stable_target_without_pixels() {
        let id = pm_domain::InstanceId::from_bytes([4; 16]).unwrap();
        let ai = pm_ai::AIContext {
            faces: Vec::new(),
            poses: Vec::new(),
            model: "fixture".into(),
            source_key: Some("source-a".into()),
            identity_ledger: vec![pm_ai::reconcile::IdentityRecord {
                id,
                state: pm_domain::InstanceState::Retired {
                    reason: pm_domain::InstanceRetirementReason::UserDeleted,
                },
                observation: pm_ai::reconcile::IdentityObservation {
                    face: Some(pm_ai::reconcile::FaceIdentityObservation {
                        bbox: [1.0, 2.0, 3.0, 4.0],
                        keypoints: [[2.0, 3.0]; 5],
                        landmarks: vec![[4.0, 5.0]],
                    }),
                    pose: None,
                },
            }],
        };
        let project = ProjectFile {
            version: 2,
            current: 0,
            photos: vec![ProjectPhoto {
                path: "/tmp/v2.jpg".into(),
                params: pm_engine::AdjustParams::default(),
                curve: Vec::new(),
                curves: crate::linear_curves().to_vec(),
                ai: Some(ai),
                active_instance_id: Some(id),
            }],
        };
        let json = serde_json::to_string(&project).unwrap();
        for forbidden in ["faceRgba", "bodyRgba", "regionGraph", "masks"] {
            assert!(!json.contains(forbidden), "{forbidden} leaked into project");
        }
        let restored: ProjectFile = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.version, 2);
        assert_eq!(restored.photos[0].active_instance_id, Some(id));
        let restored_ai = restored.photos[0].ai.as_ref().unwrap();
        assert_eq!(restored_ai.source_key.as_deref(), Some("source-a"));
        assert_eq!(restored_ai.identity_ledger[0].id, id);
        assert_eq!(
            restored_ai.identity_ledger[0].state,
            pm_domain::InstanceState::Retired {
                reason: pm_domain::InstanceRetirementReason::UserDeleted,
            }
        );
    }

    #[test]
    fn project_version_gate_accepts_v1_v2_and_rejects_future_versions() {
        assert!(validate_project_version(1).is_ok());
        assert!(validate_project_version(2).is_ok());
        assert_eq!(
            validate_project_version(3),
            Err("unsupported project version 3".into())
        );
    }

    #[test]
    fn atomic_project_write_replaces_only_complete_payloads() {
        let directory = test_temp_dir("pm-project-write-");
        let path = directory.path().join("project.pmp");
        atomic_write_project(&path, br#"{"version":1}"#).unwrap();
        atomic_write_project(&path, br#"{"version":2,"photos":[]}"#).unwrap();
        assert_eq!(
            std::fs::read_to_string(path).unwrap(),
            r#"{"version":2,"photos":[]}"#
        );
    }

    #[test]
    fn save_snapshot_only_updates_the_matching_current_photo_and_can_clear_target() {
        let original = pm_domain::InstanceId::from_bytes([1; 16]).unwrap();
        let replacement = pm_domain::InstanceId::from_bytes([2; 16]).unwrap();
        let mut library = crate::Library {
            current: Some(0),
            entries: vec![crate::PhotoEntry {
                path: "/tmp/current.jpg".into(),
                name: "current.jpg".into(),
                params: pm_engine::AdjustParams::default(),
                curves: crate::linear_curves(),
                ai: None,
                active_instance_id: Some(original),
                region_revision: 0,
            }],
        };

        sync_save_snapshot(
            &mut library,
            Some(1),
            Some("/tmp/current.jpg"),
            Some(replacement),
            None,
            None,
        )
        .unwrap();
        assert_eq!(library.entries[0].active_instance_id, Some(original));

        sync_save_snapshot(
            &mut library,
            Some(0),
            Some("/tmp/other.jpg"),
            Some(replacement),
            None,
            None,
        )
        .unwrap();
        assert_eq!(library.entries[0].active_instance_id, Some(original));

        sync_save_snapshot(
            &mut library,
            Some(0),
            Some("/tmp/current.jpg"),
            Some(replacement),
            None,
            None,
        )
        .unwrap();
        assert_eq!(library.entries[0].active_instance_id, Some(replacement));

        sync_save_snapshot(
            &mut library,
            Some(0),
            Some("/tmp/current.jpg"),
            None,
            None,
            None,
        )
        .unwrap();
        assert_eq!(library.entries[0].active_instance_id, None);

        let mut params = pm_engine::AdjustParams::default();
        params.exposure = 1.25;
        let mut curves = crate::linear_curves();
        curves[0] = vec![(0.0, 0.1), (1.0, 0.9)];
        sync_save_snapshot(
            &mut library,
            Some(0),
            Some("/tmp/current.jpg"),
            Some(replacement),
            Some(params),
            Some(curves.to_vec()),
        )
        .unwrap();
        assert_eq!(library.entries[0].params.exposure, 1.25);
        assert_eq!(library.entries[0].curves, curves);
        assert_eq!(library.entries[0].active_instance_id, Some(replacement));
    }

    #[test]
    fn missing_curve_fields_keep_all_channels_linear() {
        let project: ProjectFile = serde_json::from_str(
            r#"{
                "version": 1,
                "current": 0,
                "photos": [{"path": "/tmp/default.jpg", "params": {}}]
            }"#,
        )
        .unwrap();

        assert_eq!(
            project_photo_curves(&project.photos[0]),
            [linear(), linear(), linear(), linear(),]
        );
    }

    #[test]
    fn four_channel_curves_take_precedence_and_invalid_channels_stay_linear() {
        let project: ProjectFile = serde_json::from_str(
            r#"{
                "version": 1,
                "current": 0,
                "photos": [{
                    "path": "/tmp/rgb.jpg",
                    "params": {},
                    "curve": [[0.0, 0.2], [1.0, 0.8]],
                    "curves": [
                        [[0.0, 0.0], [1.0, 0.7]],
                        [[0.0, 0.1]],
                        [[0.0, 0.2], [1.0, 0.8]],
                        [[0.0, 0.3], [1.0, 0.9]]
                    ]
                }]
            }"#,
        )
        .unwrap();

        let curves = project_photo_curves(&project.photos[0]);
        assert_eq!(curves[0], vec![(0.0, 0.0), (1.0, 0.7)]);
        assert_eq!(curves[1], linear());
        assert_eq!(curves[2], vec![(0.0, 0.2), (1.0, 0.8)]);
        assert_eq!(curves[3], vec![(0.0, 0.3), (1.0, 0.9)]);
    }
}

fn validate_project_version(version: u32) -> Result<(), String> {
    if matches!(version, 1 | 2) {
        Ok(())
    } else {
        Err(format!("unsupported project version {version}"))
    }
}

fn project_photo_curves(photo: &ProjectPhoto) -> [Vec<(f32, f32)>; 4] {
    let mut curves = crate::linear_curves();
    if photo.curves.len() == 4 {
        for (channel, points) in photo.curves.iter().enumerate() {
            if points.len() >= 2 {
                curves[channel] = points.clone();
            }
        }
    } else if photo.curve.len() >= 2 {
        curves[0] = photo.curve.clone();
    }
    curves
}

fn sync_save_snapshot(
    library: &mut crate::Library,
    current_index: Option<usize>,
    photo_path: Option<&str>,
    active_instance_id: Option<pm_domain::InstanceId>,
    params: Option<pm_engine::AdjustParams>,
    curves: Option<Vec<Vec<(f32, f32)>>>,
) -> Result<(), String> {
    let curves = match curves {
        Some(curves) => {
            if curves.len() != 4
                || curves.iter().any(|points| {
                    points.len() < 2 || points.iter().any(|(x, y)| !x.is_finite() || !y.is_finite())
                })
            {
                return Err("save snapshot must contain four valid curves".into());
            }
            Some(
                curves
                    .try_into()
                    .map_err(|_| "save snapshot must contain four curves")?,
            )
        }
        None => None,
    };
    let (Some(current_index), Some(photo_path)) = (current_index, photo_path) else {
        return Ok(());
    };
    if library.current != Some(current_index) {
        return Ok(());
    }
    let Some(entry) = library
        .entries
        .get_mut(current_index)
        .filter(|entry| entry.path == photo_path)
    else {
        return Ok(());
    };
    entry.active_instance_id = active_instance_id;
    if let Some(params) = params {
        entry.params = params;
    }
    if let Some(curves) = curves {
        entry.curves = curves;
    }
    Ok(())
}

fn atomic_write_project(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write as _;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQUENCE: AtomicU64 = AtomicU64::new(1);
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|error| format!("mkdir failed: {error}"))?;
    let filename = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("project.pmp");
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temporary = parent.join(format!(".{filename}.tmp-{}-{sequence}", std::process::id()));
    let result = (|| -> std::io::Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temporary, path)?;
        #[cfg(unix)]
        std::fs::File::open(parent)?.sync_all()?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result.map_err(|error| format!("write failed: {error}"))
}

#[tauri::command]
pub fn save_project(
    path: String,
    current_index: Option<usize>,
    photo_path: Option<String>,
    active_instance_id: Option<pm_domain::InstanceId>,
    params: Option<pm_engine::AdjustParams>,
    curves: Option<Vec<Vec<(f32, f32)>>>,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let proj = {
        let mut lib = state.library.lock().unwrap();
        sync_save_snapshot(
            &mut lib,
            current_index,
            photo_path.as_deref(),
            active_instance_id,
            params,
            curves,
        )?;
        ProjectFile {
            version: 2,
            current: lib.current.unwrap_or(0),
            photos: lib
                .entries
                .iter()
                .map(|e| ProjectPhoto {
                    path: e.path.clone(),
                    params: e.params,
                    curve: Vec::new(),
                    curves: e.curves.to_vec(),
                    ai: e.ai.clone(),
                    active_instance_id: e.active_instance_id,
                })
                .collect(),
        }
    };
    let json = serde_json::to_vec_pretty(&proj).map_err(|e| e.to_string())?;
    atomic_write_project(Path::new(&path), &json)
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadProjectResult {
    pub photos: Vec<PhotoMeta>,
    pub select: Option<SelectResult>,
    pub failure: Option<SelectionFailure>,
}

fn reset_project_runtime(state: &AppState) {
    state.analysis_scheduler.lock().unwrap().invalidate_all();
    state.region_store.lock().unwrap().clear();
    *state.engine_source.lock().unwrap() = None;
}

#[tauri::command]
pub async fn load_project(
    path: String,
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<LoadProjectResult, String> {
    let json = std::fs::read_to_string(&path).map_err(|e| format!("read failed: {e}"))?;
    let proj: ProjectFile =
        serde_json::from_str(&json).map_err(|e| format!("bad project file: {e}"))?;
    validate_project_version(proj.version)?;
    let entries = proj
        .photos
        .iter()
        .map(|p| crate::PhotoEntry {
            name: std::path::Path::new(&p.path)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| p.path.clone()),
            path: p.path.clone(),
            params: p.params,
            ai: p.ai.clone(),
            active_instance_id: p.active_instance_id,
            region_revision: 0,
            curves: project_photo_curves(p),
        })
        .collect();
    let _selection_guard = state.selection_lock.lock().await;
    reset_project_runtime(&state);
    {
        let mut lib = state.library.lock().unwrap();
        lib.entries = entries;
        lib.current = None;
    }
    let photos = {
        let lib = state.library.lock().unwrap();
        lib.entries
            .iter()
            .enumerate()
            .map(|(i, e)| PhotoMeta {
                index: i,
                path: e.path.clone(),
                name: e.name.clone(),
            })
            .collect::<Vec<_>>()
    };
    let mut failure = None;
    let select = if photos.is_empty() {
        None
    } else {
        let idx = proj.current.min(photos.len() - 1);
        match select_photo_inner_locked(idx, state.clone(), app.clone()).await {
            Ok(s) => Some(s),
            Err(error) => {
                state.library.lock().unwrap().current = Some(idx);
                failure = Some(classify_selection_failure(idx, error, &state));
                None
            }
        }
    };
    Ok(LoadProjectResult {
        photos,
        select,
        failure,
    })
}

fn lib_len(state: &AppState) -> usize {
    state.library.lock().unwrap().entries.len()
}

// ---------- project home (list / create) ----------

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ProjectSummary {
    pub path: String,
    pub name: String,
    pub photo_count: usize,
    pub mtime_ms: u64,
    pub cover_path: Option<String>,
}

fn projects_dir() -> Result<std::path::PathBuf, String> {
    let home = std::env::var("HOME").map_err(|_| "no HOME")?;
    let dir = std::path::Path::new(&home).join("PixelMaster");
    std::fs::create_dir_all(&dir).map_err(|e| format!("mkdir failed: {e}"))?;
    Ok(dir)
}

/// Scan ~/PixelMaster for .pmp files.
#[tauri::command]
pub fn list_projects() -> Result<Vec<ProjectSummary>, String> {
    let dir = projects_dir()?;
    let mut out = Vec::new();
    let rd = std::fs::read_dir(&dir).map_err(|e| e.to_string())?;
    for e in rd.flatten() {
        let p = e.path();
        if p.extension().and_then(|s| s.to_str()) != Some("pmp") {
            continue;
        }
        let Ok(json) = std::fs::read_to_string(&p) else {
            continue;
        };
        let Ok(proj) = serde_json::from_str::<ProjectFile>(&json) else {
            continue;
        };
        if validate_project_version(proj.version).is_err() {
            continue;
        }
        let mtime_ms = e
            .metadata()
            .and_then(|m| m.modified())
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        out.push(ProjectSummary {
            name: p
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
            path: p.to_string_lossy().into_owned(),
            photo_count: proj.photos.len(),
            mtime_ms,
            cover_path: proj.photos.first().map(|ph| ph.path.clone()),
        });
    }
    out.sort_by(|a, b| b.mtime_ms.cmp(&a.mtime_ms));
    Ok(out)
}

/// Create a new empty project under ~/PixelMaster/<name>.pmp (unique-ified).
#[tauri::command]
pub async fn new_project(name: String, state: State<'_, AppState>) -> Result<String, String> {
    let dir = projects_dir()?;
    let base: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || " -_".contains(c) {
                c
            } else {
                '_'
            }
        })
        .collect();
    let base = if base.trim().is_empty() {
        "未命名".into()
    } else {
        base.trim().to_string()
    };
    let mut path = dir.join(format!("{base}.pmp"));
    for i in 2..1000 {
        if !path.exists() {
            break;
        }
        path = dir.join(format!("{base}-{i}.pmp"));
    }
    {
        let _selection_guard = state.selection_lock.lock().await;
        reset_project_runtime(&state);
        let mut lib = state.library.lock().unwrap();
        lib.entries.clear();
        lib.current = None;
    }
    let path = path.to_string_lossy().into_owned();
    save_project(path.clone(), None, None, None, None, None, state)?;
    Ok(path)
}

/// Remove a photo from the project. Returns the updated list and the
/// newly selected photo (nearest index), tolerating decode failures.
#[tauri::command]
pub async fn remove_photo(
    index: usize,
    expected_photo_path: String,
    state: State<'_, AppState>,
    app: AppHandle,
) -> Result<LoadProjectResult, String> {
    let _selection_guard = state.selection_lock.lock().await;
    {
        let matches_expected_photo = state
            .library
            .lock()
            .unwrap()
            .entries
            .get(index)
            .is_some_and(|entry| entry.path == expected_photo_path);
        if !matches_expected_photo {
            return Err("photo changed before removal".into());
        }
        reset_project_runtime(&state);
        let mut lib = state.library.lock().unwrap();
        lib.entries.remove(index);
        lib.current = None;
    }
    let photos = {
        let lib = state.library.lock().unwrap();
        lib.entries
            .iter()
            .enumerate()
            .map(|(i, e)| PhotoMeta {
                index: i,
                path: e.path.clone(),
                name: e.name.clone(),
            })
            .collect::<Vec<_>>()
    };
    let mut failure = None;
    let select = if photos.is_empty() {
        None
    } else {
        let idx = index.min(photos.len() - 1);
        match select_photo_inner_locked(idx, state.clone(), app.clone()).await {
            Ok(s) => Some(s),
            Err(error) => {
                state.library.lock().unwrap().current = Some(idx);
                failure = Some(classify_selection_failure(idx, error, &state));
                None
            }
        }
    };
    Ok(LoadProjectResult {
        photos,
        select,
        failure,
    })
}

/// 液化锚点：从当前照片的 landmarks + 液化参数构建，写入引擎 storage buffer，
/// 并同步到产品 Halide Geometry sidecar。
fn update_warp(state: &AppState, p: &pm_engine::AdjustParams) {
    let lp = pm_ai::warp::LiquifyParams {
        face_slim: p.face_slim,
        face_small: p.face_small,
        v_face: p.v_face,
        chin_len: p.chin_len,
        chin_sharp: p.chin_sharp,
        eye_size: p.eye_size,
        eye_dist: p.eye_dist,
        nose_size: p.nose_size,
        mouth_size: p.mouth_size,
        mouth_width: p.mouth_width,
    };
    if !lp.any_active() {
        let _ = state.product.set_geometry_anchors(&[]);
        return;
    }
    let Some((sw, sh)) = state.product.source_size() else {
        return;
    };
    let lib = state.library.lock().unwrap();
    let Some(ai) = lib
        .current
        .and_then(|i| lib.entries.get(i))
        .and_then(|e| e.ai.clone())
    else {
        return;
    };
    drop(lib);
    let mut faces: Vec<[[f32; 4]; 64]> = Vec::new();
    for (face_index, face) in ai.faces.iter().take(8).enumerate() {
        let selected = p.active_face < -0.5 || face_index as f32 == p.active_face;
        let pairs = if selected {
            pm_ai::warp::build_anchors(face, &lp)
        } else {
            Vec::new()
        };
        if selected && std::env::var("PM_AI_DEBUG").is_ok() {
            let max_d = pairs
                .iter()
                .map(|(o, t)| (t[0] - o[0]).hypot(t[1] - o[1]))
                .fold(0.0f32, f32::max);
            eprintln!(
                "[warp] face={} anchors={} max_disp={:.1}px",
                faces.len(),
                pairs.len(),
                max_d
            );
        }
        let mut arr = [[0.0f32; 4]; 64];
        for (i, (o, t)) in pairs.iter().take(64).enumerate() {
            arr[i] = [
                o[0] / sw as f32,
                o[1] / sh as f32,
                t[0] / sw as f32,
                t[1] / sh as f32,
            ];
        }
        faces.push(arr);
    }
    if let Err(error) = state.product.set_geometry_anchors(&faces) {
        eprintln!("[warp] halide geometry upload failed: {error:#}");
    }
}

fn remap_body_slots(body_slots: &mut [i32; 4], face_index: usize) {
    for index in body_slots {
        if *index == face_index as i32 {
            *index = -1;
        } else if *index > face_index as i32 {
            *index -= 1;
        }
    }
}

fn remove_face_and_remap(
    context: &mut pm_ai::AIContext,
    face_index: usize,
    body_slots: &mut [i32; 4],
) -> bool {
    if face_index >= context.faces.len() {
        return false;
    }
    context.faces.remove(face_index);
    for pose in &mut context.poses {
        match pose.face_index {
            Some(index) if index == face_index => pose.face_index = None,
            Some(index) if index > face_index => pose.face_index = Some(index - 1),
            _ => {}
        }
    }
    remap_body_slots(body_slots, face_index);
    true
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FaceDeleteMutation {
    Unchanged,
    Removed {
        deleted_instance_id: Option<pm_domain::InstanceId>,
    },
}

fn remove_stable_face_and_pose(
    context: &mut pm_ai::AIContext,
    face_index: usize,
    deleted_instance_id: pm_domain::InstanceId,
) {
    context.faces.remove(face_index);
    context.poses.retain_mut(|pose| {
        if pose.instance_id == Some(deleted_instance_id) || pose.face_index == Some(face_index) {
            return false;
        }
        if pose.face_index.is_some_and(|index| index > face_index) {
            pose.face_index = pose.face_index.map(|index| index - 1);
        }
        true
    });
}

fn delete_face_from_context(
    context: &mut pm_ai::AIContext,
    face_index: usize,
    expected_instance_id: Option<pm_domain::InstanceId>,
) -> Result<FaceDeleteMutation, String> {
    let Some(expected_id) = expected_instance_id else {
        let mut legacy_slots = [-1; 4];
        return Ok(
            if remove_face_and_remap(context, face_index, &mut legacy_slots) {
                FaceDeleteMutation::Removed {
                    deleted_instance_id: None,
                }
            } else {
                FaceDeleteMutation::Unchanged
            },
        );
    };

    let face = context.faces.get(face_index).ok_or_else(|| {
        format!("face index {face_index} is out of range for stable identity deletion")
    })?;
    if face.instance_id != Some(expected_id) {
        return Err(format!(
            "face identity mismatch at index {face_index}: expected {expected_id}, found {}",
            face.instance_id
                .map_or_else(|| "none".into(), |id| id.to_string())
        ));
    }

    let mut next = context.clone();
    remove_stable_face_and_pose(&mut next, face_index, expected_id);
    let retired = pm_ai::reconcile::mark_user_deleted(&mut next, expected_id)
        .map_err(|error| format!("identity ledger invalid: {error}"))?;
    if !retired {
        return Err("face identity is not active in the ledger".into());
    }
    *context = next;
    Ok(FaceDeleteMutation::Removed {
        deleted_instance_id: Some(expected_id),
    })
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct DeleteFaceResult {
    pub revision: u64,
    pub ai: pm_ai::AIContext,
    pub active_instance_id: Option<pm_domain::InstanceId>,
}

/// Delete a detected face from a photo's AIContext.
#[tauri::command]
pub async fn delete_face(
    photo: usize,
    face: usize,
    photo_path: String,
    expected_revision: u64,
    expected_instance_id: Option<pm_domain::InstanceId>,
    state: State<'_, AppState>,
) -> Result<DeleteFaceResult, String> {
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    let absolute_path = absolute_photo_path_string(&photo_path)?;
    let (path, faces, context, deleted_instance_id, result) = {
        let mut library = state.library.lock().unwrap();
        if library.current != Some(photo) {
            return Err("照片已切换，请重试".into());
        }
        let entry = library.entries.get_mut(photo).ok_or("no such photo")?;
        if entry.path != photo_path {
            return Err("照片已切换，请重试".into());
        }
        if entry.region_revision != expected_revision {
            return Err("人脸状态已更新，请重试".into());
        }
        let context = entry.ai.as_mut().ok_or("no ai context")?;
        let mutation = delete_face_from_context(context, face, expected_instance_id)?;
        let FaceDeleteMutation::Removed {
            deleted_instance_id,
        } = mutation
        else {
            return Ok(DeleteFaceResult {
                revision: entry.region_revision,
                ai: context.clone(),
                active_instance_id: entry.active_instance_id,
            });
        };
        entry.region_revision = entry.region_revision.wrapping_add(1).max(1);
        let context = context.clone();
        let result = DeleteFaceResult {
            revision: entry.region_revision,
            ai: context.clone(),
            active_instance_id: entry.active_instance_id,
        };
        (
            entry.path.clone(),
            context.faces.clone(),
            context,
            deleted_instance_id,
            result,
        )
    };
    state
        .analysis_scheduler
        .lock()
        .unwrap()
        .invalidate_path(&absolute_path);

    let updated = state.region_store.lock().unwrap().remap_deleted_face(
        &path,
        face,
        deleted_instance_id,
        Some(&context),
    );
    let _ = faces;
    if let Some(snapshot) = updated.as_ref() {
        if let Err(error) = upload_product_face_mask(&state, &snapshot.masks) {
            eprintln!("[region] product face mask upload failed: {error}");
        }
        if let Err(error) = upload_product_local_mask(&state, &snapshot.masks) {
            eprintln!("[region] product local mask upload failed: {error}");
        }
    }
    Ok(result)
}

#[cfg(test)]
mod analysis_contract_tests {
    use super::*;
    use pm_domain::{
        CoordinateSpace, RegionExtent, RegionId, RegionKind, RegionNode, RegionProvenance,
        RegionState,
    };

    fn context(model: &str) -> pm_ai::AIContext {
        pm_ai::AIContext {
            faces: Vec::new(),
            poses: Vec::new(),
            model: model.into(),
            source_key: None,
            identity_ledger: Vec::new(),
        }
    }

    fn masks() -> RuntimeMasks {
        RuntimeMasks::from_analysis_with_source(
            6000,
            4000,
            2,
            1,
            Some(vec![1; 8]),
            RegionState::Empty,
            Some(vec![1; 8]),
            RegionState::Empty,
            1,
            [-1; 4],
        )
    }

    fn identity_context(id: pm_domain::InstanceId) -> pm_ai::AIContext {
        pm_ai::AIContext {
            faces: vec![pm_ai::Face {
                bbox: [0.0, 0.0, 10.0, 10.0],
                score: 1.0,
                kps: [[0.0; 2]; 5],
                landmarks: Vec::new(),
                skin_tone: [0.5; 3],
                regions: None,
                person_id: Some(0),
                instance_id: Some(id),
            }],
            poses: Vec::new(),
            model: "identity-fixture".into(),
            source_key: Some("source-a".into()),
            identity_ledger: vec![pm_ai::reconcile::IdentityRecord {
                id,
                state: pm_domain::InstanceState::Active,
                observation: pm_ai::reconcile::IdentityObservation {
                    face: None,
                    pose: None,
                },
            }],
        }
    }

    fn identity_masks() -> RuntimeMasks {
        RuntimeMasks::from_analysis_with_source(
            6000,
            4000,
            2,
            1,
            Some(vec![1; 8]),
            RegionState::Empty,
            Some(vec![1; 8]),
            RegionState::Empty,
            2,
            [0, -1, -1, -1],
        )
    }

    fn custom_node(id: u64, kind: RegionKind, parent: RegionId, producer: &str) -> RegionNode {
        RegionNode {
            id: RegionId(id),
            kind,
            coordinate_space: CoordinateSpace::SourcePixels,
            extent: RegionExtent {
                x: 0,
                y: 0,
                width: 6000,
                height: 4000,
            },
            provenance: RegionProvenance {
                producer: producer.into(),
                revision: "stable-v9".into(),
                schema_version: 9,
            },
            state: RegionState::Empty,
            owner: None,
            parents: vec![parent],
        }
    }

    #[test]
    fn engine_publication_gate_rejects_same_path_replacement_source_key() {
        let identity = EngineSourceIdentity {
            absolute_path: "/photos/a.jpg".into(),
            source_key: "a1".into(),
        };
        assert!(engine_source_matches(
            Some(&identity),
            "/photos/a.jpg",
            "a1"
        ));
        assert!(!engine_source_matches(
            Some(&identity),
            "/photos/a.jpg",
            "a2"
        ));
        assert!(!engine_source_matches(
            Some(&identity),
            "/photos/b.jpg",
            "a1"
        ));
    }

    #[test]
    fn project_context_wins_over_derived_sidecar_context() {
        assert_eq!(
            preferred_hydrated_context(Some(context("project")), Some(context("sidecar")))
                .unwrap()
                .model,
            "project"
        );
        assert_eq!(
            preferred_hydrated_context(None, Some(context("sidecar")))
                .unwrap()
                .model,
            "sidecar"
        );
    }

    #[test]
    fn analysis_decision_forces_full_analysis_and_refresh_for_stale_or_missing_geometry() {
        let masks = masks();
        let snapshot = LoadedRegionSnapshot {
            source_key: "source-a".into(),
            geometry_state: RegionState::Stale,
            ai_context: None,
            previous_identity_context: None,
            graph: describe_regions(&masks),
            masks: masks.clone(),
        };
        let stale = region_analysis_decision(Some(&snapshot), None, "source-a");
        assert_eq!(
            stale,
            RegionAnalysisDecision {
                analyze_photo: true,
                refresh_face: true,
                refresh_body: true,
            }
        );
        assert_eq!(
            region_analysis_decision(None, Some(&context("project")), "source-a"),
            RegionAnalysisDecision {
                analyze_photo: true,
                refresh_face: true,
                refresh_body: true,
            }
        );

        let replacement = RuntimeMasks::from_analysis_with_source(
            6000,
            4000,
            2,
            1,
            Some(vec![9; 8]),
            RegionState::Empty,
            Some(vec![9; 8]),
            RegionState::Empty,
            1,
            [-1; 4],
        );
        let merged = merge_refreshed_artifacts(masks, replacement.clone(), true, true);
        assert_eq!(merged.face_rgba, replacement.face_rgba);
        assert_eq!(merged.body_rgba, replacement.body_rgba);
    }

    #[test]
    fn project_sidecar_identity_mismatch_refreshes_body_and_finishes_with_project_owner() {
        let project_id = pm_domain::InstanceId::from_bytes([1; 16]).unwrap();
        let sidecar_id = pm_domain::InstanceId::from_bytes([2; 16]).unwrap();
        let project = identity_context(project_id);
        let sidecar = identity_context(sidecar_id);
        let masks = identity_masks();
        let sidecar_graph = describe_regions_with_context(&masks, Some(&sidecar));
        let snapshot = LoadedRegionSnapshot {
            source_key: "source-a".into(),
            geometry_state: RegionState::Ready {
                coverage: pm_domain::CoverageSummary::Unknown,
            },
            ai_context: Some(sidecar),
            previous_identity_context: None,
            masks: masks.clone(),
            graph: sidecar_graph.clone(),
        };

        let decision = region_analysis_decision(Some(&snapshot), Some(&project), "source-a");
        assert!(!decision.analyze_photo);
        assert!(!decision.refresh_face);
        assert!(decision.refresh_body);
        assert!(region_bundle_needs_analysis(
            Some(&project),
            &masks,
            &sidecar_graph,
            "source-a"
        ));

        let refreshed = describe_regions_with_context(&masks, Some(&project));
        let merged = merge_refreshed_graph(sidecar_graph, refreshed, false, true).unwrap();
        let adapted = runtime_masks_for_context(&masks, &merged, Some(&project));
        assert_eq!(merged.instances.len(), 1);
        assert_eq!(merged.instances[0].id, project_id);
        assert_eq!(
            merged
                .nodes
                .iter()
                .find(|node| node.id == RegionId(20))
                .and_then(|node| node.owner),
            Some(project_id)
        );
        assert_eq!(adapted.body_slot_face_indices, [0, -1, -1, -1]);
    }

    #[test]
    fn project_deletion_reopen_overlays_state_without_analysis_or_body_rewrite() {
        let deleted = pm_domain::InstanceId::from_bytes([1; 16]).unwrap();
        let survivor = pm_domain::InstanceId::from_bytes([2; 16]).unwrap();
        let mut sidecar = identity_context(deleted);
        let mut survivor_face = sidecar.faces[0].clone();
        survivor_face.instance_id = Some(survivor);
        sidecar.faces.push(survivor_face);
        sidecar
            .identity_ledger
            .push(pm_ai::reconcile::IdentityRecord {
                id: survivor,
                state: pm_domain::InstanceState::Active,
                observation: pm_ai::reconcile::IdentityObservation {
                    face: None,
                    pose: None,
                },
            });
        sidecar.identity_ledger.sort_by_key(|record| record.id);

        let mut project = sidecar.clone();
        project.faces.remove(0);
        project
            .identity_ledger
            .iter_mut()
            .find(|record| record.id == deleted)
            .unwrap()
            .state = pm_domain::InstanceState::Retired {
            reason: pm_domain::InstanceRetirementReason::UserDeleted,
        };
        assert!(identity_context_is_complete(&project, "source-a"));

        let mut masks = identity_masks();
        masks.body_slot_face_indices = [0, 1, -1, -1];
        let graph = describe_regions_with_context(&masks, Some(&sidecar));
        let snapshot = LoadedRegionSnapshot {
            source_key: "source-a".into(),
            geometry_state: RegionState::Ready {
                coverage: pm_domain::CoverageSummary::Unknown,
            },
            ai_context: Some(sidecar),
            previous_identity_context: None,
            masks: masks.clone(),
            graph: graph.clone(),
        };

        assert!(identity_lineage_matches(&graph, &project));
        assert!(!region_bundle_needs_analysis(
            Some(&project),
            &masks,
            &graph,
            "source-a"
        ));
        let decision = region_analysis_decision(Some(&snapshot), Some(&project), "source-a");
        assert_eq!(
            decision,
            RegionAnalysisDecision {
                analyze_photo: false,
                refresh_face: false,
                refresh_body: false,
            }
        );

        let (adapted, overlaid) =
            project_display_region_bundle(&masks, &graph, &project, "source-a", true).unwrap();
        assert_eq!(adapted.body_slot_face_indices, [-1, 0, -1, -1]);
        assert_eq!(adapted.body_rgba, masks.body_rgba);
        assert!(overlaid
            .nodes
            .iter()
            .all(|node| node.owner != Some(deleted)));
        assert_eq!(
            overlaid
                .nodes
                .iter()
                .find(|node| node.id == RegionId(21))
                .and_then(|node| node.owner),
            Some(survivor)
        );
        validate_region_identity(&overlaid, &adapted, Some(&project), "source-a").unwrap();
    }

    #[test]
    fn completion_payload_is_parameter_only() {
        let value = serde_json::to_value(AnalysisCompletedPayload {
            index: 3,
            photo_path: "relative/a.jpg".into(),
            source_key: "source-a".into(),
            revision: 7,
            ai: context("fixture"),
        })
        .unwrap();
        let keys = value
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect::<Vec<_>>();
        assert_eq!(keys, ["ai", "index", "photoPath", "revision", "sourceKey"]);
        let json = value.to_string();
        assert!(!json.contains("rgba"));
        assert!(!json.contains("pixels"));
        assert!(!json.contains("mask"));
    }

    #[test]
    fn bilinear_proxy_covers_source_endpoints_and_blends_interior() {
        let mut pixels_f16 = Vec::with_capacity(1025 * 8);
        for x in 0..1025u32 {
            let red = if x == 513 { 1.0 } else { 0.0 };
            for value in [red, 0.0, 0.0, 1.0] {
                pixels_f16.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
            }
        }
        let decoded = pm_engine::DecodedImage {
            width: 1025,
            height: 1,
            pixels_f16,
            encoding: pm_engine::SourceEncoding::GammaSrgb,
            as_shot_wb: None,
            format: "fixture".into(),
            exif: Default::default(),
        };
        let proxy = analysis_proxy(&decoded).unwrap();
        assert_eq!(proxy.dimensions(), (1024, 1));
        assert_eq!(proxy.get_pixel(0, 0)[0], 0);
        assert_eq!(proxy.get_pixel(1023, 0)[0], 0);
        assert!((120..=136).contains(&proxy.get_pixel(512, 0)[0]));
    }

    #[test]
    fn analysis_proxy_encodes_linear_sources_to_display_srgb() {
        let mut pixels_f16 = Vec::with_capacity(8);
        for value in [0.25, 0.25, 0.25, 1.0] {
            pixels_f16.extend_from_slice(&half::f16::from_f32(value).to_le_bytes());
        }
        let decoded = pm_engine::DecodedImage {
            width: 1,
            height: 1,
            pixels_f16,
            encoding: pm_engine::SourceEncoding::LinearSrgb,
            as_shot_wb: None,
            format: "linear fixture".into(),
            exif: Default::default(),
        };
        let proxy = analysis_proxy(&decoded).unwrap();
        let expected = (pm_engine::linear_to_srgb(0.25) * 255.0).round() as i32;
        for channel in proxy.get_pixel(0, 0).0 {
            assert!((channel as i32 - expected).abs() <= 1);
        }
    }

    #[test]
    fn proxy_transform_uses_independent_endpoint_aligned_axes() {
        let transform = ProxyTransform::new(6000, 4000, 1024, 683);
        assert!((transform.source_x(1023.0) - 5999.0).abs() < 0.001);
        assert!((transform.source_y(682.0) - 3999.0).abs() < 0.001);
        assert_ne!(transform.scale_x, transform.scale_y);

        let mut bbox = [0.0, 0.0, 1023.0, 682.0];
        transform_bbox(
            &mut bbox,
            |value| transform.source_x(value),
            |value| transform.source_y(value),
        );
        assert_eq!(bbox, [0.0, 0.0, 5999.0, 3999.0]);
        transform_bbox(
            &mut bbox,
            |value| transform.proxy_x(value),
            |value| transform.proxy_y(value),
        );
        for (actual, expected) in bbox.into_iter().zip([0.0, 0.0, 1023.0, 682.0]) {
            assert!((actual - expected).abs() < 0.001);
        }
    }

    #[test]
    fn refreshed_graph_preserves_custom_identity_relations_and_provenance() {
        let base = masks();
        let mut canonical = describe_regions(&base);
        let face_custom = custom_node(100, RegionKind::FaceSkin, RegionId(1), "custom-face");
        let body_custom = custom_node(101, RegionKind::BodySkin, RegionId(10), "custom-body");
        canonical.nodes.push(face_custom.clone());
        canonical.nodes.push(body_custom.clone());
        canonical.validate().unwrap();

        let face_merged =
            merge_refreshed_graph(canonical.clone(), describe_regions(&base), true, false).unwrap();
        assert_eq!(
            face_merged.nodes.iter().find(|n| n.id == RegionId(100)),
            Some(&face_custom)
        );
        assert_eq!(
            face_merged.nodes.iter().find(|n| n.id == RegionId(101)),
            Some(&body_custom)
        );

        let body_merged =
            merge_refreshed_graph(canonical, describe_regions(&base), false, true).unwrap();
        assert_eq!(
            body_merged.nodes.iter().find(|n| n.id == RegionId(100)),
            Some(&face_custom)
        );
        assert_eq!(
            body_merged.nodes.iter().find(|n| n.id == RegionId(101)),
            Some(&body_custom)
        );
    }

    #[test]
    fn partial_merge_removes_dangling_parent_links_without_dropping_valid_custom_nodes() {
        let base = masks();
        let mut canonical = describe_regions(&base);
        canonical.nodes.push(custom_node(
            200,
            RegionKind::FaceSkin,
            RegionId(2),
            "custom-dependent",
        ));
        let refreshed = RuntimeMasks::from_analysis_with_source(
            6000,
            4000,
            2,
            1,
            None,
            RegionState::Empty,
            Some(vec![1; 8]),
            RegionState::Empty,
            1,
            [-1; 4],
        );
        let merged =
            merge_refreshed_graph(canonical, describe_regions(&refreshed), true, false).unwrap();
        let custom = merged
            .nodes
            .iter()
            .find(|node| node.id == RegionId(200))
            .unwrap();
        assert!(custom.parents.is_empty());
    }

    #[test]
    fn refreshed_instances_replace_canonical_and_dangling_owner_nodes_are_pruned() {
        let base = masks();
        let old_id = pm_domain::InstanceId::from_bytes([1; 16]).unwrap();
        let new_id = pm_domain::InstanceId::from_bytes([2; 16]).unwrap();
        let mut canonical = describe_regions(&base);
        canonical.schema_version = 2;
        canonical.instances = vec![pm_domain::InstanceNode {
            id: old_id,
            state: pm_domain::InstanceState::Active,
        }];
        let mut owned = custom_node(201, RegionKind::BodySkin, RegionId(10), "owned-custom");
        owned.owner = Some(old_id);
        canonical.nodes.push(owned);
        canonical.nodes.push(custom_node(
            202,
            RegionKind::BodySkin,
            RegionId(201),
            "valid-child",
        ));
        canonical.validate().unwrap();

        let mut refreshed = describe_regions(&base);
        refreshed.schema_version = 2;
        refreshed.instances = vec![
            pm_domain::InstanceNode {
                id: new_id,
                state: pm_domain::InstanceState::Active,
            },
            pm_domain::InstanceNode {
                id: old_id,
                state: pm_domain::InstanceState::Retired {
                    reason: pm_domain::InstanceRetirementReason::NotDetected,
                },
            },
        ];
        let merged = merge_refreshed_graph(canonical, refreshed, false, false).unwrap();
        assert_eq!(merged.instances[0].id, new_id);
        assert!(merged.nodes.iter().all(|node| node.id != RegionId(201)));
        let child = merged
            .nodes
            .iter()
            .find(|node| node.id == RegionId(202))
            .unwrap();
        assert!(child.parents.is_empty());
    }

    #[test]
    fn relative_library_identity_does_not_split_runtime_store_key() {
        let directory = test_temp_dir("pm-relative-root-");
        let file = tempfile::Builder::new()
            .prefix("pm-relative-")
            .suffix(".jpg")
            .tempfile_in(directory.path())
            .unwrap();
        let name = file.path().file_name().unwrap().to_string_lossy();
        let original = format!("./{name}");
        let absolute = absolute_photo_path_string(&original).unwrap();
        assert_ne!(original, absolute);
        let mut store = crate::core::regions::RuntimeRegionStore::default();
        store
            .insert(original.clone(), RuntimeMasks::disabled())
            .unwrap();
        assert!(store.get(&original).is_some());
        assert!(store.get(&absolute).is_none());
    }
}

#[cfg(test)]
mod person_state_tests {
    use super::{
        delete_face_from_context, needs_pose_analysis, remove_face_and_remap, resolve_active_face,
        FaceDeleteMutation,
    };

    fn face(person_id: u8) -> pm_ai::Face {
        pm_ai::Face {
            bbox: [0.0, 0.0, 10.0, 10.0],
            score: 1.0,
            kps: [[0.0; 2]; 5],
            landmarks: Vec::new(),
            skin_tone: [0.7, 0.5, 0.4],
            regions: None,
            person_id: Some(person_id),
            instance_id: None,
        }
    }

    fn pose(person_id: u8, face_index: usize) -> pm_ai::pose::PoseInstance {
        pm_ai::pose::PoseInstance {
            person_id,
            instance_id: None,
            bbox: [0.0, 0.0, 10.0, 20.0],
            score: 1.0,
            keypoints: [[0.0; 3]; 17],
            face_index: Some(face_index),
            reliability: 1.0,
        }
    }

    fn id(value: u8) -> pm_domain::InstanceId {
        pm_domain::InstanceId::from_bytes([value; 16]).unwrap()
    }

    fn identity_context(ids: &[pm_domain::InstanceId]) -> pm_ai::AIContext {
        let mut faces = ids
            .iter()
            .enumerate()
            .map(|(index, id)| {
                let mut face = face(index as u8);
                face.instance_id = Some(*id);
                face
            })
            .collect::<Vec<_>>();
        for (index, face) in faces.iter_mut().enumerate() {
            face.bbox = [index as f32 * 20.0, 0.0, index as f32 * 20.0 + 10.0, 10.0];
        }
        let poses = ids
            .iter()
            .enumerate()
            .map(|(index, id)| {
                let mut pose = pose(index as u8, index);
                pose.instance_id = Some(*id);
                pose
            })
            .collect();
        pm_ai::AIContext {
            faces,
            poses,
            model: "identity-fixture".into(),
            source_key: Some("source-a".into()),
            identity_ledger: ids
                .iter()
                .map(|id| pm_ai::reconcile::IdentityRecord {
                    id: *id,
                    state: pm_domain::InstanceState::Active,
                    observation: pm_ai::reconcile::IdentityObservation {
                        face: None,
                        pose: None,
                    },
                })
                .collect(),
        }
    }

    #[test]
    fn stable_target_resolves_after_reorder_and_missing_or_retired_to_all_disabled() {
        let first = id(1);
        let second = id(2);
        let reordered = identity_context(&[second, first]);
        assert_eq!(
            resolve_active_face(Some(first), Some(&reordered), -1.0),
            1.0
        );
        assert_eq!(
            resolve_active_face(Some(id(9)), Some(&reordered), 0.0),
            255.0
        );
        assert_eq!(resolve_active_face(Some(first), None, 0.0), 255.0);
        assert_eq!(resolve_active_face(None, Some(&reordered), -1.0), -1.0);
        assert_eq!(resolve_active_face(None, Some(&reordered), 1.0), 1.0);

        let mut retired = reordered;
        retired
            .identity_ledger
            .iter_mut()
            .find(|record| record.id == first)
            .unwrap()
            .state = pm_domain::InstanceState::Retired {
            reason: pm_domain::InstanceRetirementReason::UserDeleted,
        };
        assert_eq!(resolve_active_face(Some(first), Some(&retired), 0.0), 255.0);
    }

    #[test]
    fn expected_identity_mismatch_and_out_of_range_are_transactional_errors() {
        let mut context = identity_context(&[id(1), id(2)]);
        let before = serde_json::to_value(&context).unwrap();
        let mismatch = delete_face_from_context(&mut context, 0, Some(id(2))).unwrap_err();
        assert!(mismatch.contains("identity mismatch"));
        assert_eq!(serde_json::to_value(&context).unwrap(), before);

        let out_of_range = delete_face_from_context(&mut context, 9, Some(id(1))).unwrap_err();
        assert!(out_of_range.contains("out of range"));
        assert_eq!(serde_json::to_value(&context).unwrap(), before);
    }

    #[test]
    fn deleting_middle_identity_retires_only_it_and_clears_all_associated_poses() {
        let ids = [id(1), id(2), id(3)];
        let mut context = identity_context(&ids);
        let mut pose_only = pose(9, 0);
        pose_only.instance_id = Some(ids[1]);
        pose_only.face_index = None;
        context.poses.push(pose_only);
        assert_eq!(
            delete_face_from_context(&mut context, 1, Some(ids[1])).unwrap(),
            FaceDeleteMutation::Removed {
                deleted_instance_id: Some(ids[1]),
            }
        );
        assert_eq!(
            context
                .faces
                .iter()
                .map(|face| face.instance_id.unwrap())
                .collect::<Vec<_>>(),
            vec![ids[0], ids[2]]
        );
        assert_eq!(context.poses.len(), 2);
        assert_eq!(context.poses[0].instance_id, Some(ids[0]));
        assert_eq!(context.poses[0].face_index, Some(0));
        assert_eq!(context.poses[1].instance_id, Some(ids[2]));
        assert_eq!(context.poses[1].face_index, Some(1));
        assert_eq!(
            context
                .identity_ledger
                .iter()
                .find(|record| record.id == ids[1])
                .unwrap()
                .state,
            pm_domain::InstanceState::Retired {
                reason: pm_domain::InstanceRetirementReason::UserDeleted,
            }
        );
    }

    #[test]
    fn legacy_delete_keeps_index_only_pose_and_ledger_semantics() {
        let first = id(1);
        let second = id(2);
        let mut context = identity_context(&[first, second]);
        assert_eq!(
            delete_face_from_context(&mut context, 0, None).unwrap(),
            FaceDeleteMutation::Removed {
                deleted_instance_id: None,
            }
        );
        assert_eq!(context.faces.len(), 1);
        assert_eq!(context.poses.len(), 2);
        assert_eq!(context.poses[0].face_index, None);
        assert_eq!(context.poses[0].instance_id, Some(first));
        assert_eq!(context.poses[1].face_index, Some(0));
        assert!(context
            .identity_ledger
            .iter()
            .all(|record| { record.state == pm_domain::InstanceState::Active }));
    }

    #[test]
    fn completed_empty_pose_result_is_not_reinferred() {
        let complete = pm_ai::AIContext {
            faces: Vec::new(),
            poses: Vec::new(),
            model: "scrfd_2.5g+lm106+pose17+person-mask-v3".into(),
            source_key: None,
            identity_ledger: Vec::new(),
        };
        let legacy = pm_ai::AIContext {
            model: "scrfd_2.5g+lm106+skinref-v2".into(),
            ..complete.clone()
        };
        assert!(!needs_pose_analysis(&complete));
        assert!(needs_pose_analysis(&legacy));
    }

    #[test]
    fn deleting_face_remaps_reverse_person_slots_and_pose_indices() {
        let mut context = pm_ai::AIContext {
            faces: vec![face(1), face(0)],
            poses: vec![pose(0, 1), pose(1, 0)],
            model: "pose17".into(),
            source_key: None,
            identity_ledger: Vec::new(),
        };
        let mut slots = [1, 0, -1, -1];
        assert!(remove_face_and_remap(&mut context, 0, &mut slots));
        assert_eq!(context.faces.len(), 1);
        assert_eq!(context.poses[0].face_index, Some(0));
        assert_eq!(context.poses[1].face_index, None);
        assert_eq!(slots, [0, -1, -1, -1]);
    }

    #[test]
    fn deleting_out_of_range_face_leaves_state_unchanged() {
        let mut context = pm_ai::AIContext {
            faces: vec![face(0)],
            poses: vec![pose(0, 0)],
            model: "pose17".into(),
            source_key: None,
            identity_ledger: Vec::new(),
        };
        let before = context.clone();
        let mut slots = [0, -1, -1, -1];
        assert!(!remove_face_and_remap(&mut context, 2, &mut slots));
        assert_eq!(
            serde_json::to_value(context).unwrap(),
            serde_json::to_value(before).unwrap()
        );
        assert_eq!(slots, [0, -1, -1, -1]);
    }
}

// ---------- drag & drop import ----------

const IMG_EXTS: &[&str] = &[
    "arw", "cr2", "cr3", "nef", "nrw", "dng", "orf", "raf", "rw2", "pef", "srw", "x3f", "erf",
    "kdc", "mrw", "raw", "rwl", "iiq", "jpg", "jpeg", "png", "tif", "tiff", "webp",
];

fn collect_images(dir: &std::path::Path, out: &mut Vec<String>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        let mut items: Vec<_> = rd.flatten().collect();
        items.sort_by_key(|e| e.file_name());
        for e in items {
            let p = e.path();
            if p.is_dir() {
                collect_images(&p, out);
            } else if p
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| IMG_EXTS.contains(&s.to_ascii_lowercase().as_str()))
                .unwrap_or(false)
            {
                out.push(p.to_string_lossy().into_owned());
            }
        }
    }
}

/// Expand dropped paths: image files kept, folders scanned recursively.
#[tauri::command]
pub fn expand_paths(paths: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    for p in paths {
        let path = std::path::Path::new(&p);
        if path.is_dir() {
            collect_images(path, &mut out);
        } else if path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| IMG_EXTS.contains(&s.to_ascii_lowercase().as_str()))
            .unwrap_or(false)
        {
            out.push(p);
        }
    }
    out
}

// ---------- export ----------

/// Render the current photo at full source resolution and write a JPEG.
#[tauri::command]
pub async fn export_current(
    path: String,
    quality: u8,
    photo_path: String,
    req: pm_engine::AdjustParams,
    active_instance_id: Option<pm_domain::InstanceId>,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    let context = {
        let lib = state.library.lock().unwrap();
        let i = lib.current.ok_or("nothing to export")?;
        lib.entries.get(i).ok_or("no such photo")?.ai.clone()
    };
    let mut params = req;
    params.active_face =
        resolve_active_face(active_instance_id, context.as_ref(), params.active_face);
    update_warp(&state, &params);
    let product = state.product.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let frame = product
            .export_rgba(&params)
            .map_err(|e| format!("halide tiled export failed: {e:#}"))?;
        let (jpeg, _) = pm_engine::encode_jpeg(&frame, quality.clamp(1, 100))
            .map_err(|e| format!("encode failed: {e}"))?;
        std::fs::write(&path, jpeg).map_err(|e| format!("write failed: {e}"))?;
        Ok::<(), String>(())
    })
    .await
    .map_err(|e| format!("export task failed: {e}"))??;
    ensure_current_photo(&state, &photo_path)?;
    Ok(())
}
