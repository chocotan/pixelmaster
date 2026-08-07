use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use tauri::State;

use crate::core::regions::publish_runtime_masks;
use crate::{AppState, RuntimeInpaintAsset, RuntimeInpaintAssets, RuntimeMasks};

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
    pub mip_levels: u32,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SelectResult {
    pub index: usize,
    pub info: SourceInfo,
    pub params: pm_engine::AdjustParams,
    /// 0=master(RGB) 1=R 2=G 3=B
    pub curves: [Vec<(f32, f32)>; 4],
    /// AI 分析结果（无模型时 None）
    pub ai: Option<pm_ai::AIContext>,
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
    engine: Arc<pm_engine::Engine>,
    scrfd: SharedModel<pm_ai::scrfd::Scrfd>,
    landmark: SharedModel<pm_ai::landmark::Landmark106>,
    parser: SharedModel<pm_ai::parser::FaceParser>,
    body_parser: SharedModel<pm_ai::body_parser::BodyParser>,
    pose: SharedModel<pm_ai::pose::PoseEstimator>,
}

impl From<&AppState> for AnalysisResources {
    fn from(state: &AppState) -> Self {
        Self {
            engine: state.engine.clone(),
            scrfd: state.scrfd.clone(),
            landmark: state.landmark.clone(),
            parser: state.parser.clone(),
            body_parser: state.body_parser.clone(),
            pose: state.pose.clone(),
        }
    }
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
) -> ArtifactOutcome<Vec<u8>> {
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

fn runtime_masks_from_artifacts(
    width: u32,
    height: u32,
    face: ArtifactOutcome<Vec<u8>>,
    body: ArtifactOutcome<pm_ai::body_parser::BodyInstances>,
) -> RuntimeMasks {
    let (face_rgba, face_absent_state) = face.into_runtime_parts();
    let (body_instances, body_absent_state) = body.into_runtime_parts();
    let (body_rgba, body_mode, body_slot_face_indices) = match body_instances {
        Some(instances) => {
            let pm_ai::body_parser::BodyInstances {
                rgba,
                slot_face_indices,
                legacy,
            } = instances;
            (Some(rgba), if legacy { 1 } else { 2 }, slot_face_indices)
        }
        None => (None, 0, [-1; 4]),
    };
    RuntimeMasks::from_analysis(
        width,
        height,
        face_rgba,
        face_absent_state,
        body_rgba,
        body_absent_state,
        body_mode,
        body_slot_face_indices,
    )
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

/// SCRFD 人脸检测（选中照片时运行一次并缓存；编辑期零推理）。
/// 输入为引擎当前源的 ≤1024 渲染图，输出坐标换算回源图像素。
fn analyze_photo(state: &AnalysisResources) -> Option<(pm_ai::AIContext, RuntimeMasks)> {
    let det = get_scrfd(state)?;
    let (sw, sh) = state.engine.source_size()?;
    let s = (sw.max(sh) + 1023) / 1024;
    let (aw, ah) = (sw / s, sh / s);
    let frame = state
        .engine
        .render_rgba(
            aw,
            ah,
            &pm_engine::AdjustParams {
                apply_curve: 0.0,
                ..Default::default()
            },
        )
        .ok()?;
    let mut img = image::RgbImage::new(aw, ah);
    for y in 0..ah {
        for x in 0..aw {
            let i = ((y * aw + x) * 4) as usize;
            img.put_pixel(
                x,
                y,
                image::Rgb([frame.rgba[i], frame.rgba[i + 1], frame.rgba[i + 2]]),
            );
        }
    }
    let scale = sw as f32 / aw as f32;
    let t0 = std::time::Instant::now();
    let mut faces = match det.lock().unwrap().detect(&img) {
        Ok(faces) => faces,
        Err(error) => {
            eprintln!("[ai] SCRFD execution failed: {error:#}");
            return None;
        }
    };
    let mut poses = get_pose(state)
        .and_then(|pose| pose.lock().unwrap().detect(&img).ok())
        .unwrap_or_default();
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
    let semantic_mask = build_mask(state, &img, &faces);
    if let Some(mask) = semantic_mask.as_ref() {
        for face in &mut faces {
            face.skin_tone = estimate_skin_tone(&img, mask, &face.bbox);
        }
        if std::env::var("PM_AI_DEBUG").is_ok() {
            let _ = image::save_buffer(
                "/tmp/pm_mask.png",
                mask,
                aw,
                ah,
                image::ExtendedColorType::Rgba8,
            );
        }
    }
    // SCHP 先生成裸露皮肤 union，再由 pose 骨架拆成最多四个人物通道。
    let body_instances = build_body_mask(state, &img).map(|mask| {
        let instances = pm_ai::body_parser::split_body_mask(aw, ah, &mask, &poses, &faces);
        if std::env::var("PM_AI_DEBUG").is_ok() {
            let _ = image::save_buffer(
                "/tmp/pm_body_mask.png",
                &mask,
                aw,
                ah,
                image::ExtendedColorType::L8,
            );
            let _ = image::save_buffer(
                "/tmp/pm_body_instances.png",
                &instances.rgba,
                aw,
                ah,
                image::ExtendedColorType::Rgba8,
            );
        }
        instances
    });
    // 106 关键点（分析图坐标系），随 bbox 一起换算回源图
    if let Some(lmk) = get_landmark(state) {
        let mut lmk = lmk.lock().unwrap();
        for f in faces.iter_mut() {
            f.landmarks = lmk.infer(&img, &f.kps).unwrap_or_default();
            f.regions = pm_ai::derive_regions(f);
        }
    }
    for f in faces.iter_mut() {
        for v in f.bbox.iter_mut() {
            *v *= scale;
        }
        for kp in f.kps.iter_mut() {
            kp[0] *= scale;
            kp[1] *= scale;
        }
        for lp in f.landmarks.iter_mut() {
            lp[0] *= scale;
            lp[1] *= scale;
        }
        if let Some(r) = f.regions.as_mut() {
            for v in r
                .eye_l
                .iter_mut()
                .chain(r.eye_r.iter_mut())
                .chain(r.mouth.iter_mut())
            {
                *v *= scale;
            }
        }
    }
    for pose in &mut poses {
        for value in &mut pose.bbox {
            *value *= scale;
        }
        for keypoint in &mut pose.keypoints {
            keypoint[0] *= scale;
            keypoint[1] *= scale;
        }
    }
    if std::env::var("PM_AI_DEBUG").is_ok() {
        eprintln!(
            "[ai] {} face(s), {} person(s) in {}ms",
            faces.len(),
            poses.len(),
            t0.elapsed().as_millis()
        );
    }
    let masks = runtime_masks_from_artifacts(aw, ah, semantic_mask, body_instances);
    Some((
        pm_ai::AIContext {
            faces,
            poses,
            model: "scrfd_2.5g+lm106+pose17+person-mask-v3".into(),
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
    ai: &mut pm_ai::AIContext,
) -> Option<RuntimeMasks> {
    let Some((sw, sh)) = state.engine.source_size() else {
        return None;
    };
    let s = (sw.max(sh) + 1023) / 1024;
    let (aw, ah) = (sw / s, sh / s);
    let Ok(frame) = state.engine.render_rgba(
        aw,
        ah,
        &pm_engine::AdjustParams {
            apply_curve: 0.0,
            ..Default::default()
        },
    ) else {
        return None;
    };
    let mut img = image::RgbImage::new(aw, ah);
    for y in 0..ah {
        for x in 0..aw {
            let i = ((y * aw + x) * 4) as usize;
            img.put_pixel(
                x,
                y,
                image::Rgb([frame.rgba[i], frame.rgba[i + 1], frame.rgba[i + 2]]),
            );
        }
    }
    let scale = sw as f32 / aw as f32;
    let mut analysis_faces = ai.faces.clone();
    for face in &mut analysis_faces {
        for value in &mut face.bbox {
            *value /= scale;
        }
    }
    let mut analysis_poses = ai.poses.clone();
    if needs_pose_analysis(ai) {
        analysis_poses = get_pose(state)
            .and_then(|pose| pose.lock().unwrap().detect(&img).ok())
            .unwrap_or_default();
        pm_ai::pose::associate_faces(&mut analysis_faces, &mut analysis_poses);
        for (face, analysis_face) in ai.faces.iter_mut().zip(&analysis_faces) {
            face.person_id = analysis_face.person_id;
        }
        ai.poses = analysis_poses.clone();
        for pose in &mut ai.poses {
            for value in &mut pose.bbox {
                *value *= scale;
            }
            for keypoint in &mut pose.keypoints {
                keypoint[0] *= scale;
                keypoint[1] *= scale;
            }
        }
    } else {
        for pose in &mut analysis_poses {
            for value in &mut pose.bbox {
                *value /= scale;
            }
            for keypoint in &mut pose.keypoints {
                keypoint[0] /= scale;
                keypoint[1] /= scale;
            }
        }
    }
    let face_mask = build_mask(state, &img, &analysis_faces);
    if let Some(mask) = face_mask.as_ref() {
        for (face, analysis_face) in ai.faces.iter_mut().zip(&analysis_faces) {
            face.skin_tone = estimate_skin_tone(&img, mask, &analysis_face.bbox);
        }
    }
    let body_instances = build_body_mask(state, &img).map(|mask| {
        pm_ai::body_parser::split_body_mask(aw, ah, &mask, &analysis_poses, &analysis_faces)
    });
    ai.model = "scrfd_2.5g+lm106+pose17+person-mask-v3".into();
    Some(runtime_masks_from_artifacts(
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

fn upload_inpaint_assets(
    engine: &pm_engine::Engine,
    assets: &RuntimeInpaintAssets,
) -> Result<(), String> {
    let patches: Vec<_> = assets
        .assets
        .iter()
        .map(|asset| pm_engine::InpaintPatch {
            rect: asset.rect,
            rgba: asset.rgba.clone(),
        })
        .collect();
    engine
        .set_inpaint_patches(&patches)
        .map_err(|error| format!("上传修复 atlas 失败: {error}"))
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
        let (source_width, source_height) = state.engine.source_size().ok_or("源图未加载")?;
        validate_inpaint_request(&request, source_width, source_height)?;
        let [x, y, width, height] = request.roi;
        let source_image = state
            .engine
            .read_source_roi_rgb8(x, y, width, height)
            .map_err(|error| format!("读取源图 ROI 失败: {error}"))?;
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
            upload_inpaint_assets(&state.engine, &assets)?;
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
    upload_inpaint_assets(&state.engine, &assets)?;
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
        .engine
        .set_inpaint_patches(&[])
        .map_err(|error| format!("清空修复 atlas 失败: {error}"))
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
        });
        out.push(PhotoMeta {
            index: lib.entries.len() - 1,
            path: p,
            name,
        });
    }
    out
}

/// Decode and select a library photo; returns its stored params + curve.
#[tauri::command]
pub async fn select_photo(
    index: usize,
    state: State<'_, AppState>,
) -> Result<SelectResult, String> {
    let _selection_guard = state.selection_lock.lock().await;
    let (path, params, curves) = {
        let mut lib = state.library.lock().unwrap();
        let e = lib.entries.get(index).ok_or("no such photo")?;
        let result = (e.path.clone(), e.params, e.curves.clone());
        // 损坏/丢失照片仍是合法选择：即使解码失败，工程 current
        // 也必须与前端占位项一致，自动保存不能回退到上一张。
        lib.current = Some(index);
        result
    };
    let cache_key = path.clone();
    let img = tauri::async_runtime::spawn_blocking(move || {
        pm_engine::decode_file(std::path::Path::new(&path))
    })
    .await
    .map_err(|e| format!("decode task failed: {e}"))?
    .map_err(|e| format!("{e}"))?;
    let info = SourceInfo {
        width: img.width,
        height: img.height,
        format: img.format.clone(),
        exif: img.exif.clone(),
        mip_levels: 0,
    };
    state.engine.load_source(&img);
    // GPU resources are shared across photos. Analysis must start from the raw
    // current source, never previous-photo faces, anchors or masks.
    state.engine.set_anchors(&[]);
    state.engine.set_faces(&[]);
    publish_runtime_masks(state.engine.as_ref(), &RuntimeMasks::disabled())?;
    if let Some(assets) = cached_inpaint_assets(&state, &cache_key) {
        upload_inpaint_assets(&state.engine, &assets)?;
    }
    for ch in 0..4u8 {
        state.engine.set_curve_points(ch, &curves[ch as usize]);
    }
    let cached = state
        .library
        .lock()
        .unwrap()
        .entries
        .get(index)
        .and_then(|e| e.ai.clone());
    let runtime_masks = state.region_store.lock().unwrap().get(&cache_key);
    if let Some(masks) = runtime_masks.as_ref() {
        publish_runtime_masks(state.engine.as_ref(), masks)?;
    }
    let runtime_masks_completed = runtime_masks
        .as_deref()
        .map_or(false, RuntimeMasks::is_completed_cache_hit);
    let resources = AnalysisResources::from(state.inner());
    let ai = match cached {
        Some(mut context) => {
            let context_current = context.model == "scrfd_2.5g+lm106+pose17+person-mask-v3";
            if !runtime_masks_completed || !context_current {
                let resources = resources.clone();
                let (updated, masks) = tauri::async_runtime::spawn_blocking(move || {
                    let masks = refresh_cached_context(&resources, &mut context);
                    (context, masks)
                })
                .await
                .map_err(|error| format!("AI refresh task failed: {error}"))?;
                context = updated;
                if let Some(masks) = masks {
                    let masks = state
                        .region_store
                        .lock()
                        .unwrap()
                        .insert(cache_key.clone(), masks)?;
                    publish_runtime_masks(state.engine.as_ref(), &masks)?;
                }
            }
            if let Some(entry) = state.library.lock().unwrap().entries.get_mut(index) {
                entry.ai = Some(context.clone());
            }
            Some(context)
        }
        None => {
            let result = tauri::async_runtime::spawn_blocking(move || analyze_photo(&resources))
                .await
                .map_err(|error| format!("AI analysis task failed: {error}"))?;
            if let Some((context, masks)) = result {
                let masks = state
                    .region_store
                    .lock()
                    .unwrap()
                    .insert(cache_key, masks)?;
                publish_runtime_masks(state.engine.as_ref(), &masks)?;
                if let Some(entry) = state.library.lock().unwrap().entries.get_mut(index) {
                    entry.ai = Some(context.clone());
                }
                Some(context)
            } else {
                None
            }
        }
    };
    Ok(SelectResult {
        index,
        info: SourceInfo {
            mip_levels: state.engine.mip_count(),
            ..info
        },
        params,
        curves,
        ai,
    })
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

/// Persist the current photo's params (called implicitly by render_frame).
fn sync_params(state: &AppState, params: &pm_engine::AdjustParams) {
    let mut lib = state.library.lock().unwrap();
    if let Some(i) = lib.current {
        if let Some(e) = lib.entries.get_mut(i) {
            e.params = *params;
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
    state
        .engine
        .set_curve(pm_engine::CurvePreset::from_str(&preset));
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
    state.engine.set_curve_points(channel, &points);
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

/// Headless regression: initial right tab ("beauty" | "develop").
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

/// Render one adjusted frame. Returns JPEG bytes via Tauri's binary IPC
/// channel (no JSON serialization of pixel data).
#[tauri::command]
pub async fn render_frame(
    req: RenderRequest,
    width: u32,
    height: u32,
    photo_path: String,
    persist_params: bool,
    state: State<'_, AppState>,
) -> Result<tauri::ipc::Response, String> {
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    let (w, h) = (
        if width == 0 { 1920 } else { width },
        if height == 0 { 1080 } else { height },
    );
    update_warp(&state, &req);
    let frame = state
        .engine
        .render_rgba(w, h, &req)
        .map_err(|e| format!("render failed: {e}"))?;
    ensure_current_photo(&state, &photo_path)?;
    if persist_params {
        sync_params(&state, &req);
    }
    let (jpeg, _) =
        pm_engine::encode_jpeg(&frame, 90).map_err(|e| format!("encode failed: {e}"))?;
    Ok(tauri::ipc::Response::new(jpeg))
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
    use super::{project_photo_curves, ProjectFile};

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
        assert_eq!(project.photos[0].params.apply_curve, 1.0);
        let curves = project_photo_curves(&project.photos[0]);
        assert_eq!(curves[0], vec![(0.0, 0.1), (1.0, 0.9)]);
        assert_eq!(curves[1], linear());
        assert_eq!(curves[2], linear());
        assert_eq!(curves[3], linear());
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

#[tauri::command]
pub fn save_project(path: String, state: State<'_, AppState>) -> Result<(), String> {
    let lib = state.library.lock().unwrap();
    let proj = ProjectFile {
        version: 1,
        current: lib.current.unwrap_or(0),
        photos: lib
            .entries
            .iter()
            .map(|e| ProjectPhoto {
                path: e.path.clone(),
                params: e.params,
                curve: Vec::new(),
                curves: e.curves.to_vec(),
            })
            .collect(),
    };
    let json = serde_json::to_string_pretty(&proj).map_err(|e| e.to_string())?;
    std::fs::write(&path, json).map_err(|e| format!("write failed: {e}"))
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct LoadProjectResult {
    pub photos: Vec<PhotoMeta>,
    pub select: Option<SelectResult>,
    /// index of the photo that failed to decode (project still opens)
    pub failed_index: Option<usize>,
}

#[tauri::command]
pub async fn load_project(
    path: String,
    state: State<'_, AppState>,
) -> Result<LoadProjectResult, String> {
    let json = std::fs::read_to_string(&path).map_err(|e| format!("read failed: {e}"))?;
    let proj: ProjectFile =
        serde_json::from_str(&json).map_err(|e| format!("bad project file: {e}"))?;
    {
        let mut lib = state.library.lock().unwrap();
        lib.entries = proj
            .photos
            .iter()
            .map(|p| crate::PhotoEntry {
                name: std::path::Path::new(&p.path)
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| p.path.clone()),
                path: p.path.clone(),
                params: p.params,
                ai: None,
                curves: project_photo_curves(p),
            })
            .collect();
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
    let mut failed_index = None;
    let select = if photos.is_empty() {
        None
    } else {
        let idx = proj.current.min(photos.len() - 1);
        match select_photo(idx, state.clone()).await {
            Ok(s) => Some(s),
            Err(_) => {
                // 图片损坏/丢失不阻塞工程打开：占位展示，仍可切换其他照片
                state.library.lock().unwrap().current = Some(idx);
                failed_index = Some(idx);
                None
            }
        }
    };
    Ok(LoadProjectResult {
        photos,
        select,
        failed_index,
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
pub fn new_project(name: String, state: State<'_, AppState>) -> Result<String, String> {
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
        let mut lib = state.library.lock().unwrap();
        lib.entries.clear();
        lib.current = None;
    }
    save_project(path.to_string_lossy().into_owned(), state)?;
    Ok(path.to_string_lossy().into_owned())
}

/// Remove a photo from the project. Returns the updated list and the
/// newly selected photo (nearest index), tolerating decode failures.
#[tauri::command]
pub async fn remove_photo(
    index: usize,
    state: State<'_, AppState>,
) -> Result<LoadProjectResult, String> {
    {
        let mut lib = state.library.lock().unwrap();
        if index >= lib.entries.len() {
            return Err("no such photo".into());
        }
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
    let mut failed_index = None;
    let select = if photos.is_empty() {
        None
    } else {
        let idx = index.min(photos.len() - 1);
        match select_photo(idx, state.clone()).await {
            Ok(s) => Some(s),
            Err(_) => {
                state.library.lock().unwrap().current = Some(idx);
                failed_index = Some(idx);
                None
            }
        }
    };
    Ok(LoadProjectResult {
        photos,
        select,
        failed_index,
    })
}

/// 液化锚点：从当前照片的 landmarks + 液化参数构建，写入引擎 storage buffer。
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
        state.engine.set_anchors(&[]);
        return;
    }
    let Some((sw, sh)) = state.engine.source_size() else {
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
    state.engine.set_anchors(&faces);
}

fn pack_faces_for_engine(faces: &[pm_ai::Face], width: u32, height: u32) -> Vec<[f32; 32]> {
    let (width, height) = (width.max(1) as f32, height.max(1) as f32);
    faces
        .iter()
        .take(8)
        .map(|face| {
            let mut packed = [0.0f32; 32];
            packed[0..4].copy_from_slice(&[
                face.bbox[0] / width,
                face.bbox[1] / height,
                face.bbox[2] / width,
                face.bbox[3] / height,
            ]);
            for (index, keypoint) in face.kps.iter().enumerate() {
                packed[4 + index * 2] = keypoint[0] / width;
                packed[5 + index * 2] = keypoint[1] / height;
            }
            if let Some(regions) = face.regions {
                packed[16..20].copy_from_slice(&[
                    regions.eye_l[0] / width,
                    regions.eye_l[1] / height,
                    regions.eye_l[2] / width,
                    0.0,
                ]);
                packed[20..24].copy_from_slice(&[
                    regions.eye_r[0] / width,
                    regions.eye_r[1] / height,
                    regions.eye_r[2] / width,
                    0.0,
                ]);
                packed[24..28].copy_from_slice(&[
                    regions.mouth[0] / width,
                    regions.mouth[1] / height,
                    regions.mouth[2] / width,
                    regions.mouth[3] / width,
                ]);
            }
            let tone = face.skin_tone;
            if tone
                .iter()
                .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
                && tone.iter().sum::<f32>() > 0.15
            {
                packed[28..32].copy_from_slice(&[tone[0], tone[1], tone[2], 1.0]);
            }
            packed
        })
        .collect()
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

/// Upload face geometry (normalized uv) for the shader skin mask.
#[tauri::command]
pub async fn set_face_data(
    faces: Vec<[f32; 32]>,
    photo_path: String,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    state.engine.set_faces(&faces);
    Ok(())
}

/// Delete a detected face from a photo's AIContext.
#[tauri::command]
pub async fn delete_face(
    photo: usize,
    face: usize,
    photo_path: String,
    state: State<'_, AppState>,
) -> Result<(), String> {
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    let (path, current, faces, removed) = {
        let mut library = state.library.lock().unwrap();
        let current = library.current == Some(photo);
        if !current {
            return Err("照片已切换，请重试".into());
        }
        let entry = library.entries.get_mut(photo).ok_or("no such photo")?;
        let context = entry.ai.as_mut().ok_or("no ai context")?;
        let mut unused_slots = [-1; 4];
        let removed = remove_face_and_remap(context, face, &mut unused_slots);
        (entry.path.clone(), current, context.faces.clone(), removed)
    };
    if !removed {
        return Ok(());
    }

    let updated_masks = state
        .region_store
        .lock()
        .unwrap()
        .remap_deleted_face(&path, face);
    if current {
        if let Some((width, height)) = state.engine.source_size() {
            let packed = pack_faces_for_engine(&faces, width, height);
            state.engine.set_faces(&packed);
        } else {
            state.engine.set_faces(&[]);
        }
        if let Some(masks) = updated_masks.as_ref() {
            publish_runtime_masks(state.engine.as_ref(), masks)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod person_state_tests {
    use super::{needs_pose_analysis, remove_face_and_remap};

    fn face(person_id: u8) -> pm_ai::Face {
        pm_ai::Face {
            bbox: [0.0, 0.0, 10.0, 10.0],
            score: 1.0,
            kps: [[0.0; 2]; 5],
            landmarks: Vec::new(),
            skin_tone: [0.7, 0.5, 0.4],
            regions: None,
            person_id: Some(person_id),
        }
    }

    fn pose(person_id: u8, face_index: usize) -> pm_ai::pose::PoseInstance {
        pm_ai::pose::PoseInstance {
            person_id,
            bbox: [0.0, 0.0, 10.0, 20.0],
            score: 1.0,
            keypoints: [[0.0; 3]; 17],
            face_index: Some(face_index),
            reliability: 1.0,
        }
    }

    #[test]
    fn completed_empty_pose_result_is_not_reinferred() {
        let complete = pm_ai::AIContext {
            faces: Vec::new(),
            poses: Vec::new(),
            model: "scrfd_2.5g+lm106+pose17+person-mask-v3".into(),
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
    state: State<'_, AppState>,
) -> Result<(), String> {
    let _selection_guard = state.selection_lock.lock().await;
    ensure_current_photo(&state, &photo_path)?;
    let params = {
        let lib = state.library.lock().unwrap();
        let i = lib.current.ok_or("nothing to export")?;
        lib.entries.get(i).ok_or("no such photo")?.params
    };
    update_warp(&state, &params);
    let engine = state.engine.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let (sw, sh) = engine.source_size().ok_or("no source loaded")?;
        let frame = engine
            .render_rgba(sw, sh, &params)
            .map_err(|e| format!("render failed: {e}"))?;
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
