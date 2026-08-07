use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use tauri::State;

use crate::{AppState, RuntimeMasks};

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

fn get_scrfd(state: &AppState) -> Option<std::sync::Arc<Mutex<pm_ai::scrfd::Scrfd>>> {
    let mut guard = state.scrfd.lock().unwrap();
    if guard.is_none() {
        let path = model_path("scrfd_2.5g_bnkps.onnx")?;
        *guard = pm_ai::scrfd::Scrfd::new(&path)
            .ok()
            .map(|d| std::sync::Arc::new(Mutex::new(d)));
    }
    guard.clone()
}

fn get_parser(state: &AppState) -> Option<std::sync::Arc<Mutex<pm_ai::parser::FaceParser>>> {
    let mut guard = state.parser.lock().unwrap();
    if guard.is_none() {
        let path = model_path("face_parsing_resnet18.onnx")?;
        *guard = pm_ai::parser::FaceParser::new(&path)
            .ok()
            .map(|d| std::sync::Arc::new(Mutex::new(d)));
    }
    guard.clone()
}

fn get_body_parser(
    state: &AppState,
) -> Option<std::sync::Arc<Mutex<pm_ai::body_parser::BodyParser>>> {
    let mut guard = state.body_parser.lock().unwrap();
    if guard.is_none() {
        let path = model_path("schp_atr18_int8.onnx")?;
        *guard = pm_ai::body_parser::BodyParser::new(&path)
            .ok()
            .map(|d| std::sync::Arc::new(Mutex::new(d)));
    }
    guard.clone()
}

/// 合成 RGBA 语义 mask：R=皮肤/鼻，G=口腔，B=眼/眉，A=唇(255)/头发(128)。
fn build_mask(state: &AppState, img: &image::RgbImage, faces: &[pm_ai::Face]) -> Option<Vec<u8>> {
    let parser = get_parser(state)?;
    let (aw, ah) = (img.width(), img.height());
    let mut mask = vec![0u8; (aw * ah * 4) as usize];
    let mut any = false;
    for f in faces {
        let Ok(fm) = parser.lock().unwrap().parse(img, &f.bbox) else {
            continue;
        };
        any = true;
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
    any.then_some(mask)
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

fn get_landmark(state: &AppState) -> Option<std::sync::Arc<Mutex<pm_ai::landmark::Landmark106>>> {
    let mut guard = state.landmark.lock().unwrap();
    if guard.is_none() {
        let path = model_path("landmark_2d106.onnx")?;
        *guard = pm_ai::landmark::Landmark106::new(&path)
            .ok()
            .map(|d| std::sync::Arc::new(Mutex::new(d)));
    }
    guard.clone()
}

/// SCRFD 人脸检测（选中照片时运行一次并缓存；编辑期零推理）。
/// 输入为引擎当前源的 ≤1024 渲染图，输出坐标换算回源图像素。
fn analyze_photo(state: &AppState) -> Option<(pm_ai::AIContext, RuntimeMasks)> {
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
    let mut faces = det.lock().unwrap().detect(&img).unwrap_or_default();
    // 语义分割 mask（分析图坐标系，直接上传引擎），同时提取每脸稳定肤色参考。
    let semantic_mask = build_mask(state, &img, &faces);
    if let Some(mask) = semantic_mask.as_ref() {
        for face in &mut faces {
            face.skin_tone = estimate_skin_tone(&img, mask, &face.bbox);
        }
        state.engine.set_mask(aw, ah, mask);
        if std::env::var("PM_AI_DEBUG").is_ok() {
            let _ = image::save_buffer(
                "/tmp/pm_mask.png",
                mask,
                aw,
                ah,
                image::ExtendedColorType::Rgba8,
            );
        }
    } else {
        state.engine.set_mask(1, 1, &[0, 0, 0, 0]);
    }
    // SCHP 全图人体解析：face/arms/legs，shader 再减去 face mask 得到身体皮肤。
    let body_mask =
        get_body_parser(state).and_then(|parser| parser.lock().unwrap().parse(&img).ok());
    if let Some(mask) = body_mask.as_ref() {
        state.engine.set_body_mask(aw, ah, mask);
        if std::env::var("PM_AI_DEBUG").is_ok() {
            let _ = image::save_buffer(
                "/tmp/pm_body_mask.png",
                mask,
                aw,
                ah,
                image::ExtendedColorType::L8,
            );
        }
    } else {
        state.engine.set_body_mask(1, 1, &[0]);
    }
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
    if std::env::var("PM_AI_DEBUG").is_ok() {
        eprintln!(
            "[ai] {} face(s) in {}ms",
            faces.len(),
            t0.elapsed().as_millis()
        );
    }
    Some((
        pm_ai::AIContext {
            faces,
            model: "scrfd_2.5g+lm106+skinref-v2".into(),
        },
        RuntimeMasks {
            width: aw,
            height: ah,
            face_rgba: semantic_mask,
            body_r8: body_mask,
        },
    ))
}

/// Rebuild pixel masks for a cached geometry context after switching photos.
/// Geometry stays cached; masks are uploaded through GPU textures and never JSON.
fn refresh_cached_context(state: &AppState, ai: &mut pm_ai::AIContext) -> Option<RuntimeMasks> {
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
        for v in &mut face.bbox {
            *v /= scale;
        }
    }
    let face_mask = build_mask(state, &img, &analysis_faces);
    if let Some(mask) = face_mask.as_ref() {
        for (face, analysis_face) in ai.faces.iter_mut().zip(&analysis_faces) {
            face.skin_tone = estimate_skin_tone(&img, mask, &analysis_face.bbox);
        }
        state.engine.set_mask(aw, ah, mask);
    } else {
        state.engine.set_mask(1, 1, &[0, 0, 0, 0]);
    }
    let body_mask =
        get_body_parser(state).and_then(|parser| parser.lock().unwrap().parse(&img).ok());
    if let Some(mask) = body_mask.as_ref() {
        state.engine.set_body_mask(aw, ah, mask);
    } else {
        state.engine.set_body_mask(1, 1, &[0]);
    }
    ai.model = "scrfd_2.5g+lm106+skinref-v2".into();
    Some(RuntimeMasks {
        width: aw,
        height: ah,
        face_rgba: face_mask,
        body_r8: body_mask,
    })
}

const MASK_CACHE_CAPACITY: usize = 4;

fn upload_runtime_masks(state: &AppState, masks: &RuntimeMasks) {
    if let Some(face) = masks.face_rgba.as_ref() {
        state.engine.set_mask(masks.width, masks.height, face);
    } else {
        state.engine.set_mask(1, 1, &[0, 0, 0, 0]);
    }
    if let Some(body) = masks.body_r8.as_ref() {
        state.engine.set_body_mask(masks.width, masks.height, body);
    } else {
        state.engine.set_body_mask(1, 1, &[0]);
    }
}

fn cached_runtime_masks(state: &AppState, path: &str) -> Option<Arc<RuntimeMasks>> {
    let mut cache = state.mask_cache.lock().unwrap();
    let position = cache.iter().position(|(key, _)| key == path)?;
    let entry = cache.remove(position)?;
    let masks = entry.1.clone();
    cache.push_back(entry);
    Some(masks)
}

fn cache_runtime_masks(state: &AppState, path: String, masks: RuntimeMasks) {
    let mut cache = state.mask_cache.lock().unwrap();
    if let Some(position) = cache.iter().position(|(key, _)| key == &path) {
        cache.remove(position);
    }
    cache.push_back((path, Arc::new(masks)));
    while cache.len() > MASK_CACHE_CAPACITY {
        cache.pop_front();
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
    state.engine.set_mask(1, 1, &[0, 0, 0, 0]);
    state.engine.set_body_mask(1, 1, &[0]);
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
    let runtime_masks = cached_runtime_masks(&state, &cache_key);
    if let Some(masks) = runtime_masks.as_ref() {
        upload_runtime_masks(&state, masks);
    }
    let ai = match cached {
        Some(mut a) => {
            let context_current = a.model == "scrfd_2.5g+lm106+skinref-v2";
            if runtime_masks.is_none() || !context_current {
                if let Some(masks) = refresh_cached_context(&state, &mut a) {
                    cache_runtime_masks(&state, cache_key.clone(), masks);
                }
            }
            if let Some(e) = state.library.lock().unwrap().entries.get_mut(index) {
                e.ai = Some(a.clone());
            }
            Some(a)
        }
        None => {
            let result = analyze_photo(&state);
            if let Some((a, masks)) = result {
                cache_runtime_masks(&state, cache_key, masks);
                if let Some(e) = state.library.lock().unwrap().entries.get_mut(index) {
                    e.ai = Some(a.clone());
                }
                Some(a)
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
pub fn set_curve(preset: String, state: State<'_, AppState>) -> Result<(), String> {
    state
        .engine
        .set_curve(pm_engine::CurvePreset::from_str(&preset));
    Ok(())
}

/// Upload custom tone-curve control points for one channel (0=master,1=R,2=G,3=B).
#[tauri::command]
pub fn set_curve_points(
    channel: u8,
    points: Vec<(f32, f32)>,
    state: State<'_, AppState>,
) -> Result<(), String> {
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
pub fn render_frame(
    req: RenderRequest,
    width: u32,
    height: u32,
    state: State<'_, AppState>,
) -> Result<tauri::ipc::Response, String> {
    let (w, h) = (
        if width == 0 { 1920 } else { width },
        if height == 0 { 1080 } else { height },
    );
    update_warp(&state, &req);
    let frame = state
        .engine
        .render_rgba(w, h, &req)
        .map_err(|e| format!("render failed: {e}"))?;
    sync_params(&state, &req);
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
                curves: {
                    let mut c = crate::linear_curves();
                    if p.curves.len() == 4 {
                        for i in 0..4 {
                            if p.curves[i].len() >= 2 {
                                c[i] = p.curves[i].clone();
                            }
                        }
                    } else if p.curve.len() >= 2 {
                        c[0] = p.curve.clone(); // legacy master curve
                    }
                    c
                },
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

/// Upload face geometry (normalized uv) for the shader skin mask.
#[tauri::command]
pub fn set_face_data(faces: Vec<[f32; 32]>, state: State<'_, AppState>) -> Result<(), String> {
    state.engine.set_faces(&faces);
    Ok(())
}

/// Delete a detected face from a photo's AIContext.
#[tauri::command]
pub fn delete_face(photo: usize, face: usize, state: State<'_, AppState>) -> Result<(), String> {
    let mut lib = state.library.lock().unwrap();
    let e = lib.entries.get_mut(photo).ok_or("no such photo")?;
    let ai = e.ai.as_mut().ok_or("no ai context")?;
    if face < ai.faces.len() {
        ai.faces.remove(face);
    }
    Ok(())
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
    state: State<'_, AppState>,
) -> Result<(), String> {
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
    Ok(())
}
