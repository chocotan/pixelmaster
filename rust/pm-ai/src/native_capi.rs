//! C ABI for the native Qt analysis session.
//!
//! Calls on one analyzer must be serialized, including geometry and last_error.
//! Input strings/structs are borrowed for the call. Returned handles and buffers
//! are caller-owned; use the matching free function without modifying their fields.
//! Error strings are borrowed until the next call on that analyzer.

use std::ffi::{c_char, CStr, CString};
use std::path::PathBuf;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::time::Instant;

use crate::analysis_cache::{self, AnalysisCacheKey};
use crate::analyzer::{NativePhotoAnalyzer, PhotoAnalysis};
use crate::warp::{self, LiquifyParams};
use crate::AIContext;

#[repr(C)]
pub struct PmAnalyzer {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PmAnalysisResult {
    pub face_count: u32,
    pub person_count: u32,
    pub proxy_width: u32,
    pub proxy_height: u32,
    pub elapsed_ms: f64,
    pub face_mask: *mut u8,
    pub face_mask_len: usize,
    pub local_mask: *mut u8,
    pub local_mask_len: usize,
    /// Packed source-relative ModelScope RGBA patches and count x 4 rects.
    pub retouch_rgba: *mut u8,
    pub retouch_rgba_len: usize,
    pub retouch_rects: *mut u32,
    pub retouch_rects_len: usize,
    /// face_count x 4 normalized (0..1) boxes in source-image space: x0,y0,x1,y1.
    pub face_boxes: *mut f32,
    pub face_boxes_len: usize,
    /// Person slot -> face index, -1 when unused.
    pub slot_faces: [i32; 4],
}

#[repr(C)]
pub struct PmReshape {
    pub face_slim: f32,
    pub face_small: f32,
    pub v_face: f32,
    pub chin_len: f32,
    pub chin_sharp: f32,
    pub eye_size: f32,
    pub eye_dist: f32,
    pub nose_size: f32,
    pub mouth_size: f32,
    pub mouth_width: f32,
    pub body_slim: f32,
}

#[repr(C)]
pub struct PmGeometry {
    pub values: *mut f32,
    pub len: usize,
    pub faces: u32,
}

const _: () = {
    assert!(std::mem::size_of::<PmAnalysisResult>() == 120);
    assert!(std::mem::offset_of!(PmAnalysisResult, face_mask) == 24);
    assert!(std::mem::offset_of!(PmAnalysisResult, slot_faces) == 104);
    assert!(std::mem::size_of::<PmReshape>() == 44);
    assert!(std::mem::size_of::<PmGeometry>() == 24);
};

struct AnalyzerBox {
    analyzer: NativePhotoAnalyzer,
    last_context: Option<(AIContext, u32, u32)>,
    last_error: Option<CString>,
}

fn cstring(message: impl std::fmt::Display) -> CString {
    CString::new(message.to_string()).unwrap_or_else(|_| CString::new("analysis error").unwrap())
}

fn leak_bytes(bytes: Option<Vec<u8>>) -> (*mut u8, usize) {
    let Some(bytes) = bytes.filter(|bytes| !bytes.is_empty()) else {
        return (std::ptr::null_mut(), 0);
    };
    let mut bytes = bytes.into_boxed_slice();
    let pointer = bytes.as_mut_ptr();
    let len = bytes.len();
    std::mem::forget(bytes);
    (pointer, len)
}

fn leak_floats(values: Vec<f32>) -> (*mut f32, usize) {
    if values.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let mut values = values.into_boxed_slice();
    let pointer = values.as_mut_ptr();
    let len = values.len();
    std::mem::forget(values);
    (pointer, len)
}

fn leak_u32(values: Vec<u32>) -> (*mut u32, usize) {
    if values.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let mut values = values.into_boxed_slice();
    let pointer = values.as_mut_ptr();
    let len = values.len();
    std::mem::forget(values);
    (pointer, len)
}

fn pack_retouch_patches(patches: Vec<crate::retouch::RetouchPatch>) -> (Vec<u32>, Vec<u8>) {
    let mut rects = Vec::with_capacity(patches.len() * 4);
    let mut rgba = Vec::new();
    for patch in patches {
        rects.extend_from_slice(&patch.source_rect);
        rgba.extend_from_slice(&patch.rgba);
    }
    (rects, rgba)
}

// Analysis results are persisted through `crate::analysis_cache`, which is
// shared with the N-API and GPUI frontends so every photo is analyzed once.

fn analysis_into_result(analysis: PhotoAnalysis, started: Instant) -> PmAnalysisResult {
    let PhotoAnalysis {
        context,
        source_width,
        source_height,
        proxy_width,
        proxy_height,
        person_count,
        face_mask_rgba,
        local_tone_bank,
        hat_mask: _,
        fine_masks: _,
        retouch_patches,
        slot_faces,
        // Qt builds its own person thumbnails from the face boxes.
        person_previews: _,
        face_flows: _,
        face_smooth_flows: _,
        body_slim_flows: _,
        body_shaping_materials: _,
    } = analysis;
    let face_count = context.faces.len().min(u32::MAX as usize) as u32;
    let mut boxes = Vec::with_capacity(context.faces.len() * 4);
    let (sw, sh) = (source_width as f32, source_height as f32);
    for face in &context.faces {
        boxes.extend_from_slice(&[
            face.bbox[0] / sw,
            face.bbox[1] / sh,
            face.bbox[2] / sw,
            face.bbox[3] / sh,
        ]);
    }
    let (face_boxes, face_boxes_len) = leak_floats(boxes);
    let (face_mask, face_mask_len) = leak_bytes(face_mask_rgba);
    let (local_mask, local_mask_len) = leak_bytes(local_tone_bank);
    let (retouch_rect_values, retouch_rgba_values) = pack_retouch_patches(retouch_patches);
    let (retouch_rects, retouch_rects_len) = leak_u32(retouch_rect_values);
    let (retouch_rgba, retouch_rgba_len) = leak_bytes(Some(retouch_rgba_values));
    PmAnalysisResult {
        face_count,
        person_count,
        proxy_width,
        proxy_height,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        face_mask,
        face_mask_len,
        local_mask,
        local_mask_len,
        retouch_rgba,
        retouch_rgba_len,
        retouch_rects,
        retouch_rects_len,
        face_boxes,
        face_boxes_len,
        slot_faces,
    }
}

unsafe fn analyzer_mut<'a>(handle: *mut PmAnalyzer) -> Option<&'a mut AnalyzerBox> {
    (handle as *mut AnalyzerBox).as_mut()
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> &str {
    payload.downcast_ref::<String>().map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or("unknown Rust panic")
}

unsafe fn guard_analyzer<T>(
    handle: *mut PmAnalyzer,
    operation: impl FnOnce() -> *mut T,
) -> *mut T {
    match catch_unwind(AssertUnwindSafe(operation)) {
        Ok(result) => result,
        Err(payload) => {
            if let Some(analyzer) = analyzer_mut(handle) {
                analyzer.last_context = None;
                analyzer.last_error = Some(cstring(format!("analysis panic: {}", panic_message(&*payload))));
            }
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `models_dir` must be NUL-terminated UTF-8 or NULL. Free the returned handle once.
#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_create(models_dir: *const c_char) -> *mut PmAnalyzer {
    if models_dir.is_null() {
        return std::ptr::null_mut();
    }
    let Ok(directory) = CStr::from_ptr(models_dir).to_str() else {
        return std::ptr::null_mut();
    };
    let directory = PathBuf::from(directory);
    Box::into_raw(Box::new(AnalyzerBox {
        analyzer: NativePhotoAnalyzer::new(directory),
        last_context: None,
        last_error: None,
    })) as *mut PmAnalyzer
}

/// # Safety
/// `handle` must be live, caller-owned, and idle, or NULL; do not free twice.
#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_free(handle: *mut PmAnalyzer) {
    // Dropping a loaded analyzer also calls ORT; never unwind across the C ABI.
    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle as *mut AnalyzerBox));
        }
    })) {
        eprintln!("[pm-ai] analyzer free panic: {}", panic_message(&*payload));
    }
}

/// # Safety
/// `handle` must be live or NULL. The returned string is borrowed until the next call.
#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_last_error(handle: *mut PmAnalyzer) -> *const c_char {
    analyzer_mut(handle)
        .and_then(|analyzer| analyzer.last_error.as_ref())
        .map_or(std::ptr::null(), |message| message.as_ptr())
}

/// # Safety
/// `handle` must be live or NULL; `path` must be NUL-terminated UTF-8 or NULL.
/// Serialize calls on the handle; free the result with pm_analysis_result_free.
#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_analyze_path(
    handle: *mut PmAnalyzer,
    path: *const c_char,
) -> *mut PmAnalysisResult {
    guard_analyzer(handle, || analyze_path_impl(handle, path, false))
}

/// Re-run recognition, skipping and overwriting the on-disk analysis cache.
///
/// # Safety
/// Same borrowed inputs and ownership contract as pm_analyzer_analyze_path.
#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_analyze_path_refresh(
    handle: *mut PmAnalyzer,
    path: *const c_char,
) -> *mut PmAnalysisResult {
    guard_analyzer(handle, || analyze_path_impl(handle, path, true))
}

unsafe fn analyze_path_impl(
    handle: *mut PmAnalyzer,
    path: *const c_char,
    force: bool,
) -> *mut PmAnalysisResult {
    let Some(analyzer) = analyzer_mut(handle) else {
        return std::ptr::null_mut();
    };
    if path.is_null() {
        analyzer.last_context = None;
        analyzer.last_error = Some(cstring("photo path is null"));
        return std::ptr::null_mut();
    }
    let path = match CStr::from_ptr(path).to_str() {
        Ok(path) => PathBuf::from(path),
        Err(error) => {
            analyzer.last_context = None;
            analyzer.last_error = Some(cstring(error));
            return std::ptr::null_mut();
        }
    };
    let started = Instant::now();
    // A key exists only when the photo and model directory metadata are
    // readable; without one this call neither reads nor writes the cache.
    let cache_key = AnalysisCacheKey::for_photo(&path, analyzer.analyzer.models_dir());
    let mut cached = None;
    if !force {
        if let Some(key) = cache_key.as_ref() {
            cached = analysis_cache::read(key);
            if cached.is_some() {
                eprintln!(
                    "[pm-ai] analysis cache hit for {}",
                    path.file_name().unwrap_or_default().to_string_lossy()
                );
            }
        }
    }
    let analysis = match cached {
        Some(cached) => cached,
        None => match pm_engine::decode_file(&path).and_then(|decoded| {
            crate::session::ensure_ort_dylib()?;
            analyzer.analyzer.analyze(&decoded)
        }) {
            Ok(fresh) => {
                if let Some(key) = cache_key.as_ref() {
                    analysis_cache::write(key, &fresh);
                }
                fresh
            }
            Err(error) => {
                analyzer.last_context = None;
                analyzer.last_error = Some(cstring(format!("{error:#}")));
                return std::ptr::null_mut();
            }
        },
    };
    analyzer.last_context = Some((
        analysis.context.clone(),
        analysis.source_width,
        analysis.source_height,
    ));
    analyzer.last_error = None;
    Box::into_raw(Box::new(analysis_into_result(analysis, started)))
}

/// # Safety
/// `result` must be an unchanged result from this ABI, or NULL; free exactly once.
#[no_mangle]
pub unsafe extern "C" fn pm_analysis_result_free(result: *mut PmAnalysisResult) {
    if result.is_null() {
        return;
    }
    let result = Box::from_raw(result);
    if !result.face_mask.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            result.face_mask,
            result.face_mask_len,
        )));
    }
    if !result.local_mask.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            result.local_mask,
            result.local_mask_len,
        )));
    }
    if !result.retouch_rgba.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            result.retouch_rgba,
            result.retouch_rgba_len,
        )));
    }
    if !result.retouch_rects.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            result.retouch_rects,
            result.retouch_rects_len,
        )));
    }
    if !result.face_boxes.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            result.face_boxes,
            result.face_boxes_len,
        )));
    }
}

/// # Safety
/// `handle` must be live or NULL, and calls serialized. `reshape` must point to
/// a readable aligned PmReshape or NULL. Free the returned value with pm_geometry_free.
#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_build_geometry(
    handle: *mut PmAnalyzer,
    active_face: i32,
    reshape: *const PmReshape,
) -> *mut PmGeometry {
    let Some(analyzer) = analyzer_mut(handle) else {
        return std::ptr::null_mut();
    };
    let Some((context, source_width, source_height)) = analyzer.last_context.as_ref() else {
        analyzer.last_error = Some(cstring("photo has not been analyzed"));
        return std::ptr::null_mut();
    };
    if reshape.is_null() {
        analyzer.last_error = Some(cstring("reshape parameters are null"));
        return std::ptr::null_mut();
    }
    let reshape = &*reshape;
    if *source_width == 0 || *source_height == 0 || active_face < -1
        || (active_face >= 0 && active_face as usize >= context.faces.len().min(crate::pose::MAX_PERSONS))
        || context.faces.iter().take(crate::pose::MAX_PERSONS).any(|face| face.bbox.iter()
            .chain(face.kps.iter().flatten()).chain(face.landmarks.iter().flatten())
            .any(|value| !value.is_finite()))
        || ![reshape.face_slim, reshape.face_small, reshape.v_face, reshape.chin_len,
            reshape.chin_sharp, reshape.eye_size, reshape.eye_dist, reshape.nose_size,
            reshape.mouth_size, reshape.mouth_width, reshape.body_slim]
            .iter().all(|value| (-100.0..=100.0).contains(value))
    {
        analyzer.last_error = Some(cstring("invalid geometry source, face, or reshape parameters"));
        return std::ptr::null_mut();
    }
    analyzer.last_error = None;
    let parameters = LiquifyParams {
        face_slim: reshape.face_slim,
        face_small: reshape.face_small,
        v_face: reshape.v_face,
        chin_len: reshape.chin_len,
        chin_sharp: reshape.chin_sharp,
        eye_size: reshape.eye_size,
        eye_dist: reshape.eye_dist,
        nose_size: reshape.nose_size,
        mouth_size: reshape.mouth_size,
        mouth_width: reshape.mouth_width,
        body_slim: reshape.body_slim,
        ..LiquifyParams::default()
    };
    if !parameters.any_active() {
        return Box::into_raw(Box::new(PmGeometry {
            values: std::ptr::null_mut(),
            len: 0,
            faces: 0,
        }));
    }
    let mut slot_tables: Vec<[[f32; 4]; 64]> = Vec::new();
    let faces = context.faces.len().min(crate::pose::MAX_PERSONS);
    for (face_index, face) in context.faces.iter().take(faces).enumerate() {
        if active_face >= 0 && active_face as usize != face_index {
            continue;
        }
        for table in warp::build_geometry_tables(
            face,
            &parameters,
            *source_width,
            *source_height,
        ) {
            if slot_tables.len() >= crate::pose::MAX_PERSONS {
                break;
            }
            slot_tables.push(table);
        }
    }
    if reshape.body_slim.abs() > 0.01 {
        analyzer.last_error = Some(cstring("body anchor tables are retired; use the shared checked dense BodyProgram API"));
        return std::ptr::null_mut();
    }
    let total_slots = slot_tables.len();
    let mut values = vec![0.0f32; total_slots * 64 * 4];
    for (slot_index, table) in slot_tables.iter().enumerate() {
        for (anchor_index, row) in table.iter().enumerate() {
            if !row.iter().all(|value| value.is_finite()) {
                analyzer.last_error = Some(cstring("non-finite geometry anchor"));
                return std::ptr::null_mut();
            }
            let offset = (slot_index * 64 + anchor_index) * 4;
            values[offset..offset + 4].copy_from_slice(row);
        }
    }
    let (pointer, len) = leak_floats(values);
    Box::into_raw(Box::new(PmGeometry {
        values: pointer,
        len,
        faces: total_slots as u32,
    }))
}

/// # Safety
/// `geometry` must be an unchanged result from this ABI, or NULL; free exactly once.
#[no_mangle]
pub unsafe extern "C" fn pm_geometry_free(geometry: *mut PmGeometry) {
    if geometry.is_null() {
        return;
    }
    let geometry = Box::from_raw(geometry);
    if !geometry.values.is_null() {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
            geometry.values,
            geometry.len,
        )));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cache_refresh_bypasses_hit_and_failure_preserves_cache() {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let directory = std::env::temp_dir()
            .join(format!("pm-ai-cache-refresh-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(directory.join("models")).unwrap();
        let photo = directory.join("photo.png");
        std::fs::write(&photo, b"not an image").unwrap();
        let models = directory.join("models");
        let key = AnalysisCacheKey::for_photo(&photo, &models).unwrap();
        analysis_cache::write(&key, &PhotoAnalysis {
            context: AIContext { model: crate::analyzer::MODEL_REVISION.into(), ..Default::default() },
            source_width: 2, source_height: 2, proxy_width: 2, proxy_height: 2,
            person_count: 0, face_mask_rgba: None, local_tone_bank: None, hat_mask: None, fine_masks: Default::default(),
            retouch_patches: Vec::new(), slot_faces: [-1; 4],
            person_previews: [None, None, None, None],
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
            body_shaping_materials: Vec::new(),
        });
        let file = key.path().unwrap();
        let cached = std::fs::read(&file).unwrap();
        unsafe {
            let handle = pm_analyzer_create(cstring(models.to_string_lossy()).as_ptr());
            let path = cstring(photo.to_string_lossy());
            let result = pm_analyzer_analyze_path(handle, path.as_ptr());
            assert!(!result.is_null());
            pm_analysis_result_free(result);
            assert!(pm_analyzer_analyze_path_refresh(handle, path.as_ptr()).is_null());
            assert!(!pm_analyzer_last_error(handle).is_null());
            assert!(analyzer_mut(handle).unwrap().last_context.is_none());
            assert_eq!(cached, std::fs::read(&file).unwrap());
            std::fs::remove_file(&file).unwrap();
            assert!(pm_analyzer_analyze_path(handle, path.as_ptr()).is_null());
            assert!(!file.exists());
            pm_analyzer_free(handle);
        }
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn geometry_uses_inverse_sampling_and_rejects_invalid_controls() {
        let face = crate::Face {
            bbox: [10.0, 10.0, 90.0, 90.0], score: 1.0,
            kps: [[35.0, 35.0], [65.0, 35.0], [50.0, 50.0], [40.0, 65.0], [60.0, 65.0]],
            landmarks: (0..106).map(|i| {
                let theta = i as f32 * std::f32::consts::TAU / 106.0;
                [50.0 + theta.cos() * 35.0, 50.0 + theta.sin() * 40.0]
            }).collect(),
            skin_tone: [0.5; 3],
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
            regions: None, person_id: None, instance_id: None,
        };
        let params = LiquifyParams {
            face_slim: 0.0, face_small: 80.0, v_face: 0.0, chin_len: 0.0,
            chin_sharp: 0.0, eye_size: 0.0, eye_dist: 0.0, nose_size: 0.0,
            mouth_size: 0.0, mouth_width: 0.0, body_slim: 0.0,
            ..Default::default()
        };
        let anchors = warp::build_anchors(&face, &params);
        assert!(anchors.iter().any(|(origin, target)| origin != target));
        let expected_table = warp::build_geometry_table(&face, &params, 100, 200);
        assert_eq!(expected_table[0][0], warp::NATIVE_MODE_SENTINEL);
        let handle = Box::into_raw(Box::new(AnalyzerBox {
            analyzer: NativePhotoAnalyzer::new("/no-models-needed"),
            last_context: Some((AIContext { faces: vec![face], ..Default::default() }, 100, 200)),
            last_error: None,
        })) as *mut PmAnalyzer;
        let mut reshape: PmReshape = unsafe { std::mem::zeroed() };
        reshape.face_small = 80.0;
        unsafe {
            let geometry = pm_analyzer_build_geometry(handle, -1, &reshape);
            assert!(!geometry.is_null());
            let values = std::slice::from_raw_parts((*geometry).values, (*geometry).len);
            assert_eq!(&values[..4], &expected_table[0]);
            assert_eq!(&values[16..20], &expected_table[4]);
            pm_geometry_free(geometry);
            reshape.body_slim = 50.0;
            assert!(pm_analyzer_build_geometry(handle, -1, &reshape).is_null());
            assert!(CStr::from_ptr(pm_analyzer_last_error(handle)).to_str().unwrap().contains("retired"));
            reshape.body_slim = 0.0;
            assert!(pm_analyzer_build_geometry(handle, 7, &reshape).is_null());
            reshape.face_small = f32::NAN;
            assert!(pm_analyzer_build_geometry(handle, -1, &reshape).is_null());
            assert!(!pm_analyzer_last_error(handle).is_null());
            pm_analyzer_free(handle);
        }
    }

    #[test]
    fn owned_result_buffers_preserve_length_without_vec_capacity_assumptions() {
        let mut bytes = Vec::with_capacity(1024);
        bytes.extend_from_slice(&[1, 2, 3, 4]);
        let (face_mask, face_mask_len) = leak_bytes(Some(bytes));
        let (face_boxes, face_boxes_len) = leak_floats(vec![0.1, 0.2, 0.3, 0.4]);
        let (retouch_rects, retouch_rects_len) = leak_u32(vec![0, 0, 1, 1]);
        let result = Box::into_raw(Box::new(PmAnalysisResult {
            face_count: 1, person_count: 1, proxy_width: 1, proxy_height: 1, elapsed_ms: 0.0,
            face_mask, face_mask_len, local_mask: std::ptr::null_mut(), local_mask_len: 0,
            retouch_rgba: std::ptr::null_mut(), retouch_rgba_len: 0,
            retouch_rects, retouch_rects_len, face_boxes, face_boxes_len, slot_faces: [0, -1, -1, -1],
        }));
        unsafe {
            assert_eq!(std::slice::from_raw_parts((*result).face_mask, (*result).face_mask_len), &[1, 2, 3, 4]);
            pm_analysis_result_free(result);
        }
    }

    #[test]
    fn missing_ort_returns_error_in_subprocess() {
        const CHILD: &str = "PM_AI_MISSING_ORT_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let missing = std::env::temp_dir()
                .join(format!("pm-ai-missing-ort-{}", std::process::id()))
                .join("missing-onnxruntime.so");
            assert!(!missing.exists());
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "native_capi::tests::missing_ort_returns_error_in_subprocess", "--nocapture"])
                .env(CHILD, "1")
                .env("ORT_DYLIB_PATH", &missing)
                .output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "child {}\n{stdout}\n{stderr}", output.status);
            assert!(stdout.contains("missing ORT returned NULL + last_error twice"), "{stdout}");
            assert!(!stderr.contains("panicked"), "missing dependency must be fallible: {stderr}");
            println!("{stdout}{stderr}");
            return;
        }

        let photo = std::env::temp_dir().join(format!("pm-ai-missing-ort-{}.png", std::process::id()));
        image::RgbImage::new(8, 8).save(&photo).unwrap();
        let path = cstring(photo.to_string_lossy());
        let directory = cstring(photo.parent().unwrap().to_string_lossy());
        unsafe {
            let handle = pm_analyzer_create(directory.as_ptr());
            assert!(!handle.is_null());
            for analyze in [pm_analyzer_analyze_path, pm_analyzer_analyze_path_refresh] {
                assert!(analyze(handle, path.as_ptr()).is_null());
                let error = pm_analyzer_last_error(handle);
                assert!(!error.is_null());
                let error = CStr::from_ptr(error).to_string_lossy();
                assert!(error.contains("load ONNX Runtime dylib"), "{error}");
                assert!(error.contains("missing-onnxruntime.so"), "{error}");
                assert!(analyzer_mut(handle).unwrap().last_context.is_none());
                println!("{error}");
            }
            pm_analyzer_free(handle);
        }
        std::fs::remove_file(photo).unwrap();
        println!("missing ORT returned NULL + last_error twice");
    }

    #[test]
    fn panic_guard_reports_error_and_clears_geometry_context() {
        unsafe {
            let handle = pm_analyzer_create(cstring("/no-models-needed").as_ptr());
            analyzer_mut(handle).unwrap().last_context = Some((AIContext::default(), 8, 8));
            let result: *mut PmAnalysisResult = guard_analyzer(handle, || panic!("ORT test panic"));
            assert!(result.is_null());
            assert!(analyzer_mut(handle).unwrap().last_context.is_none());
            assert_eq!(CStr::from_ptr(pm_analyzer_last_error(handle)).to_str().unwrap(),
                "analysis panic: ORT test panic");
            pm_analyzer_free(handle);
        }
    }

    #[test]
    fn null_native_boundaries_are_rejected() {
        unsafe {
            assert!(pm_analyzer_create(std::ptr::null()).is_null());
            assert!(pm_analyzer_create(b"\xff\0".as_ptr().cast()).is_null());
            assert!(pm_analyzer_analyze_path(std::ptr::null_mut(), std::ptr::null()).is_null());
            assert!(
                pm_analyzer_build_geometry(std::ptr::null_mut(), -1, std::ptr::null()).is_null()
            );
        }
    }
}
