//! C ABI for the native Qt analysis session.

use std::ffi::{c_char, CStr, CString};
use std::path::PathBuf;
use std::time::Instant;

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
}

#[repr(C)]
pub struct PmGeometry {
    pub values: *mut f32,
    pub len: usize,
    pub faces: u32,
}

struct AnalyzerBox {
    analyzer: NativePhotoAnalyzer,
    last_context: Option<(AIContext, u32, u32)>,
    last_error: Option<CString>,
}

fn cstring(message: impl std::fmt::Display) -> CString {
    CString::new(message.to_string()).unwrap_or_else(|_| CString::new("analysis error").unwrap())
}

fn leak_bytes(bytes: Option<Vec<u8>>) -> (*mut u8, usize) {
    let Some(mut bytes) = bytes else {
        return (std::ptr::null_mut(), 0);
    };
    let pointer = bytes.as_mut_ptr();
    let len = bytes.len();
    std::mem::forget(bytes);
    (pointer, len)
}

fn leak_floats(mut values: Vec<f32>) -> (*mut f32, usize) {
    if values.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
    let pointer = values.as_mut_ptr();
    let len = values.len();
    std::mem::forget(values);
    (pointer, len)
}

unsafe fn analyzer_mut<'a>(handle: *mut PmAnalyzer) -> Option<&'a mut AnalyzerBox> {
    (handle as *mut AnalyzerBox).as_mut()
}

#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_create(models_dir: *const c_char) -> *mut PmAnalyzer {
    if models_dir.is_null() {
        return std::ptr::null_mut();
    }
    let directory = PathBuf::from(CStr::from_ptr(models_dir).to_string_lossy().as_ref());
    Box::into_raw(Box::new(AnalyzerBox {
        analyzer: NativePhotoAnalyzer::new(directory),
        last_context: None,
        last_error: None,
    })) as *mut PmAnalyzer
}

#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_free(handle: *mut PmAnalyzer) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut AnalyzerBox));
    }
}

#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_last_error(handle: *mut PmAnalyzer) -> *const c_char {
    analyzer_mut(handle)
        .and_then(|analyzer| analyzer.last_error.as_ref())
        .map_or(std::ptr::null(), |message| message.as_ptr())
}

#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_analyze_path(
    handle: *mut PmAnalyzer,
    path: *const c_char,
) -> *mut PmAnalysisResult {
    let Some(analyzer) = analyzer_mut(handle) else {
        return std::ptr::null_mut();
    };
    if path.is_null() {
        analyzer.last_error = Some(cstring("photo path is null"));
        return std::ptr::null_mut();
    }
    let path = PathBuf::from(CStr::from_ptr(path).to_string_lossy().as_ref());
    let started = Instant::now();
    let result =
        pm_engine::decode_file(&path).and_then(|decoded| analyzer.analyzer.analyze(&decoded));
    match result {
        Ok(PhotoAnalysis {
            context,
            source_width,
            source_height,
            proxy_width,
            proxy_height,
            person_count,
            face_mask_rgba,
            local_tone_bank,
            slot_faces,
        }) => {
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
            analyzer.last_context = Some((context, source_width, source_height));
            analyzer.last_error = None;
            let (face_mask, face_mask_len) = leak_bytes(face_mask_rgba);
            let (local_mask, local_mask_len) = leak_bytes(local_tone_bank);
            Box::into_raw(Box::new(PmAnalysisResult {
                face_count,
                person_count,
                proxy_width,
                proxy_height,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                face_mask,
                face_mask_len,
                local_mask,
                local_mask_len,
                face_boxes,
                face_boxes_len,
                slot_faces,
            }))
        }
        Err(error) => {
            analyzer.last_context = None;
            analyzer.last_error = Some(cstring(format!("{error:#}")));
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn pm_analysis_result_free(result: *mut PmAnalysisResult) {
    if result.is_null() {
        return;
    }
    let result = Box::from_raw(result);
    if !result.face_mask.is_null() {
        drop(Vec::from_raw_parts(
            result.face_mask,
            result.face_mask_len,
            result.face_mask_len,
        ));
    }
    if !result.local_mask.is_null() {
        drop(Vec::from_raw_parts(
            result.local_mask,
            result.local_mask_len,
            result.local_mask_len,
        ));
    }
    if !result.face_boxes.is_null() {
        drop(Vec::from_raw_parts(
            result.face_boxes,
            result.face_boxes_len,
            result.face_boxes_len,
        ));
    }
}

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
    };
    if !parameters.any_active() {
        return Box::into_raw(Box::new(PmGeometry {
            values: std::ptr::null_mut(),
            len: 0,
            faces: 0,
        }));
    }
    let faces = context.faces.len().min(8);
    let mut values = vec![0.0f32; faces * 64 * 4];
    for (face_index, face) in context.faces.iter().take(faces).enumerate() {
        if active_face >= 0 && active_face as usize != face_index {
            continue;
        }
        for (anchor_index, (origin, target)) in warp::build_anchors(face, &parameters)
            .into_iter()
            .take(64)
            .enumerate()
        {
            let offset = (face_index * 64 + anchor_index) * 4;
            values[offset] = origin[0] / *source_width as f32;
            values[offset + 1] = origin[1] / *source_height as f32;
            values[offset + 2] = target[0] / *source_width as f32;
            values[offset + 3] = target[1] / *source_height as f32;
        }
    }
    let len = values.len();
    let pointer = values.as_mut_ptr();
    std::mem::forget(values);
    Box::into_raw(Box::new(PmGeometry {
        values: pointer,
        len,
        faces: faces as u32,
    }))
}

#[no_mangle]
pub unsafe extern "C" fn pm_geometry_free(geometry: *mut PmGeometry) {
    if geometry.is_null() {
        return;
    }
    let geometry = Box::from_raw(geometry);
    if !geometry.values.is_null() {
        drop(Vec::from_raw_parts(
            geometry.values,
            geometry.len,
            geometry.len,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_native_boundaries_are_rejected() {
        unsafe {
            assert!(pm_analyzer_create(std::ptr::null()).is_null());
            assert!(pm_analyzer_analyze_path(std::ptr::null_mut(), std::ptr::null()).is_null());
            assert!(
                pm_analyzer_build_geometry(std::ptr::null_mut(), -1, std::ptr::null()).is_null()
            );
        }
    }
}
