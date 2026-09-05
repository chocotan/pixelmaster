//! C ABI for the native Qt analysis session.

use std::ffi::{c_char, CStr, CString};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use sha2::{Digest, Sha256};

use crate::analyzer::{NativePhotoAnalyzer, PhotoAnalysis, MODEL_REVISION};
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
    let Some(mut bytes) = bytes.filter(|bytes| !bytes.is_empty()) else {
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

fn leak_u32(mut values: Vec<u32>) -> (*mut u32, usize) {
    if values.is_empty() {
        return (std::ptr::null_mut(), 0);
    }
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

// ---- On-disk analysis cache -------------------------------------------------
// Keyed by photo path hash; validated against mtime + size + MODEL_REVISION.
// Format (all little-endian):
//   magic(8) rev_len u32 + rev | path_len u64 + path | mtime u64 | size u64
//   source_w/h u32 | proxy_w/h u32 | person_count u32 | slot_faces 4xi32
//   face_mask_len u64 + bytes (0 = absent) | bank_len u64 + bytes
//   context_json_len u64 + bytes

const CACHE_MAGIC: &[u8; 8] = b"PMAIC2\0\0";

struct CachedAnalysis {
    context: AIContext,
    source_width: u32,
    source_height: u32,
    proxy_width: u32,
    proxy_height: u32,
    person_count: u32,
    slot_faces: [i32; 4],
    face_mask_rgba: Option<Vec<u8>>,
    local_tone_bank: Option<Vec<u8>>,
    retouch_patches: Vec<crate::retouch::RetouchPatch>,
}

impl CachedAnalysis {
    fn into_result(self, started: Instant) -> PmAnalysisResult {
        let face_count = self.context.faces.len().min(u32::MAX as usize) as u32;
        let mut boxes = Vec::with_capacity(self.context.faces.len() * 4);
        let (sw, sh) = (self.source_width as f32, self.source_height as f32);
        for face in &self.context.faces {
            boxes.extend_from_slice(&[
                face.bbox[0] / sw,
                face.bbox[1] / sh,
                face.bbox[2] / sw,
                face.bbox[3] / sh,
            ]);
        }
        let (face_boxes, face_boxes_len) = leak_floats(boxes);
        let (face_mask, face_mask_len) = leak_bytes(self.face_mask_rgba);
        let (local_mask, local_mask_len) = leak_bytes(self.local_tone_bank);
        let (retouch_rect_values, retouch_rgba_values) = pack_retouch_patches(self.retouch_patches);
        let (retouch_rects, retouch_rects_len) = leak_u32(retouch_rect_values);
        let (retouch_rgba, retouch_rgba_len) = leak_bytes(Some(retouch_rgba_values));
        PmAnalysisResult {
            face_count,
            person_count: self.person_count,
            proxy_width: self.proxy_width,
            proxy_height: self.proxy_height,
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
            slot_faces: self.slot_faces,
        }
    }
}

fn analysis_cache_file(path: &PathBuf) -> Option<PathBuf> {
    let root = std::env::var_os("PM_AI_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
                .map(|dir| dir.join("pixelmaster/ai"))
        })?;
    let digest = Sha256::digest(path.to_string_lossy().as_bytes());
    let name = digest
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    Some(root.join(format!("{name}.bin")))
}

fn read_u32(reader: &mut impl Read) -> Option<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes).ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> Option<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes).ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn read_i32(reader: &mut impl Read) -> Option<i32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes).ok()?;
    Some(i32::from_le_bytes(bytes))
}

fn read_bytes(reader: &mut impl Read, len: usize) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).ok()?;
    bytes.resize(len, 0);
    reader.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

fn read_analysis_cache(path: &PathBuf, key: (u64, u64)) -> Option<CachedAnalysis> {
    let file = std::fs::File::open(analysis_cache_file(path)?).ok()?;
    let mut reader = BufReader::new(file);
    let mut magic = [0; 8];
    reader.read_exact(&mut magic).ok()?;
    if &magic != CACHE_MAGIC {
        return None;
    }
    let revision_len = read_u32(&mut reader)? as usize;
    if revision_len != MODEL_REVISION.len()
        || read_bytes(&mut reader, revision_len)? != MODEL_REVISION.as_bytes()
    {
        return None;
    }
    let path_len = read_u64(&mut reader)? as usize;
    let expected_path = path.to_string_lossy();
    if path_len != expected_path.len()
        || read_bytes(&mut reader, path_len)? != expected_path.as_bytes()
    {
        return None;
    }
    if read_u64(&mut reader)? != key.0 || read_u64(&mut reader)? != key.1 {
        return None;
    }
    let source_width = read_u32(&mut reader)?;
    let source_height = read_u32(&mut reader)?;
    let proxy_width = read_u32(&mut reader)?;
    let proxy_height = read_u32(&mut reader)?;
    let person_count = read_u32(&mut reader)?;
    let mut slot_faces = [-1; 4];
    for slot in &mut slot_faces {
        *slot = read_i32(&mut reader)?;
    }
    let face_mask_len = read_u64(&mut reader)? as usize;
    let face_mask_rgba = if face_mask_len == 0 {
        None
    } else {
        Some(read_bytes(&mut reader, face_mask_len)?)
    };
    let bank_len = read_u64(&mut reader)? as usize;
    let expected_bank_len = (proxy_width as usize)
        .checked_mul(proxy_height as usize)?
        .checked_mul(crate::body_parser::LOCAL_TONE_CHANNELS)?;
    if person_count > crate::body_parser::LOCAL_TONE_PERSON_SLOTS as u32
        || (bank_len != 0 && bank_len != expected_bank_len)
    {
        return None;
    }
    let local_tone_bank = if bank_len == 0 {
        None
    } else {
        Some(read_bytes(&mut reader, bank_len)?)
    };
    let retouch_count = read_u32(&mut reader)? as usize;
    if retouch_count > 4 {
        return None;
    }
    let mut retouch_patches = Vec::with_capacity(retouch_count);
    for _ in 0..retouch_count {
        let source_rect = [
            read_u32(&mut reader)?,
            read_u32(&mut reader)?,
            read_u32(&mut reader)?,
            read_u32(&mut reader)?,
        ];
        let length = read_u64(&mut reader)? as usize;
        let expected = (source_rect[2] as usize)
            .checked_mul(source_rect[3] as usize)?
            .checked_mul(4)?;
        if length != expected {
            return None;
        }
        retouch_patches.push(crate::retouch::RetouchPatch {
            source_rect,
            rgba: read_bytes(&mut reader, length)?,
        });
    }
    let context_len = read_u64(&mut reader)? as usize;
    if context_len > 16 * 1024 * 1024 {
        return None;
    }
    let context: AIContext = serde_json::from_slice(&read_bytes(&mut reader, context_len)?).ok()?;
    let mut trailing = [0; 1];
    if reader.read(&mut trailing).ok()? != 0 {
        return None;
    }
    Some(CachedAnalysis {
        context,
        source_width,
        source_height,
        proxy_width,
        proxy_height,
        person_count,
        slot_faces,
        face_mask_rgba,
        local_tone_bank,
        retouch_patches,
    })
}

#[allow(clippy::too_many_arguments)]
fn write_analysis_cache(
    path: &PathBuf,
    key: (u64, u64),
    context: &AIContext,
    source_width: u32,
    source_height: u32,
    proxy_width: u32,
    proxy_height: u32,
    person_count: u32,
    slot_faces: [i32; 4],
    face_mask_rgba: Option<&[u8]>,
    local_tone_bank: Option<&[u8]>,
    retouch_patches: &[crate::retouch::RetouchPatch],
) {
    let Ok(context_json) = serde_json::to_vec(context) else {
        return;
    };
    let Some(file) = analysis_cache_file(path) else {
        return;
    };
    if let Some(parent) = file.parent() {
        if std::fs::create_dir_all(parent).is_err() {
            return;
        }
    }
    let temporary = file.with_extension("tmp");
    let write_result = (|| -> std::io::Result<()> {
        let mut out = BufWriter::new(std::fs::File::create(&temporary)?);
        out.write_all(CACHE_MAGIC)?;
        out.write_all(&(MODEL_REVISION.len() as u32).to_le_bytes())?;
        out.write_all(MODEL_REVISION.as_bytes())?;
        let path_bytes = path.to_string_lossy();
        out.write_all(&(path_bytes.len() as u64).to_le_bytes())?;
        out.write_all(path_bytes.as_bytes())?;
        out.write_all(&key.0.to_le_bytes())?;
        out.write_all(&key.1.to_le_bytes())?;
        for value in [
            source_width,
            source_height,
            proxy_width,
            proxy_height,
            person_count,
        ] {
            out.write_all(&value.to_le_bytes())?;
        }
        for slot in slot_faces {
            out.write_all(&slot.to_le_bytes())?;
        }
        let face_mask = face_mask_rgba.unwrap_or(&[]);
        out.write_all(&(face_mask.len() as u64).to_le_bytes())?;
        out.write_all(face_mask)?;
        let bank = local_tone_bank.unwrap_or(&[]);
        out.write_all(&(bank.len() as u64).to_le_bytes())?;
        out.write_all(bank)?;
        out.write_all(&(retouch_patches.len() as u32).to_le_bytes())?;
        for patch in retouch_patches {
            for value in patch.source_rect {
                out.write_all(&value.to_le_bytes())?;
            }
            out.write_all(&(patch.rgba.len() as u64).to_le_bytes())?;
            out.write_all(&patch.rgba)?;
        }
        out.write_all(&(context_json.len() as u64).to_le_bytes())?;
        out.write_all(&context_json)?;
        out.flush()?;
        drop(out);
        std::fs::rename(&temporary, &file)
    })();
    if let Err(error) = write_result {
        let _ = std::fs::remove_file(&temporary);
        eprintln!("[pm-ai] analysis cache write failed: {error}");
    }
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
    analyze_path_impl(handle, path, false)
}

/// Re-run recognition, skipping and overwriting the on-disk analysis cache.
#[no_mangle]
pub unsafe extern "C" fn pm_analyzer_analyze_path_refresh(
    handle: *mut PmAnalyzer,
    path: *const c_char,
) -> *mut PmAnalysisResult {
    analyze_path_impl(handle, path, true)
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
        analyzer.last_error = Some(cstring("photo path is null"));
        return std::ptr::null_mut();
    }
    let path = PathBuf::from(CStr::from_ptr(path).to_string_lossy().as_ref());
    let started = Instant::now();
    let cache_key = std::fs::metadata(&path).ok().and_then(|meta| {
        let mtime = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_secs();
        Some((mtime, meta.len()))
    });
    if !force {
        if let Some(key) = cache_key {
            if let Some(cached) = read_analysis_cache(&path, key) {
                analyzer.last_context = Some((
                    cached.context.clone(),
                    cached.source_width,
                    cached.source_height,
                ));
                analyzer.last_error = None;
                eprintln!(
                    "[pm-ai] analysis cache hit for {}",
                    path.file_name().unwrap_or_default().to_string_lossy()
                );
                return Box::into_raw(Box::new(cached.into_result(started)));
            }
        }
    }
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
            retouch_patches,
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
            if let Some(key) = cache_key {
                write_analysis_cache(
                    &path,
                    key,
                    &context,
                    source_width,
                    source_height,
                    proxy_width,
                    proxy_height,
                    person_count,
                    slot_faces,
                    face_mask_rgba.as_deref(),
                    local_tone_bank.as_deref(),
                    &retouch_patches,
                );
            }
            analyzer.last_context = Some((context, source_width, source_height));
            analyzer.last_error = None;
            let (face_mask, face_mask_len) = leak_bytes(face_mask_rgba);
            let (local_mask, local_mask_len) = leak_bytes(local_tone_bank);
            let (retouch_rect_values, retouch_rgba_values) = pack_retouch_patches(retouch_patches);
            let (retouch_rects, retouch_rects_len) = leak_u32(retouch_rect_values);
            let (retouch_rgba, retouch_rgba_len) = leak_bytes(Some(retouch_rgba_values));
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
                retouch_rgba,
                retouch_rgba_len,
                retouch_rects,
                retouch_rects_len,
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
    if !result.retouch_rgba.is_null() {
        drop(Vec::from_raw_parts(
            result.retouch_rgba,
            result.retouch_rgba_len,
            result.retouch_rgba_len,
        ));
    }
    if !result.retouch_rects.is_null() {
        drop(Vec::from_raw_parts(
            result.retouch_rects,
            result.retouch_rects_len,
            result.retouch_rects_len,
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
