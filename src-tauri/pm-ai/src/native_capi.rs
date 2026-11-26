//! C ABI for the native Qt analysis session.
//!
//! Calls on one analyzer must be serialized, including geometry and last_error.
//! Input strings/structs are borrowed for the call. Returned handles and buffers
//! are caller-owned; use the matching free function without modifying their fields.
//! Error strings are borrowed until the next call on that analyzer.

use std::ffi::{c_char, CStr, CString};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::panic::{catch_unwind, AssertUnwindSafe};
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

// ---- On-disk analysis cache -------------------------------------------------
// Keyed by photo path + canonical model directory + model file metadata;
// validated against photo nanosecond mtime + size + MODEL_REVISION.
// Format (all little-endian):
//   magic(8) rev_len u32 + rev | path_len u64 + path | mtime u64 | size u64
//   source_w/h u32 | proxy_w/h u32 | person_count u32 | slot_faces 4xi32
//   face_mask_len u64 + bytes (0 = absent) | bank_len u64 + bytes
//   context_json_len u64 + bytes

const CACHE_MAGIC: &[u8; 8] = b"PMAIC3\0\0";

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

// Keep in sync with the files loaded by NativePhotoAnalyzer::analyze.
const ANALYSIS_MODEL_FILES: [&str; 8] = [
    "scrfd_2.5g_bnkps.onnx",
    "landmark_2d106.onnx",
    "sapiens2_0.4b_pose.onnx",
    "sapiens2_1b_seg.onnx",
    "face_parsing_segnext22.onnx",
    "skin_retouch_detection.onnx",
    "skin_retouch_inpainting.onnx",
    "skin_retouch_abpn.onnx",
];

// shortcut: equal size and mtime cannot detect changed weights; hash contents if that is required.
fn analysis_modelset_key(models_dir: &Path) -> Option<[u8; 32]> {
    let directory = std::fs::canonicalize(models_dir).ok()?;
    let directory_bytes = directory.as_os_str().as_encoded_bytes();
    let mut hash = Sha256::new();
    hash.update((directory_bytes.len() as u64).to_le_bytes());
    hash.update(directory_bytes);
    for name in ANALYSIS_MODEL_FILES {
        hash.update((name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        match std::fs::metadata(directory.join(name)) {
            Ok(meta) if meta.is_file() => {
                hash.update([1]);
                hash.update(meta.len().to_le_bytes());
                hash.update(meta.modified().ok()?
                    .duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos().to_le_bytes());
            }
            Ok(_) => hash.update([0]),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => hash.update([0]),
            Err(_) => return None,
        }
    }
    Some(hash.finalize().into())
}

fn analysis_cache_file(path: &PathBuf, modelset_key: &[u8; 32]) -> Option<PathBuf> {
    let root = std::env::var_os("PM_AI_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache")))
                .map(|dir| dir.join("pixelmaster/ai"))
        })?;
    let mut hash = Sha256::new();
    hash.update(b"pm-ai-modelset-cache-v1\0");
    hash.update(modelset_key);
    hash.update(path.as_os_str().as_encoded_bytes());
    let digest = hash.finalize();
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
    if len > 512 * 1024 * 1024 {
        return None;
    }
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(len).ok()?;
    bytes.resize(len, 0);
    reader.read_exact(&mut bytes).ok()?;
    Some(bytes)
}

fn read_analysis_cache(
    path: &PathBuf,
    key: (u64, u64),
    modelset_key: &[u8; 32],
) -> Option<CachedAnalysis> {
    let file = std::fs::File::open(analysis_cache_file(path, modelset_key)?).ok()?;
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
    if source_width == 0 || source_height == 0 || proxy_width == 0 || proxy_height == 0
        || proxy_width > 2048 || proxy_height > 2048
    {
        return None;
    }
    let person_count = read_u32(&mut reader)?;
    let mut slot_faces = [-1; 4];
    for slot in &mut slot_faces {
        *slot = read_i32(&mut reader)?;
    }
    let face_mask_len = read_u64(&mut reader)? as usize;
    if face_mask_len != 0 && face_mask_len != proxy_width as usize * proxy_height as usize * 4 {
        return None;
    }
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
    let mut tiles = 0u64;
    for _ in 0..retouch_count {
        let source_rect = [
            read_u32(&mut reader)?,
            read_u32(&mut reader)?,
            read_u32(&mut reader)?,
            read_u32(&mut reader)?,
        ];
        if source_rect[2] == 0 || source_rect[3] == 0
            || u64::from(source_rect[0]) + u64::from(source_rect[2]) > u64::from(source_width)
            || u64::from(source_rect[1]) + u64::from(source_rect[3]) > u64::from(source_height)
        {
            return None;
        }
        tiles += u64::from(source_rect[2].div_ceil(pm_render_contract::MAX_INPAINT_PATCH_EDGE))
            * u64::from(source_rect[3].div_ceil(pm_render_contract::MAX_INPAINT_PATCH_EDGE));
        if tiles > pm_render_contract::MAX_INPAINT_PATCHES as u64 {
            return None;
        }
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
    if context.model != MODEL_REVISION || slot_faces.iter().any(|index|
        *index < -1 || (*index >= 0 && *index as usize >= context.faces.len()))
    {
        return None;
    }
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
    modelset_key: &[u8; 32],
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
    let Some(file) = analysis_cache_file(path, modelset_key) else {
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
    let cache_key = std::fs::metadata(&path).ok().and_then(|meta| {
        let mtime = meta
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_nanos();
        Some((u64::try_from(mtime).ok()?, meta.len()))
    }).and_then(|key| {
        Some((key, analysis_modelset_key(analyzer.analyzer.models_dir())?))
    });
    if !force {
        if let Some((key, modelset_key)) = cache_key {
            if let Some(cached) = read_analysis_cache(&path, key, &modelset_key) {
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
    let result = pm_engine::decode_file(&path).and_then(|decoded| {
        crate::session::ensure_ort_dylib()?;
        analyzer.analyzer.analyze(&decoded)
    });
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
            ..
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
            if let Some((key, modelset_key)) = cache_key {
                write_analysis_cache(
                    &path,
                    key,
                    &modelset_key,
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
        || (active_face >= 0 && active_face as usize >= context.faces.len().min(8))
        || context.faces.iter().take(8).any(|face| face.bbox.iter()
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
    };
    if !parameters.any_active() {
        return Box::into_raw(Box::new(PmGeometry {
            values: std::ptr::null_mut(),
            len: 0,
            faces: 0,
        }));
    }
    let mut slot_tables: Vec<[[f32; 4]; 64]> = Vec::new();
    let faces = context.faces.len().min(8);
    for (face_index, face) in context.faces.iter().take(faces).enumerate() {
        if active_face >= 0 && active_face as usize != face_index {
            slot_tables.push([[0.0f32; 4]; 64]);
            continue;
        }
        slot_tables.push(warp::build_geometry_table(
            face,
            &parameters,
            *source_width,
            *source_height,
        ));
    }
    if reshape.body_slim.abs() > 0.01 {
        for pose in &context.poses {
            if slot_tables.len() >= 8 {
                break;
            }
            if active_face >= 0 && pose.face_index != Some(active_face as usize) {
                continue;
            }
            let table = warp::build_body_geometry_table(
                pose,
                reshape.body_slim,
                *source_width,
                *source_height,
            );
            if table.iter().any(|row| row != &[0.0; 4]) {
                slot_tables.push(table);
            }
        }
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

    fn cache_test_directory(name: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let directory = std::env::temp_dir()
            .join(format!("pm-ai-cache-{name}-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(directory.join("models")).unwrap();
        directory
    }

    fn cache_test_write(photo: &PathBuf, photo_key: (u64, u64), modelset_key: &[u8; 32]) -> PathBuf {
        let context = AIContext { model: MODEL_REVISION.into(), ..Default::default() };
        write_analysis_cache(
            photo, photo_key, modelset_key, &context, 2, 2, 2, 2, 0, [-1; 4],
            Some(&[42; 16]), None, &[],
        );
        let file = analysis_cache_file(photo, modelset_key).unwrap();
        assert!(file.is_file());
        file
    }

    #[test]
    fn test_cache_modelset_paths_and_reuse() {
        let directory = cache_test_directory("paths");
        let photo = directory.join("photo.png");
        let models = directory.join("models");
        let other_models = directory.join("other-models");
        std::fs::create_dir(&other_models).unwrap();
        let key = analysis_modelset_key(&models).unwrap();
        let other_key = analysis_modelset_key(&other_models).unwrap();
        assert_ne!(key, other_key);
        assert_eq!(key, analysis_modelset_key(&models.join(".")).unwrap());
        assert!(analysis_modelset_key(&directory.join("missing-models")).is_none());
        let file = cache_test_write(&photo, (7, 5), &key);
        assert_ne!(Some(file.clone()), analysis_cache_file(&photo, &other_key));
        assert_ne!(Some(file.clone()), analysis_cache_file(&directory.join("other.png"), &key));
        assert!(read_analysis_cache(&photo, (7, 5), &other_key).is_none());
        let cached = read_analysis_cache(&photo, (7, 5), &analysis_modelset_key(&models).unwrap()).unwrap();
        assert_eq!(cached.face_mask_rgba.as_deref(), Some(&[42; 16][..]));
        std::fs::remove_file(file).unwrap();
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn test_cache_modelset_add_replace_and_remove() {
        let directory = cache_test_directory("metadata");
        let photo = directory.join("photo.png");
        let models = directory.join("models");
        std::fs::write(models.join(ANALYSIS_MODEL_FILES[0]), b"detector").unwrap();
        let initial = analysis_modelset_key(&models).unwrap();
        let mut files = vec![cache_test_write(&photo, (7, 5), &initial)];
        // Every optional model must invalidate a detector-only cache when installed.
        for name in &ANALYSIS_MODEL_FILES[1..] {
            let model = models.join(name);
            std::fs::write(&model, b"model").unwrap();
            assert_ne!(initial, analysis_modelset_key(&models).unwrap());
            assert!(read_analysis_cache(&photo, (7, 5), &analysis_modelset_key(&models).unwrap()).is_none());
            std::fs::remove_file(model).unwrap();
        }
        let model = models.join(ANALYSIS_MODEL_FILES[4]);
        std::fs::write(&model, b"model").unwrap();
        let added = analysis_modelset_key(&models).unwrap();
        files.push(cache_test_write(&photo, (7, 5), &added));
        std::fs::write(&model, b"larger model").unwrap();
        let resized = analysis_modelset_key(&models).unwrap();
        assert_ne!(added, resized);
        assert!(read_analysis_cache(&photo, (7, 5), &resized).is_none());
        let model_file = std::fs::File::options().write(true).open(&model).unwrap();
        let modified = std::time::UNIX_EPOCH + std::time::Duration::new(1_700_000_000, 11);
        model_file.set_times(std::fs::FileTimes::new().set_modified(modified)).unwrap();
        let before = analysis_modelset_key(&models).unwrap();
        files.push(cache_test_write(&photo, (7, 5), &before));
        model_file.set_times(std::fs::FileTimes::new()
            .set_modified(modified + std::time::Duration::from_nanos(1))).unwrap();
        let after = analysis_modelset_key(&models).unwrap();
        assert_ne!(before, after);
        assert!(read_analysis_cache(&photo, (7, 5), &after).is_none());
        std::fs::remove_file(model).unwrap();
        assert_eq!(initial, analysis_modelset_key(&models).unwrap());
        assert!(read_analysis_cache(&photo, (7, 5), &initial).is_some());
        for file in files {
            std::fs::remove_file(file).unwrap();
        }
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn test_cache_rejects_invalid_metadata_and_contents() {
        let directory = cache_test_directory("invalid");
        let photo = directory.join("photo.png");
        let key = analysis_modelset_key(&directory.join("models")).unwrap();
        let file = cache_test_write(&photo, (7, 5), &key);
        assert!(read_analysis_cache(&photo, (8, 5), &key).is_none());
        assert!(read_analysis_cache(&photo, (7, 6), &key).is_none());
        let valid = std::fs::read(&file).unwrap();
        let old_revision = b"scrfd_2.5g+lm106+sapiens2-pose308+sapiens2-seg1b-logits29+segnext22-protected+modelscope-retouch-b011563+eye-white-iris-v1+sapiens2-matting1b+pipeline-v29";
        let mut old = valid[..8].to_vec();
        old.extend_from_slice(&(old_revision.len() as u32).to_le_bytes());
        old.extend_from_slice(old_revision);
        old.extend_from_slice(&valid[12 + MODEL_REVISION.len()..]);
        std::fs::write(&file, &old).unwrap();
        assert!(read_analysis_cache(&photo, (7, 5), &key).is_none(),
                "wrong detector/landmark coordinates from the prior revision cannot be reused");
        for offset in [0, 12, 12 + MODEL_REVISION.len() + 8] {
            let mut invalid = valid.clone();
            invalid[offset] ^= 1;
            std::fs::write(&file, invalid).unwrap();
            assert!(read_analysis_cache(&photo, (7, 5), &key).is_none());
        }
        std::fs::write(&file, &valid[..valid.len() - 1]).unwrap();
        assert!(read_analysis_cache(&photo, (7, 5), &key).is_none());
        let mut trailing = valid;
        trailing.push(0);
        std::fs::write(&file, trailing).unwrap();
        assert!(read_analysis_cache(&photo, (7, 5), &key).is_none());
        std::fs::remove_file(file).unwrap();
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn test_cache_refresh_bypasses_hit_and_failure_preserves_cache() {
        let directory = cache_test_directory("refresh");
        let photo = directory.join("photo.png");
        std::fs::write(&photo, b"not an image").unwrap();
        let metadata = std::fs::metadata(&photo).unwrap();
        let photo_key = (metadata.modified().unwrap()
            .duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64, metadata.len());
        let models = directory.join("models");
        let modelset_key = analysis_modelset_key(&models).unwrap();
        let file = cache_test_write(&photo, photo_key, &modelset_key);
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
            skin_tone: [0.5; 3], regions: None, person_id: None, instance_id: None,
        };
        let params = LiquifyParams {
            face_slim: 0.0, face_small: 80.0, v_face: 0.0, chin_len: 0.0,
            chin_sharp: 0.0, eye_size: 0.0, eye_dist: 0.0, nose_size: 0.0,
            mouth_size: 0.0, mouth_width: 0.0, body_slim: 0.0,
        };
        let anchors = warp::build_anchors(&face, &params);
        assert!(anchors.iter().any(|(origin, target)| origin != target));
        let expected_table = warp::build_geometry_table(&face, &params, 100, 200);
        assert_eq!(expected_table[0][0], warp::PIXCAKE_MODE_SENTINEL);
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
        assert!(read_bytes(&mut &[][..], usize::MAX).is_none());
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
