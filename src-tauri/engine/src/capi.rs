//! C ABI bridge for the Qt desktop UI (and other native embedders).
//!
//! The Qt shell links `pm_engine` directly and drives the sealed Halide
//! pipeline in-process; no WebKit, JSON IPC, or node involved. All handles
//! are opaque pointers owned by the caller. Every function is thread-hostile
//! by design: call from the UI thread only, matching the current Rust API
//! (engine render is internally transactional).
//!
//! Memory rules:
//! - `pm_*_free` release buffers returned by the engine.
//! - Error strings point at static or engine-owned UTF-8 and stay valid
//!   until the next call on the same handle.

use std::ffi::{c_char, CStr, CString};
use std::path::PathBuf;
use std::sync::Arc;

use crate::{
    AdjustParams, DecodedImage, ProductHalideEngine, LOCAL_ADJUSTMENT_BANK_LEN,
    LOCAL_CURVE_ACTIVE_LEN, LOCAL_HSL_BANK_LEN,
};

#[repr(C)]
pub struct PmEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PmSource {
    _private: [u8; 0],
}

#[repr(C)]
pub struct PmFrame {
    pub rgba: *mut u8,
    pub width: u32,
    pub height: u32,
    pub mip: u32,
    pub gpu_ms: f64,
}

#[repr(C)]
pub struct PmBytes {
    pub data: *mut u8,
    pub len: usize,
}

#[repr(C)]
pub struct PmAdjustments {
    pub exposure: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub brightness: f32,
    pub kelvin: f32,
    pub tint: f32,
    pub saturation: f32,
    pub vibrance: f32,
    pub texture: f32,
    pub clarity: f32,
    pub dehaze: f32,
    pub sharpen: f32,
    pub sharpen_radius: f32,
    pub sharpen_detail: f32,
    pub hsl: [f32; 24],
    pub lt_mask: f32,
    pub lt_semantic: f32,
    pub lt_exposure: f32,
    pub lt_contrast: f32,
    pub lt_brightness: f32,
    pub lt_highlights: f32,
    pub lt_shadows: f32,
    pub lt_whites: f32,
    pub lt_blacks: f32,
    pub lt_texture: f32,
    pub lt_clarity: f32,
    pub lt_dehaze: f32,
    pub lt_vibrance: f32,
    pub lt_saturation: f32,
    pub lt_adjustment_bank: [f32; LOCAL_ADJUSTMENT_BANK_LEN],
    pub lt_hsl_bank: [f32; LOCAL_HSL_BANK_LEN],
    pub lt_curve_active: [u8; LOCAL_CURVE_ACTIVE_LEN],
    pub skin_smooth: f32,
    pub blemish: f32,
    pub keep_texture: f32,
    pub deoil: f32,
    pub skin_texture: f32,
    pub skin_glow: f32,
    pub skin_whiten: f32,
    pub skin_ruddy: f32,
    pub face_bright: f32,
    pub face_skin_uniform: f32,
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
    /// 1 = apply tone curves (default), 0 = bypass (pre-curve reference).
    pub apply_curve: f32,
}

// Compile-time ABI layout guard: any field added/resized on PmAdjustments must
// update the exported PM_* constants in lib.rs, or the crate stops compiling.
const _: () = {
    assert!(std::mem::size_of::<PmAdjustments>() == crate::PM_ADJUSTMENTS_SIZE);
    assert!(std::mem::offset_of!(PmAdjustments, lt_adjustment_bank) == crate::PM_ADJUSTMENTS_LT_ADJUSTMENT_BANK_OFFSET);
    assert!(std::mem::offset_of!(PmAdjustments, lt_hsl_bank) == crate::PM_ADJUSTMENTS_LT_HSL_BANK_OFFSET);
    assert!(std::mem::offset_of!(PmAdjustments, lt_curve_active) == crate::PM_ADJUSTMENTS_LT_CURVE_ACTIVE_OFFSET);
};

struct EngineBox {
    engine: ProductHalideEngine,
    last_error: Option<CString>,
}

struct SourceBox {
    decoded: Arc<DecodedImage>,
}

unsafe impl Send for EngineBox {}
unsafe impl Send for SourceBox {}

fn store_error(boxed: &mut EngineBox, error: anyhow::Error) -> *const c_char {
    let message =
        CString::new(format!("{error:#}")).unwrap_or_else(|_| CString::new("error").unwrap());
    let ptr = message.as_ptr();
    boxed.last_error = Some(message);
    ptr
}

fn params_from_adjustments(adjustments: *const PmAdjustments) -> AdjustParams {
    let mut params = AdjustParams::default();
    if adjustments.is_null() {
        return params;
    }
    let adj = unsafe { &*adjustments };
    params.exposure = adj.exposure;
    params.contrast = adj.contrast;
    params.highlights = adj.highlights;
    params.shadows = adj.shadows;
    params.whites = adj.whites;
    params.blacks = adj.blacks;
    params.brightness = adj.brightness;
    params.kelvin = adj.kelvin;
    params.tint = adj.tint;
    params.saturation = adj.saturation;
    params.vibrance = adj.vibrance;
    params.texture = adj.texture;
    params.clarity = adj.clarity;
    params.dehaze = adj.dehaze;
    params.sharpen = adj.sharpen;
    params.sharpen_radius = adj.sharpen_radius;
    params.sharpen_detail = adj.sharpen_detail;
    for sector in 0..8 {
        for component in 0..3 {
            params.hsl[sector][component] = adj.hsl[sector * 3 + component];
        }
    }
    params.lt_mask = adj.lt_mask;
    params.lt_semantic = adj.lt_semantic;
    params.lt_exposure = adj.lt_exposure;
    params.lt_contrast = adj.lt_contrast;
    params.lt_brightness = adj.lt_brightness;
    params.lt_highlights = adj.lt_highlights;
    params.lt_shadows = adj.lt_shadows;
    params.lt_whites = adj.lt_whites;
    params.lt_blacks = adj.lt_blacks;
    params.lt_texture = adj.lt_texture;
    params.lt_clarity = adj.lt_clarity;
    params.lt_dehaze = adj.lt_dehaze;
    params.lt_vibrance = adj.lt_vibrance;
    params.lt_saturation = adj.lt_saturation;
    params.lt_adjustment_bank = adj.lt_adjustment_bank;
    params.lt_hsl_bank = adj.lt_hsl_bank;
    params.lt_curve_active = adj.lt_curve_active;
    params.skin_smooth = adj.skin_smooth;
    params.blemish = adj.blemish;
    params.keep_texture = adj.keep_texture;
    params.deoil = adj.deoil;
    params.skin_texture = adj.skin_texture;
    params.skin_glow = adj.skin_glow;
    params.skin_whiten = adj.skin_whiten;
    params.skin_ruddy = adj.skin_ruddy;
    params.face_bright = adj.face_bright;
    params.face_skin_uniform = adj.face_skin_uniform;
    params.face_slim = adj.face_slim;
    params.face_small = adj.face_small;
    params.v_face = adj.v_face;
    params.chin_len = adj.chin_len;
    params.chin_sharp = adj.chin_sharp;
    params.eye_size = adj.eye_size;
    params.eye_dist = adj.eye_dist;
    params.nose_size = adj.nose_size;
    params.mouth_size = adj.mouth_size;
    params.mouth_width = adj.mouth_width;
    params.apply_curve = adj.apply_curve;
    params
}

macro_rules! engine_mut {
    ($handle:expr) => {
        &mut *(($handle as *mut EngineBox)
            .as_mut()
            .expect("null engine handle"))
    };
}

/// Spawn the engine with automatic backend selection (CUDA → OpenCL → CPU).
///
/// `worker_dir` must contain the three backend worker executables produced by
/// `scripts/build-halide-backend-workers.sh`.
///
/// # Safety
/// `worker_dir` must be a valid UTF-8 path or NULL. Caller owns the returned
/// handle and must release it with `pm_engine_free`.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_create(worker_dir: *const c_char) -> *mut PmEngine {
    if let Some(worker) = std::env::var_os("PM_HALIDE_WORKER") {
        let worker = PathBuf::from(worker);
        return match ProductHalideEngine::spawn(&worker) {
            Ok(engine) => Box::into_raw(Box::new(EngineBox {
                engine,
                last_error: None,
            })) as *mut PmEngine,
            Err(error) => {
                eprintln!(
                    "[pm-engine] configured worker {} failed: {error:#}",
                    worker.display()
                );
                std::ptr::null_mut()
            }
        };
    }
    let dir = if worker_dir.is_null() {
        std::env::current_exe()
            .ok()
            .and_then(|exe| exe.parent().map(|parent| parent.to_path_buf()))
            .unwrap_or_else(|| PathBuf::from("."))
    } else {
        PathBuf::from(CStr::from_ptr(worker_dir).to_string_lossy().as_ref())
    };
    let mut last_error = None;
    for backend in crate::backend_selection::HalideBackend::ORDERED {
        let worker_path = dir.join(backend.worker_name());
        match ProductHalideEngine::spawn_with_backend(&worker_path, backend) {
            Ok(engine) => {
                return Box::into_raw(Box::new(EngineBox { engine, last_error })) as *mut PmEngine
            }
            Err(error) => {
                last_error = Some(
                    CString::new(format!("{backend:?}: {error:#}"))
                        .unwrap_or_else(|_| CString::new("spawn error").unwrap()),
                );
            }
        }
    }
    std::ptr::null_mut()
}

/// # Safety
/// `handle` must originate from `pm_engine_create` and not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_free(handle: *mut PmEngine) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut EngineBox));
    }
}

/// Return the last error message, or NULL.
///
/// # Safety
/// `handle` must be a live engine handle.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_last_error(handle: *mut PmEngine) -> *const c_char {
    if handle.is_null() {
        return std::ptr::null();
    }
    let boxed = engine_mut!(handle);
    boxed
        .last_error
        .as_ref()
        .map_or(std::ptr::null(), |message| message.as_ptr())
}

/// Decode a photo (RAW or raster) into an engine source handle.
///
/// # Safety
/// `path` must be valid UTF-8. The returned handle belongs to the engine and
/// must be freed with `pm_source_free` after `pm_engine_load_source` succeeds.
#[no_mangle]
pub unsafe extern "C" fn pm_source_open(
    handle: *mut PmEngine,
    path: *const c_char,
) -> *mut PmSource {
    if handle.is_null() || path.is_null() {
        return std::ptr::null_mut();
    }
    let boxed = engine_mut!(handle);
    let path = PathBuf::from(CStr::from_ptr(path).to_string_lossy().as_ref());
    match crate::decode::decode_file(&path) {
        Ok(decoded) => Box::into_raw(Box::new(SourceBox {
            decoded: Arc::new(decoded),
        })) as *mut PmSource,
        Err(error) => {
            store_error(boxed, error);
            std::ptr::null_mut()
        }
    }
}

/// Retain a source for background native analysis.
///
/// # Safety
/// `handle` must be a live source handle. The returned handle is independently
/// owned and must be released with `pm_source_free`.
#[no_mangle]
pub unsafe extern "C" fn pm_source_retain(handle: *mut PmSource) -> *mut PmSource {
    let Some(source) = (handle as *mut SourceBox).as_ref() else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(SourceBox {
        decoded: source.decoded.clone(),
    })) as *mut PmSource
}

/// Rust-only borrowed access for the higher-level native editor facade.
///
/// # Safety
/// `handle` must remain live for the returned reference's entire use.
pub unsafe fn decoded_source<'a>(handle: *mut PmSource) -> Option<&'a DecodedImage> {
    (handle as *mut SourceBox)
        .as_ref()
        .map(|source| source.decoded.as_ref())
}

/// # Safety
/// `handle` must be a live source handle.
#[no_mangle]
pub unsafe extern "C" fn pm_source_free(handle: *mut PmSource) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut SourceBox));
    }
}

/// Source pixel dimensions.
///
/// # Safety
/// `handle` must be a live source handle.
#[no_mangle]
pub unsafe extern "C" fn pm_source_dimensions(
    handle: *mut PmSource,
    width: *mut u32,
    height: *mut u32,
) {
    if handle.is_null() || width.is_null() || height.is_null() {
        return;
    }
    let source = (handle as *mut SourceBox)
        .as_ref()
        .expect("null source handle");
    *width = source.decoded.width;
    *height = source.decoded.height;
}

/// As-shot white balance. Returns 0 and writes Kelvin/tint when the source
/// carries camera white balance (RAW), otherwise returns 1.
///
/// # Safety
/// `handle` must be a live source handle; out pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn pm_source_white_balance(
    handle: *mut PmSource,
    kelvin: *mut f32,
    tint: *mut f32,
) -> i32 {
    if handle.is_null() || kelvin.is_null() || tint.is_null() {
        return 1;
    }
    let source = (handle as *mut SourceBox)
        .as_ref()
        .expect("null source handle");
    match source.decoded.as_shot_wb {
        Some(wb) => {
            *kelvin = wb.kelvin;
            *tint = wb.tint;
            0
        }
        None => 1,
    }
}

/// Attach a decoded source to the engine. Returns 0 on success.
///
/// # Safety
/// Both handles must be alive; `source` must not be reused after success.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_load_source(
    handle: *mut PmEngine,
    source: *mut PmSource,
) -> i32 {
    if handle.is_null() || source.is_null() {
        return -1;
    }
    let boxed = engine_mut!(handle);
    let source = (source as *mut SourceBox)
        .as_ref()
        .expect("null source handle");
    let decoded = source.decoded.as_ref();
    match boxed.engine.load_source(decoded) {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

/// Restart an unavailable worker and replay the active source and sidecars.
/// Returns 0 on success.
///
/// # Safety
/// `handle` must be a live engine.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_retry_renderer(handle: *mut PmEngine) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let boxed = engine_mut!(handle);
    match boxed.engine.explicit_retry_renderer() {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

/// Upload tone-curve control points for one channel (0=master, 1=R, 2=G,
/// 3=B). `xy` holds `pairs` interleaved (x, y) floats in 0..1. Fewer than 2
/// points resets the channel to linear. Returns 0 on success.
///
/// # Safety
/// `handle` must be a live engine; `xy` must reference `pairs * 2` floats.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_curve_points(
    handle: *mut PmEngine,
    channel: u8,
    xy: *const f32,
    pairs: usize,
) -> i32 {
    if handle.is_null() || (xy.is_null() && pairs > 0) {
        return -1;
    }
    let boxed = engine_mut!(handle);
    let Some(value_count) = pairs.checked_mul(2) else {
        return -1;
    };
    let flat = if value_count > 0 {
        std::slice::from_raw_parts(xy, value_count)
    } else {
        &[]
    };
    let points: Vec<(f32, f32)> = flat.chunks_exact(2).map(|p| (p[0], p[1])).collect();
    match boxed.engine.set_curve_points(channel, &points) {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

/// Upload one local canonical record's curve (record 0..97, channel 0=master,
/// 1..3=RGB). The LUT remains fixed-size in the worker sidecar.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_local_curve_points(
    handle: *mut PmEngine,
    record: u8,
    channel: u8,
    xy: *const f32,
    pairs: usize,
) -> i32 {
    if handle.is_null()
        || record as usize >= crate::LOCAL_ADJUSTMENT_RECORDS
        || channel >= 4
        || (xy.is_null() && pairs > 0)
    {
        return -1;
    }
    let Some(value_count) = pairs.checked_mul(2) else {
        return -1;
    };
    let flat = if value_count == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(xy, value_count)
    };
    let points = flat
        .chunks_exact(2)
        .map(|point| (point[0], point[1]))
        .collect::<Vec<_>>();
    let boxed = engine_mut!(handle);
    match boxed
        .engine
        .set_local_curve_points(record, channel, &points)
    {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

/// Upload a custom U8 source-resolution mask bank with at most eight channels.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_custom_mask_bank(
    handle: *mut PmEngine,
    width: u32,
    height: u32,
    channels: u16,
    data: *const u8,
    len: usize,
) -> i32 {
    if handle.is_null() || data.is_null() || channels == 0 || channels as usize > 8 {
        return -1;
    }
    let Some(expected) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(channels as usize))
    else {
        return -1;
    };
    if len != expected {
        return -1;
    }
    let boxed = engine_mut!(handle);
    match boxed.engine.set_custom_mask_bank(
        width,
        height,
        channels,
        std::slice::from_raw_parts(data, len),
    ) {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

/// Render the current source at the given size. Caller frees with
/// `pm_frame_free`. Returns NULL on failure.
///
/// # Safety
/// `handle` must be a live engine; `adjustments` may be NULL for defaults.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_render(
    handle: *mut PmEngine,
    width: u32,
    height: u32,
    adjustments: *const PmAdjustments,
) -> *mut PmFrame {
    if handle.is_null() {
        return std::ptr::null_mut();
    }
    let boxed = engine_mut!(handle);
    let params = params_from_adjustments(adjustments);
    match boxed.engine.render_rgba(width, height, &params) {
        Ok(frame) => {
            let mut rgba = frame.rgba;
            let ptr = rgba.as_mut_ptr();
            std::mem::forget(rgba);
            Box::into_raw(Box::new(PmFrame {
                rgba: ptr,
                width: frame.width,
                height: frame.height,
                mip: frame.mip,
                gpu_ms: frame.gpu_ms,
            }))
        }
        Err(error) => {
            store_error(boxed, error);
            std::ptr::null_mut()
        }
    }
}

/// Export the current source as a full-resolution JPEG. Returns 0 on success.
///
/// # Safety
/// `handle` must be live, `path` must be valid UTF-8, and `adjustments` may be NULL.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_export_jpeg(
    handle: *mut PmEngine,
    path: *const c_char,
    quality: u8,
    adjustments: *const PmAdjustments,
) -> i32 {
    if handle.is_null() || path.is_null() {
        return -1;
    }
    let boxed = engine_mut!(handle);
    let params = params_from_adjustments(adjustments);
    let result = boxed
        .engine
        .export_rgba(&params)
        .and_then(|frame| crate::encode_jpeg(&frame, quality).map(|(jpeg, _)| jpeg))
        .and_then(|jpeg| {
            std::fs::write(
                PathBuf::from(CStr::from_ptr(path).to_string_lossy().as_ref()),
                jpeg,
            )
            .map_err(anyhow::Error::from)
        });
    match result {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

/// Upload the analyzer's face RGBA sidecar to the current engine source.
///
/// # Safety
/// `data` must reference exactly `width * height * 4` bytes for this call.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_face_mask_rgba(
    handle: *mut PmEngine,
    width: u32,
    height: u32,
    data: *const u8,
    len: usize,
) -> i32 {
    if handle.is_null() || data.is_null() {
        return -1;
    }
    let Some(expected) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
    else {
        return -1;
    };
    if len != expected {
        return -1;
    }
    let boxed = engine_mut!(handle);
    match boxed
        .engine
        .set_face_mask_rgba(width, height, std::slice::from_raw_parts(data, len))
    {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

/// Upload a person-major local semantic mask bank.
///
/// # Safety
/// `data` must reference exactly `width * height * channels` bytes for this call.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_local_mask_bank(
    handle: *mut PmEngine,
    width: u32,
    height: u32,
    channels: u16,
    data: *const u8,
    len: usize,
) -> i32 {
    if handle.is_null() || data.is_null() || channels == 0 {
        return -1;
    }
    let Some(expected) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(channels as usize))
    else {
        return -1;
    };
    if len != expected {
        return -1;
    }
    let boxed = engine_mut!(handle);
    match boxed.engine.set_local_mask_bank(
        width,
        height,
        channels,
        std::slice::from_raw_parts(data, len),
    ) {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

/// Upload cached ModelScope repair ROIs. Large source ROIs are split into the
/// existing bounded 1024px inpaint-atlas patches.
///
/// # Safety
/// `rects` contains count x [x,y,width,height]; `rgba` concatenates each RGBA8 patch.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_retouch_patches(
    handle: *mut PmEngine,
    count: u32,
    rects: *const u32,
    rects_len: usize,
    rgba: *const u8,
    rgba_len: usize,
) -> i32 {
    if handle.is_null() || count > 4 || rects_len != count as usize * 4 {
        return -1;
    }
    let boxed = engine_mut!(handle);
    if count == 0 {
        return match boxed.engine.set_inpaint_patches(&[]) {
            Ok(()) => 0,
            Err(error) => {
                store_error(boxed, error);
                -1
            }
        };
    }
    if rects.is_null() || rgba.is_null() {
        return -1;
    }
    let rects = std::slice::from_raw_parts(rects, rects_len);
    let rgba = std::slice::from_raw_parts(rgba, rgba_len);
    let mut offset = 0usize;
    let mut tile_rects = Vec::new();
    let mut tile_data = Vec::<Vec<u8>>::new();
    for patch in 0..count as usize {
        let rect = &rects[patch * 4..patch * 4 + 4];
        let [x0, y0, width, height] = [rect[0], rect[1], rect[2], rect[3]];
        let Some(length) = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
        else {
            return -1;
        };
        let Some(source) = rgba.get(offset..offset + length) else {
            return -1;
        };
        offset += length;
        for top in (0..height).step_by(1024) {
            for left in (0..width).step_by(1024) {
                let tile_width = (width - left).min(1024);
                let tile_height = (height - top).min(1024);
                let mut tile = vec![0u8; tile_width as usize * tile_height as usize * 4];
                for row in 0..tile_height as usize {
                    let source_start = ((top as usize + row) * width as usize + left as usize) * 4;
                    let target_start = row * tile_width as usize * 4;
                    tile[target_start..target_start + tile_width as usize * 4].copy_from_slice(
                        &source[source_start..source_start + tile_width as usize * 4],
                    );
                }
                tile_rects.push([x0 + left, y0 + top, tile_width, tile_height]);
                tile_data.push(tile);
            }
        }
    }
    if offset != rgba_len || tile_rects.len() > 16 {
        return -1;
    }
    let patches = tile_rects
        .iter()
        .zip(&tile_data)
        .map(|(rect, data)| (*rect, data.as_slice()))
        .collect::<Vec<_>>();
    match boxed.engine.set_inpaint_patches(&patches) {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_geometry_anchors(
    handle: *mut PmEngine,
    faces: u32,
    data: *const f32,
    len: usize,
) -> i32 {
    if handle.is_null() || faces > 8 {
        return -1;
    }
    let expected = faces as usize * 64 * 4;
    if len != expected || (expected > 0 && data.is_null()) {
        return -1;
    }
    let values = if expected == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(data, len)
    };
    let mut anchors = vec![[[0.0f32; 4]; 64]; faces as usize];
    for (face, output) in anchors.iter_mut().enumerate() {
        for (anchor, coordinates) in output.iter_mut().enumerate() {
            let offset = (face * 64 + anchor) * 4;
            coordinates.copy_from_slice(&values[offset..offset + 4]);
        }
    }
    let boxed = engine_mut!(handle);
    match boxed.engine.set_geometry_anchors(&anchors) {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn pm_engine_clear_analysis_masks(handle: *mut PmEngine) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let boxed = engine_mut!(handle);
    let result = boxed
        .engine
        .clear_face_mask()
        .and_then(|_| boxed.engine.set_local_mask(1, 1, &[0]))
        .and_then(|_| boxed.engine.set_geometry_anchors(&[]));
    match result {
        Ok(()) => 0,
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

/// Extract a bounded JPEG thumbnail without loading a render worker.
///
/// # Safety
/// `path` must be valid UTF-8. Caller frees the result with `pm_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn pm_thumbnail_jpeg(path: *const c_char, max_dim: u32) -> *mut PmBytes {
    if path.is_null() || max_dim == 0 {
        return std::ptr::null_mut();
    }
    let path = PathBuf::from(CStr::from_ptr(path).to_string_lossy().as_ref());
    match crate::decode::thumbnail(&path, max_dim) {
        Ok(mut bytes) => {
            let data = bytes.as_mut_ptr();
            let len = bytes.len();
            std::mem::forget(bytes);
            Box::into_raw(Box::new(PmBytes { data, len }))
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// # Safety
/// `bytes` must originate from `pm_thumbnail_jpeg` and not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn pm_bytes_free(bytes: *mut PmBytes) {
    if bytes.is_null() {
        return;
    }
    let boxed = Box::from_raw(bytes);
    drop(Vec::from_raw_parts(boxed.data, boxed.len, boxed.len));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_adjustments_preserve_extended_controls() {
        let mut native: PmAdjustments = unsafe { std::mem::zeroed() };
        assert_eq!(
            std::mem::size_of_val(&native.lt_adjustment_bank),
            crate::LOCAL_ADJUSTMENT_BANK_LEN * std::mem::size_of::<f32>()
        );
        assert_eq!(
            std::mem::size_of_val(&native.lt_hsl_bank),
            crate::LOCAL_HSL_BANK_LEN * std::mem::size_of::<f32>()
        );
        assert_eq!(
            std::mem::size_of_val(&native.lt_curve_active),
            crate::LOCAL_CURVE_ACTIVE_LEN
        );
        assert_eq!(std::mem::size_of::<PmAdjustments>(), crate::PM_ADJUSTMENTS_SIZE);
        assert_eq!(
            std::mem::offset_of!(PmAdjustments, lt_adjustment_bank),
            crate::PM_ADJUSTMENTS_LT_ADJUSTMENT_BANK_OFFSET
        );
        assert_eq!(
            std::mem::offset_of!(PmAdjustments, lt_hsl_bank),
            crate::PM_ADJUSTMENTS_LT_HSL_BANK_OFFSET
        );
        assert_eq!(
            std::mem::offset_of!(PmAdjustments, lt_curve_active),
            crate::PM_ADJUSTMENTS_LT_CURVE_ACTIVE_OFFSET
        );
        native.hsl[0] = 12.0;
        native.hsl[11] = -34.0;
        native.hsl[23] = 56.0;
        native.lt_mask = 3.0;
        native.lt_exposure = -1.25;
        native.skin_smooth = 42.0;
        native.keep_texture = 63.0;
        let params = params_from_adjustments(&native);
        assert_eq!(params.hsl[0][0], 12.0);
        assert_eq!(params.hsl[3][2], -34.0);
        assert_eq!(params.hsl[7][2], 56.0);
        assert_eq!(params.lt_mask, 3.0);
        assert_eq!(params.lt_exposure, -1.25);
        assert_eq!(params.skin_smooth, 42.0);
        assert_eq!(params.keep_texture, 63.0);
    }
}

/// # Safety
/// `frame` must originate from `pm_engine_render` and not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn pm_frame_free(frame: *mut PmFrame) {
    if frame.is_null() {
        return;
    }
    let boxed = Box::from_raw(frame);
    drop(Vec::from_raw_parts(
        boxed.rgba,
        (boxed.width as usize) * (boxed.height as usize) * 4,
        (boxed.width as usize) * (boxed.height as usize) * 4,
    ));
}
