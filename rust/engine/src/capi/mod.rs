//! C ABI bridge for the Qt desktop UI (and other native embedders).
//!
//! The Qt shell links `pm_engine` directly and drives the sealed Halide
//! pipeline through its sealed worker; no WebKit or node involved. All handles
//! are opaque pointers owned by the caller. Calls using the same engine must
//! be serialized, including JSON get/set and last_error; a serialized handle
//! may be moved between threads. Source handles retain immutable decoded data.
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
    /// Legacy editor stereo control; original effect binding remains under correction.
    pub neutral_gray_stereoscopic: f32,
    pub body_skin_uniform: f32,
    pub dark_circle: f32,
    pub teeth_white: f32,
    pub eye_bright: f32,
    pub eye_red: f32,
    pub teeth_brightness: f32,
    pub teeth_desaturation: f32,
    pub skin_temperature: f32,
    pub skin_tint: f32,
    /// Non-zero (1) when initialized via `pm_adjustments_default()`, authorizing overlay of extended fields.
    pub extended_flags: u32,
    pub sharpen_masking: f32,
    pub noise_reduction: f32,
    pub noise_reduction_detail: f32,
    pub noise_reduction_contrast: f32,
    pub color_noise: f32,
    pub color_noise_detail: f32,
    pub color_noise_smoothness: f32,
    pub ai_denoise_amount: f32,
    pub vignette: f32,
    pub vignette_mid: f32,
    pub vignette_style: f32,
    pub vignette_feather: f32,
    pub vignette_roundness: f32,
    pub vignette_highlights: f32,
    pub grain_amount: f32,
    pub grain_size: f32,
    pub grain_roughness: f32,
    pub calib_rh: f32,
    pub calib_rs: f32,
    pub calib_gh: f32,
    pub calib_gs: f32,
    pub calib_bh: f32,
    pub calib_bs: f32,
    pub bw_enabled: f32,
    pub bw_mix: [f32; 8],
    pub color_grading: [f32; 12],
    pub grading_blending: f32,
    pub grading_balance: f32,
    pub parametric_regions: [f32; 4],
    pub distortion: f32,
    pub chromatic_aberration: f32,
    pub keystone_v: f32,
    pub keystone_h: f32,
    pub silkworm: f32,
    pub body_slim: f32,
    pub long_legs: f32,
    pub fade: f32,
    pub soft_glow: f32,
    pub portrait_blur: f32,
    pub color_dispersion: f32,
    pub radial_blur: f32,
}

// Compile-time ABI layout guard: any field added/resized on PmAdjustments must
// update the exported PM_* constants in lib.rs, or the crate stops compiling.
const _: () = {
    assert!(std::mem::size_of::<PmAdjustments>() == crate::PM_ADJUSTMENTS_SIZE);
    assert!(std::mem::offset_of!(PmAdjustments, lt_adjustment_bank) == crate::PM_ADJUSTMENTS_LT_ADJUSTMENT_BANK_OFFSET);
    assert!(std::mem::offset_of!(PmAdjustments, lt_hsl_bank) == crate::PM_ADJUSTMENTS_LT_HSL_BANK_OFFSET);
    assert!(std::mem::offset_of!(PmAdjustments, lt_curve_active) == crate::PM_ADJUSTMENTS_LT_CURVE_ACTIVE_OFFSET);
    assert!(std::mem::offset_of!(PmAdjustments, neutral_gray_stereoscopic) == crate::PM_ADJUSTMENTS_NEUTRAL_GRAY_STEREOSCOPIC_OFFSET);
    assert!(std::mem::offset_of!(PmAdjustments, eye_red) == 16276);
    assert!(std::mem::offset_of!(PmAdjustments, teeth_brightness) == 16280);
    assert!(std::mem::offset_of!(PmAdjustments, teeth_desaturation) == 16284);
    assert!(std::mem::offset_of!(PmAdjustments, skin_temperature) == 16288);
    assert!(std::mem::offset_of!(PmAdjustments, skin_tint) == 16292);
    assert!(std::mem::offset_of!(PmAdjustments, extended_flags) == 16296);
    assert!(std::mem::offset_of!(PmAdjustments, radial_blur) == 16544);
    assert!(std::mem::size_of::<PmFrame>() == crate::PM_FRAME_SIZE);
    assert!(std::mem::size_of::<PmBytes>() == crate::PM_BYTES_SIZE);
};

#[no_mangle]
pub extern "C" fn pm_adjustments_default() -> PmAdjustments {
    let mut adj: PmAdjustments = unsafe { std::mem::zeroed() };
    let d = AdjustParams::default();
    adj.extended_flags = 1;
    adj.apply_curve = d.apply_curve;
    adj.sharpen_radius = d.sharpen_radius;
    adj.sharpen_detail = d.sharpen_detail;
    adj.keep_texture = d.keep_texture;
    adj.teeth_brightness = d.teeth_brightness;
    adj.teeth_desaturation = d.teeth_desaturation;
    adj.noise_reduction_detail = d.noise_reduction_detail;
    adj.color_noise_detail = d.color_noise_detail;
    adj.color_noise_smoothness = d.color_noise_smoothness;
    adj.vignette_mid = d.vignette_mid;
    adj.vignette_feather = d.vignette_feather;
    adj.grain_size = d.grain_size;
    adj.grain_roughness = d.grain_roughness;
    adj.grading_blending = d.grading_blending;
    adj
}

struct EngineBox {
    engine: ProductHalideEngine,
    last_error: Option<CString>,
    parameters: serde_json::Value,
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

use crate::parameter_document::{merge_json, normalized_params_json, typed_params};

unsafe fn effective_params(
    document: &mut serde_json::Value,
    adjustments: *const PmAdjustments,
) -> anyhow::Result<AdjustParams> {
    let params = params_from_adjustments(adjustments, typed_params(document)?);
    crate::halide_params::validate_finite_params(&params)?;
    if !adjustments.is_null() {
        merge_json(document, serde_json::to_value(params)?);
    }
    Ok(params)
}

// Caller guarantees a live, aligned PmAdjustments or NULL.
unsafe fn params_from_adjustments(adjustments: *const PmAdjustments, mut params: AdjustParams) -> AdjustParams {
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
    params.neutral_gray_stereoscopic = adj.neutral_gray_stereoscopic;
    params.body_skin_uniform = adj.body_skin_uniform;
    params.dark_circle = adj.dark_circle;
    params.teeth_white = adj.teeth_white;
    params.eye_bright = adj.eye_bright;
    params.eye_red = adj.eye_red;
    params.teeth_brightness = adj.teeth_brightness;
    params.teeth_desaturation = adj.teeth_desaturation;
    params.skin_temperature = adj.skin_temperature;
    params.skin_tint = adj.skin_tint;
    if (adj.extended_flags & 1) != 0 {
        params.sharpen_masking = adj.sharpen_masking;
        params.noise_reduction = adj.noise_reduction;
        params.noise_reduction_detail = adj.noise_reduction_detail;
        params.noise_reduction_contrast = adj.noise_reduction_contrast;
        params.color_noise = adj.color_noise;
        params.color_noise_detail = adj.color_noise_detail;
        params.color_noise_smoothness = adj.color_noise_smoothness;
        params.ai_denoise_amount = adj.ai_denoise_amount;
        params.vignette = adj.vignette;
        params.vignette_mid = adj.vignette_mid;
        params.vignette_style = adj.vignette_style;
        params.vignette_feather = adj.vignette_feather;
        params.vignette_roundness = adj.vignette_roundness;
        params.vignette_highlights = adj.vignette_highlights;
        params.grain_amount = adj.grain_amount;
        params.grain_size = adj.grain_size;
        params.grain_roughness = adj.grain_roughness;
        params.calib_rh = adj.calib_rh;
        params.calib_rs = adj.calib_rs;
        params.calib_gh = adj.calib_gh;
        params.calib_gs = adj.calib_gs;
        params.calib_bh = adj.calib_bh;
        params.calib_bs = adj.calib_bs;
        params.bw_enabled = adj.bw_enabled;
        params.bw_mix = adj.bw_mix;
        for w in 0..4 {
            for c in 0..3 {
                params.color_grading[w][c] = adj.color_grading[w * 3 + c];
            }
        }
        params.grading_blending = adj.grading_blending;
        params.grading_balance = adj.grading_balance;
        params.parametric_regions = adj.parametric_regions;
        params.distortion = adj.distortion;
        params.chromatic_aberration = adj.chromatic_aberration;
        params.keystone_v = adj.keystone_v;
        params.keystone_h = adj.keystone_h;
        params.silkworm = adj.silkworm;
        params.body_slim = adj.body_slim;
        params.long_legs = adj.long_legs;
        params.fade = adj.fade;
        params.soft_glow = adj.soft_glow;
        params.portrait_blur = adj.portrait_blur;
        params.color_dispersion = adj.color_dispersion;
        params.radial_blur = adj.radial_blur;
    }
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
                parameters: serde_json::to_value(AdjustParams::default()).expect("finite defaults"),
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
        let Ok(path) = CStr::from_ptr(worker_dir).to_str() else {
            return std::ptr::null_mut();
        };
        PathBuf::from(path)
    };
    for backend in crate::backend_selection::HalideBackend::ORDERED {
        let worker_path = dir.join(backend.worker_name());
        match ProductHalideEngine::spawn_with_backend(&worker_path, backend) {
            Ok(engine) => {
                return Box::into_raw(Box::new(EngineBox {
                    engine,
                    last_error: None,
                    parameters: serde_json::to_value(AdjustParams::default()).expect("finite defaults"),
                })) as *mut PmEngine
            }
            Err(error) => {
                eprintln!("[pm-engine] {backend}: {error:#}");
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

/// Replace the complete parameter document. Known fields use AdjustParams camelCase
/// names/defaults; unknown fields survive reads and compatibility-struct edits.
/// Returns 0 on success; invalid JSON leaves the previous document unchanged.
///
/// # Safety
/// `handle` must be live; `json` must be a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_params_json(handle: *mut PmEngine, json: *const c_char) -> i32 {
    if handle.is_null() || json.is_null() {
        return -1;
    }
    let boxed = engine_mut!(handle);
    match normalized_params_json(CStr::from_ptr(json).to_bytes()) {
        Ok(document) => {
            boxed.parameters = document;
            boxed.last_error = None;
            0
        }
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}

/// Return the full UTF-8 parameter JSON (not NUL-terminated). Free with pm_bytes_free.
///
/// # Safety
/// `handle` must be live or NULL. Calls on one handle must be serialized.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_get_params_json(handle: *mut PmEngine) -> *mut PmBytes {
    if handle.is_null() {
        return std::ptr::null_mut();
    }
    let boxed = engine_mut!(handle);
    match serde_json::to_vec(&boxed.parameters) {
        Ok(bytes) => owned_bytes(bytes),
        Err(error) => {
            store_error(boxed, error.into());
            std::ptr::null_mut()
        }
    }
}

/// Decode a photo (RAW or raster) into an engine source handle.
///
/// # Safety
/// `path` must be valid UTF-8. The returned handle belongs to the caller and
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
    let path = match CStr::from_ptr(path).to_str() {
        Ok(path) => PathBuf::from(path),
        Err(error) => {
            store_error(boxed, error.into());
            return std::ptr::null_mut();
        }
    };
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
/// Both handles must be alive. `source` remains caller-owned after the call.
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


mod render;
pub use render::*;

#[cfg(test)]
mod tests;
