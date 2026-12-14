//! C ABI v1 for the public PixelMaster SDK.
//!
//! The ABI owns no image-processing pipeline. Every operation delegates to
//! `pm_sdk::Session`. See `include/pm_sdk.h` for ownership and threading rules.

use std::any::Any;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use pm_sdk::{ExportOptions, PreviewOptions, Recipe, SdkConfig, Session};
use serde::de::DeserializeOwned;
use serde::Serialize;

pub const PM_SDK_ABI_V1: u32 = 1;
pub const PM_SDK_OK: i32 = 0;
pub const PM_SDK_INVALID_ARGUMENT: i32 = 1;
pub const PM_SDK_INVALID_JSON: i32 = 2;
pub const PM_SDK_UNSUPPORTED_VERSION: i32 = 3;
pub const PM_SDK_ERROR: i32 = 4;
pub const PM_SDK_PANIC: i32 = 5;
pub const PM_SDK_PIXEL_RGBA8: u32 = 1;
pub const PM_SDK_COLOR_SRGB: u32 = 1;

const MAX_JSON_BYTES: usize = 16 * 1024 * 1024;
const MAX_FRAME_PIXELS: u64 = 100_000_000;

/// Opaque handle; create and destroy through this ABI only.
#[repr(C)]
pub struct PmSdkSession {
    _private: [u8; 0],
}

struct SessionHandle {
    session: Session,
    last_error: Option<CString>,
}

/// Owned packed RGBA8 frame. Fields are read-only for C callers.
///
/// `origin_x/y` are zero for a full preview and source/output coordinates for
/// a region. `full_width/height` describe the uncropped render extent. The
/// buffer has straight alpha, top-left origin, and encoded sRGB RGB channels.
#[repr(C)]
pub struct PmSdkFrame {
    pub struct_size: u32,
    pub abi_version: u32,
    pub width: u32,
    pub height: u32,
    pub stride_bytes: u64,
    pub data_len: u64,
    pub pixel_format: u32,
    pub color_space: u32,
    pub origin_x: u32,
    pub origin_y: u32,
    pub full_width: u32,
    pub full_height: u32,
    pub gpu_ms: f64,
    pub data: *const u8,
}

// Own the pixels independently of the public length fields. Freeing a frame
// never reconstructs a Vec using a caller-visible length or capacity.
#[repr(C)]
struct FrameAllocation {
    frame: PmSdkFrame,
    _pixels: Box<[u8]>,
}

#[derive(Debug)]
struct Failure {
    code: i32,
    message: String,
}
type FfiResult<T> = Result<T, Failure>;

impl Failure {
    fn invalid(message: impl Into<String>) -> Self {
        Self {
            code: PM_SDK_INVALID_ARGUMENT,
            message: message.into(),
        }
    }
    fn sdk(error: impl std::fmt::Display) -> Self {
        Self {
            code: PM_SDK_ERROR,
            message: error.to_string(),
        }
    }
}

fn c_string(message: impl AsRef<str>) -> CString {
    // Error strings can originate from paths; keep embedded NULs printable.
    CString::new(message.as_ref().replace('\0', "\\0")).expect("NULs escaped")
}

fn panic_failure(payload: Box<dyn Any + Send>) -> Failure {
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string Rust panic");
    Failure {
        code: PM_SDK_PANIC,
        message: format!("SDK panic: {message}"),
    }
}

unsafe fn input_string<'a>(value: *const c_char, name: &str) -> FfiResult<&'a str> {
    if value.is_null() {
        return Err(Failure::invalid(format!("{name} is null")));
    }
    CStr::from_ptr(value)
        .to_str()
        .map_err(|_| Failure::invalid(format!("{name} must contain UTF-8")))
}

fn validate_json_numbers(value: &serde_json::Value) -> FfiResult<()> {
    match value {
        serde_json::Value::Number(number) => {
            let number = number.as_f64().ok_or_else(|| {
                Failure::invalid("JSON number cannot be represented as a finite value")
            })?;
            // Adjustment values ultimately enter a finite f32 parameter block.
            if !number.is_finite() || number.abs() > f32::MAX as f64 {
                return Err(Failure::invalid(
                    "JSON numeric value exceeds finite f32 bounds",
                ));
            }
        }
        serde_json::Value::String(text) if text.contains('\0') => {
            return Err(Failure::invalid("JSON strings must not contain NUL bytes"));
        }
        serde_json::Value::Array(values) => {
            for value in values {
                validate_json_numbers(value)?;
            }
        }
        serde_json::Value::Object(values) => {
            for value in values.values() {
                validate_json_numbers(value)?;
            }
        }
        _ => {}
    }
    Ok(())
}

unsafe fn parse_json<T: DeserializeOwned>(json: *const c_char, name: &str) -> FfiResult<T> {
    let text = input_string(json, name)?;
    if text.len() > MAX_JSON_BYTES {
        return Err(Failure::invalid(format!("{name} exceeds the 16 MiB limit")));
    }
    let value: serde_json::Value = serde_json::from_str(text).map_err(|error| Failure {
        code: PM_SDK_INVALID_JSON,
        message: format!("{name}: {error}"),
    })?;
    validate_json_numbers(&value)?;
    serde_json::from_value(value).map_err(|error| Failure {
        code: PM_SDK_INVALID_JSON,
        message: format!("{name}: {error}"),
    })
}

unsafe fn parse_recipe(json: *const c_char) -> FfiResult<Recipe> {
    let recipe: Recipe = parse_json(json, "recipe JSON")?;
    if recipe.version != 1 {
        return Err(Failure {
            code: PM_SDK_UNSUPPORTED_VERSION,
            message: format!("unsupported recipe version {} (expected 1)", recipe.version),
        });
    }
    recipe
        .validate()
        .map_err(|error| Failure::invalid(format!("recipe: {error:#}")))?;
    Ok(recipe)
}

fn boolean(value: i32, name: &str) -> FfiResult<bool> {
    match value {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(Failure::invalid(format!("{name} must be 0 or 1"))),
    }
}

fn dimensions(width: u32, height: u32) -> FfiResult<()> {
    if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
        return Err(Failure::invalid(
            "frame dimensions must be positive signed-32-bit values",
        ));
    }
    if u64::from(width) * u64::from(height) > MAX_FRAME_PIXELS {
        return Err(Failure::invalid(
            "frame dimensions exceed the 100 megapixel limit",
        ));
    }
    Ok(())
}

unsafe fn clear_json_output(output: *mut *mut c_char) -> FfiResult<()> {
    if output.is_null() {
        return Err(Failure::invalid("JSON output pointer is null"));
    }
    *output = ptr::null_mut();
    Ok(())
}

unsafe fn clear_frame_output(output: *mut *mut PmSdkFrame) -> FfiResult<()> {
    if output.is_null() {
        return Err(Failure::invalid("frame output pointer is null"));
    }
    *output = ptr::null_mut();
    Ok(())
}

unsafe fn json_output<T: Serialize>(value: &T, output: *mut *mut c_char) -> FfiResult<()> {
    let text = serde_json::to_string(value).map_err(Failure::sdk)?;
    *output = c_string(text).into_raw();
    Ok(())
}

fn owned_frame(
    width: u32,
    height: u32,
    rgba: Vec<u8>,
    gpu_ms: f64,
    origin: (u32, u32),
    full: (u32, u32),
) -> FfiResult<*mut PmSdkFrame> {
    dimensions(width, height)?;
    let expected = u64::from(width) * u64::from(height) * 4;
    if rgba.len() as u64 != expected {
        return Err(Failure::sdk(
            "SDK frame data length does not match RGBA8 dimensions",
        ));
    }
    if !gpu_ms.is_finite() || gpu_ms < 0.0 {
        return Err(Failure::sdk("SDK returned an invalid GPU duration"));
    }
    let pixels = rgba.into_boxed_slice();
    let frame = PmSdkFrame {
        struct_size: std::mem::size_of::<PmSdkFrame>() as u32,
        abi_version: PM_SDK_ABI_V1,
        width,
        height,
        stride_bytes: u64::from(width) * 4,
        data_len: expected,
        pixel_format: PM_SDK_PIXEL_RGBA8,
        color_space: PM_SDK_COLOR_SRGB,
        origin_x: origin.0,
        origin_y: origin.1,
        full_width: full.0,
        full_height: full.1,
        gpu_ms,
        data: pixels.as_ptr(),
    };
    let allocation = Box::new(FrameAllocation {
        frame,
        _pixels: pixels,
    });
    Ok(Box::into_raw(allocation).cast::<PmSdkFrame>())
}

unsafe fn session_operation(
    handle: *mut PmSdkSession,
    op: impl FnOnce(&mut SessionHandle) -> FfiResult<()>,
) -> i32 {
    if handle.is_null() {
        return PM_SDK_INVALID_ARGUMENT;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        let handle = &mut *handle.cast::<SessionHandle>();
        op(handle)
    }));
    let handle = &mut *handle.cast::<SessionHandle>();
    match result {
        Ok(Ok(())) => {
            handle.last_error = None;
            PM_SDK_OK
        }
        result => {
            let failure = match result {
                Ok(Err(failure)) => failure,
                Err(payload) => panic_failure(payload),
                Ok(Ok(())) => unreachable!(),
            };
            handle.last_error = Some(c_string(&failure.message));
            failure.code
        }
    }
}

/// ABI generation, independent of crate/package versions.
#[no_mangle]
pub extern "C" fn pm_sdk_v1_abi_version() -> u32 {
    // Constant-only entry point: no operation here can unwind.
    PM_SDK_ABI_V1
}

/// Create a session. On failure, `out_session` is NULL and optional `out_error`
/// receives an allocated UTF-8 error string (release with string_free).
///
/// # Safety
/// Input is a NUL-terminated UTF-8 string. Output pointers must be writable.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_session_create(
    config_json: *const c_char,
    out_session: *mut *mut PmSdkSession,
    out_error: *mut *mut c_char,
) -> i32 {
    if !out_error.is_null() {
        *out_error = ptr::null_mut();
    }
    let result = catch_unwind(AssertUnwindSafe(|| -> FfiResult<()> {
        if out_session.is_null() {
            return Err(Failure::invalid("session output pointer is null"));
        }
        *out_session = ptr::null_mut();
        let config: SdkConfig = parse_json(config_json, "config JSON")?;
        let session = Session::new(config).map_err(Failure::sdk)?;
        *out_session = Box::into_raw(Box::new(SessionHandle {
            session,
            last_error: None,
        }))
        .cast::<PmSdkSession>();
        Ok(())
    }));
    match result {
        Ok(Ok(())) => PM_SDK_OK,
        result => {
            let failure = match result {
                Ok(Err(failure)) => failure,
                Err(payload) => panic_failure(payload),
                Ok(Ok(())) => unreachable!(),
            };
            if !out_error.is_null() {
                *out_error = c_string(&failure.message).into_raw();
            }
            failure.code
        }
    }
}

/// Release a session; NULL is a no-op. Never destroy while an operation runs.
///
/// # Safety
/// A non-NULL handle must have been returned by this ABI and not yet destroyed.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_session_destroy(handle: *mut PmSdkSession) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !handle.is_null() {
            drop(Box::from_raw(handle.cast::<SessionHandle>()));
        }
    }));
}

/// Borrow the last operation error until the next operation or destruction.
/// Returns NULL for no error or a NULL session. Does not clear the error.
///
/// # Safety
/// The handle must be live or NULL. Calls on a handle must be serialized.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_last_error(handle: *const PmSdkSession) -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        handle
            .cast::<SessionHandle>()
            .as_ref()
            .and_then(|handle| handle.last_error.as_ref())
            .map_or(ptr::null(), |error| error.as_ptr())
    }))
    .unwrap_or(ptr::null())
}

/// Return default recipe JSON without loading any model or worker.
///
/// # Safety
/// Output pointers must be writable. Optional out_error owns its error string.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_default_recipe(
    out_json: *mut *mut c_char,
    out_error: *mut *mut c_char,
) -> i32 {
    if !out_error.is_null() {
        *out_error = ptr::null_mut();
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        clear_json_output(out_json)?;
        json_output(&Recipe::default(), out_json)
    }));
    match result {
        Ok(Ok(())) => PM_SDK_OK,
        result => {
            let failure = match result {
                Ok(Err(failure)) => failure,
                Err(payload) => panic_failure(payload),
                Ok(Ok(())) => unreachable!(),
            };
            if !out_error.is_null() {
                *out_error = c_string(&failure.message).into_raw();
            }
            failure.code
        }
    }
}

fn supports_export_format(format: &str) -> bool {
    matches!(format, "jpg" | "jpeg" | "png" | "tiff" | "tif")
}

/// Return C v1 capabilities without starting a worker or loading models.
///
/// # Safety
/// Handle must be live; out_json writable; calls on the handle serialized.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_capabilities(
    handle: *mut PmSdkSession,
    out_json: *mut *mut c_char,
) -> i32 {
    session_operation(handle, |handle| {
        clear_json_output(out_json)?;
        let mut caps = handle.session.capabilities();
        caps.export_formats
            .retain(|format| supports_export_format(format));
        for backend in &mut caps.render_backends {
            backend
                .supported_scopes
                .retain(|scope| !caps.hdr_export.supported_scopes.contains(scope));
        }
        caps.hdr_export.supported_scopes.clear();
        caps.hdr_export.limitations = vec!["C ABI v1 supports SDR export only".into()];
        json_output(&caps, out_json)
    })
}

/// # Safety
/// Handle must be live; out_json writable; calls on the handle serialized.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_probe_backend(
    handle: *mut PmSdkSession,
    out_json: *mut *mut c_char,
) -> i32 {
    session_operation(handle, |handle| {
        clear_json_output(out_json)?;
        let info = handle.session.probe_backend().map_err(Failure::sdk)?;
        json_output(&info, out_json)
    })
}

/// # Safety
/// Handle live, path UTF-8/NUL-terminated, out_json writable, calls serialized.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_open(
    handle: *mut PmSdkSession,
    path: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    session_operation(handle, |handle| {
        clear_json_output(out_json)?;
        let path = input_string(path, "photo path")?;
        if path.is_empty() {
            return Err(Failure::invalid("photo path is empty"));
        }
        let info = handle.session.open(path).map_err(Failure::sdk)?;
        json_output(&info, out_json)
    })
}

/// # Safety
/// Handle live, out_json writable, calls serialized. force must be 0 or 1.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_analyze(
    handle: *mut PmSdkSession,
    force: i32,
    out_json: *mut *mut c_char,
) -> i32 {
    session_operation(handle, |handle| {
        clear_json_output(out_json)?;
        let force = boolean(force, "force")?;
        let info = handle.session.analyze(force).map_err(Failure::sdk)?;
        json_output(&info, out_json)
    })
}

/// # Safety
/// Handle live, JSON NUL-terminated UTF-8, output writable, calls serialized.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_render_preview(
    handle: *mut PmSdkSession,
    recipe_json: *const c_char,
    max_width: u32,
    max_height: u32,
    neutral_compare: i32,
    out_frame: *mut *mut PmSdkFrame,
) -> i32 {
    session_operation(handle, |handle| {
        clear_frame_output(out_frame)?;
        dimensions(max_width, max_height)?;
        let neutral_compare = boolean(neutral_compare, "neutral_compare")?;
        let recipe = parse_recipe(recipe_json)?;
        let rendered = handle
            .session
            .render_preview(
                &recipe,
                PreviewOptions {
                    max_width,
                    max_height,
                    neutral_compare,
                },
            )
            .map_err(Failure::sdk)?;
        *out_frame = owned_frame(
            rendered.width,
            rendered.height,
            rendered.rgba,
            rendered.gpu_ms,
            (0, 0),
            (rendered.width, rendered.height),
        )?;
        Ok(())
    })
}

/// # Safety
/// Same contract as render_preview; coordinates must not overflow signed i32.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_render_region(
    handle: *mut PmSdkSession,
    recipe_json: *const c_char,
    origin_x: u32,
    origin_y: u32,
    width: u32,
    height: u32,
    neutral_compare: i32,
    out_frame: *mut *mut PmSdkFrame,
) -> i32 {
    session_operation(handle, |handle| {
        clear_frame_output(out_frame)?;
        dimensions(width, height)?;
        if origin_x
            .checked_add(width)
            .filter(|v| *v <= i32::MAX as u32)
            .is_none()
            || origin_y
                .checked_add(height)
                .filter(|v| *v <= i32::MAX as u32)
                .is_none()
        {
            return Err(Failure::invalid(
                "region coordinates exceed signed-32-bit bounds",
            ));
        }
        let neutral_compare = boolean(neutral_compare, "neutral_compare")?;
        let recipe = parse_recipe(recipe_json)?;
        let rendered = handle
            .session
            .render_region(&recipe, origin_x, origin_y, width, height, neutral_compare)
            .map_err(Failure::sdk)?;
        *out_frame = owned_frame(
            rendered.width,
            rendered.height,
            rendered.rgba,
            rendered.gpu_ms,
            (rendered.origin_x, rendered.origin_y),
            (rendered.full_width, rendered.full_height),
        )?;
        Ok(())
    })
}

/// # Safety
/// Handle live, both JSON inputs UTF-8/NUL-terminated, output writable, serialized.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_export(
    handle: *mut PmSdkSession,
    recipe_json: *const c_char,
    options_json: *const c_char,
    out_json: *mut *mut c_char,
) -> i32 {
    session_operation(handle, |handle| {
        clear_json_output(out_json)?;
        let recipe = parse_recipe(recipe_json)?;
        let options: ExportOptions = parse_json(options_json, "export options JSON")?;
        if options.path.as_os_str().is_empty() {
            return Err(Failure::invalid("export path is empty"));
        }
        if !(1..=100).contains(&options.quality) {
            return Err(Failure::invalid("export quality must be between 1 and 100"));
        }
        if !supports_export_format(&options.format.to_ascii_lowercase()) {
            return Err(Failure::invalid("export format must be jpg, png, or tiff"));
        }
        let result = handle
            .session
            .export(&recipe, options)
            .map_err(Failure::sdk)?;
        json_output(&result, out_json)
    })
}

/// Free any allocated JSON or creation-error string from this ABI. NULL is safe.
///
/// # Safety
/// Pointer must be an unchanged allocation from this ABI, freed exactly once.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_string_free(value: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !value.is_null() {
            drop(CString::from_raw(value));
        }
    }));
}

/// Free a frame and its pixels. NULL is safe; borrowed frame data is not freed separately.
///
/// # Safety
/// Pointer must be a frame allocated by this ABI, freed exactly once.
#[no_mangle]
pub unsafe extern "C" fn pm_sdk_v1_frame_free(frame: *mut PmSdkFrame) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !frame.is_null() {
            drop(Box::from_raw(frame.cast::<FrameAllocation>()));
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_layout_is_fixed_on_64_bit_hosts() {
        assert_eq!(pm_sdk_v1_abi_version(), 1);
        assert_eq!(std::mem::offset_of!(FrameAllocation, frame), 0);
        assert_eq!(std::mem::offset_of!(PmSdkFrame, stride_bytes), 16);
        assert_eq!(std::mem::offset_of!(PmSdkFrame, data_len), 24);
        assert_eq!(std::mem::offset_of!(PmSdkFrame, gpu_ms), 56);
        assert_eq!(std::mem::offset_of!(PmSdkFrame, data), 64);
        #[cfg(target_pointer_width = "64")]
        assert_eq!(std::mem::size_of::<PmSdkFrame>(), 72);
    }

    #[test]
    fn allocated_frame_owns_pixels_without_exposing_vec_capacity() {
        let mut rgba = Vec::with_capacity(8192);
        rgba.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let frame = owned_frame(2, 1, rgba, 0.0, (7, 11), (100, 200)).unwrap();
        unsafe {
            assert_eq!((*frame).stride_bytes, 8);
            assert_eq!((*frame).data_len, 8);
            assert_eq!((*frame).origin_x, 7);
            assert_eq!(
                std::slice::from_raw_parts((*frame).data, 8),
                &[1, 2, 3, 4, 5, 6, 7, 8]
            );
            pm_sdk_v1_frame_free(frame);
            pm_sdk_v1_frame_free(ptr::null_mut());
            pm_sdk_v1_string_free(ptr::null_mut());
            pm_sdk_v1_session_destroy(ptr::null_mut());
        }
    }

    #[test]
    fn invalid_frames_and_bounds_are_rejected_before_allocation() {
        assert!(owned_frame(2, 2, vec![0; 15], 0.0, (0, 0), (2, 2)).is_err());
        assert!(owned_frame(1, 1, vec![0; 4], f64::NAN, (0, 0), (1, 1)).is_err());
        assert!(owned_frame(1, 1, vec![0; 4], -1.0, (0, 0), (1, 1)).is_err());
        assert!(dimensions(0, 1).is_err());
        assert!(dimensions(u32::MAX, 1).is_err());
        assert!(dimensions(20_000, 20_000).is_err());
        assert!(dimensions(10_000, 10_000).is_ok());
        assert!(boolean(-1, "force").is_err());
        assert!(boolean(2, "force").is_err());
    }

    #[test]
    fn null_handles_and_output_pointers_are_safe() {
        unsafe {
            assert_eq!(
                pm_sdk_v1_probe_backend(ptr::null_mut(), ptr::null_mut()),
                PM_SDK_INVALID_ARGUMENT
            );
            assert_eq!(
                pm_sdk_v1_open(ptr::null_mut(), ptr::null(), ptr::null_mut()),
                PM_SDK_INVALID_ARGUMENT
            );
            assert_eq!(
                pm_sdk_v1_analyze(ptr::null_mut(), 0, ptr::null_mut()),
                PM_SDK_INVALID_ARGUMENT
            );
            assert_eq!(
                pm_sdk_v1_render_preview(ptr::null_mut(), ptr::null(), 1, 1, 0, ptr::null_mut()),
                PM_SDK_INVALID_ARGUMENT
            );
            assert_eq!(
                pm_sdk_v1_render_region(
                    ptr::null_mut(),
                    ptr::null(),
                    0,
                    0,
                    1,
                    1,
                    0,
                    ptr::null_mut()
                ),
                PM_SDK_INVALID_ARGUMENT
            );
            assert_eq!(
                pm_sdk_v1_export(ptr::null_mut(), ptr::null(), ptr::null(), ptr::null_mut()),
                PM_SDK_INVALID_ARGUMENT
            );
            assert!(pm_sdk_v1_last_error(ptr::null()).is_null());
        }
    }

    #[test]
    fn create_errors_are_owned_and_available_without_a_handle() {
        unsafe {
            let mut handle = ptr::null_mut();
            let mut error = ptr::null_mut();
            let status = pm_sdk_v1_session_create(ptr::null(), &mut handle, &mut error);
            assert_eq!(status, PM_SDK_INVALID_ARGUMENT);
            assert!(handle.is_null());
            assert!(!error.is_null());
            assert!(CStr::from_ptr(error).to_str().unwrap().contains("null"));
            pm_sdk_v1_string_free(error);

            let malformed = c_string("{");
            let status = pm_sdk_v1_session_create(malformed.as_ptr(), &mut handle, &mut error);
            assert_eq!(status, PM_SDK_INVALID_JSON);
            assert!(handle.is_null());
            assert!(!error.is_null());
            pm_sdk_v1_string_free(error);

            let status = pm_sdk_v1_session_create(malformed.as_ptr(), ptr::null_mut(), &mut error);
            assert_eq!(status, PM_SDK_INVALID_ARGUMENT);
            pm_sdk_v1_string_free(error);
        }
    }

    #[test]
    fn invalid_utf8_and_nonfinite_json_are_rejected_without_sdk_calls() {
        unsafe {
            assert!(input_string(b"\xff\0".as_ptr().cast(), "test").is_err());
            for json in [
                "{\"params\":{\"exposure\":NaN}}",
                "{\"params\":{\"exposure\":1e400}}",
            ] {
                let json = c_string(json);
                assert!(parse_recipe(json.as_ptr()).is_err());
            }
            let too_large = c_string("{\"params\":{\"exposure\":1e39}}");
            assert!(parse_recipe(too_large.as_ptr()).is_err());
            let nul_path = c_string("{\"dcpProfilePath\":\"bad\\u0000path\"}");
            assert!(parse_recipe(nul_path.as_ptr()).is_err());
            let version = c_string("{\"version\":2}");
            let failure = parse_recipe(version.as_ptr())
                .err()
                .expect("version rejected");
            assert_eq!(failure.code, PM_SDK_UNSUPPORTED_VERSION);
        }
    }

    #[test]
    fn default_recipe_is_owned_json_and_requires_no_runtime() {
        unsafe {
            let mut json = ptr::null_mut();
            let mut error = ptr::null_mut();
            assert_eq!(pm_sdk_v1_default_recipe(&mut json, &mut error), PM_SDK_OK);
            assert!(error.is_null());
            let parsed: serde_json::Value =
                serde_json::from_str(CStr::from_ptr(json).to_str().unwrap()).unwrap();
            assert_eq!(parsed["version"], 1);
            pm_sdk_v1_string_free(json);
            assert_eq!(
                pm_sdk_v1_default_recipe(ptr::null_mut(), &mut error),
                PM_SDK_INVALID_ARGUMENT
            );
            assert!(!error.is_null());
            pm_sdk_v1_string_free(error);
        }
    }

    #[test]
    fn panic_guard_updates_handle_error_and_success_clears_it() {
        let session = Session::new(SdkConfig::default()).expect("lazy session needs no runtime");
        let raw = Box::into_raw(Box::new(SessionHandle {
            session,
            last_error: None,
        }))
        .cast::<PmSdkSession>();
        unsafe {
            assert_eq!(
                session_operation(raw, |_| panic!("controlled test panic")),
                PM_SDK_PANIC
            );
            let first = pm_sdk_v1_last_error(raw);
            assert!(!first.is_null());
            assert!(CStr::from_ptr(first)
                .to_str()
                .unwrap()
                .contains("controlled test panic"));
            assert_eq!(
                pm_sdk_v1_last_error(raw),
                first,
                "reading does not clear the error"
            );
            assert_eq!(session_operation(raw, |_| Ok(())), PM_SDK_OK);
            assert!(pm_sdk_v1_last_error(raw).is_null());
            pm_sdk_v1_session_destroy(raw);
        }
    }

    #[test]
    fn panic_payloads_are_reported_as_stable_codes_and_printable_errors() {
        let failure = panic_failure(Box::new(String::from("test\0panic")));
        assert_eq!(failure.code, PM_SDK_PANIC);
        assert_eq!(
            c_string(failure.message).to_str().unwrap(),
            "SDK panic: test\\0panic"
        );
    }
}
