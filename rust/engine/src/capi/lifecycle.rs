use super::*;

/// Create the in-process wgpu renderer. The legacy path argument is ignored.
///
/// # Safety
/// Caller owns the returned handle and must release it with `pm_engine_free`.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_create(_worker_dir: *const c_char) -> *mut PmEngine {
    match WgpuBackend::new() {
        Ok(engine) => Box::into_raw(Box::new(EngineBox {
            engine,
            last_error: None,
            parameters: serde_json::to_value(AdjustParams::default()).expect("finite defaults"),
        })) as *mut PmEngine,
        Err(error) => {
            eprintln!("[pm-engine] wgpu renderer creation failed: {error:#}");
            std::ptr::null_mut()
        }
    }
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
    handle.cast::<EngineBox>().as_ref()
        .and_then(|boxed| boxed.last_error.as_ref())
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
    if json.is_null() {
        return -1;
    }
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let result = normalized_params_json(CStr::from_ptr(json).to_bytes())
        .map(|document| boxed.parameters = document);
    boxed.document_status(result)
}

/// Return the full UTF-8 parameter JSON (not NUL-terminated). Free with pm_bytes_free.
///
/// # Safety
/// `handle` must be live or NULL. Calls on one handle must be serialized.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_get_params_json(handle: *mut PmEngine) -> *mut PmBytes {
    let Some(boxed) = engine_mut(handle) else {
        return std::ptr::null_mut();
    };
    match serde_json::to_vec(&boxed.parameters) {
        Ok(bytes) => owned_bytes(bytes),
        Err(error) => {
            boxed.store_error(error.into());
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
    if path.is_null() {
        return std::ptr::null_mut();
    }
    let Some(boxed) = engine_mut(handle) else {
        return std::ptr::null_mut();
    };
    let decoded = CStr::from_ptr(path).to_str()
        .map_err(anyhow::Error::from)
        .and_then(|path| crate::decode::decode_file(Path::new(path)));
    match decoded {
        Ok(decoded) => Box::into_raw(Box::new(SourceBox {
            decoded: Arc::new(decoded),
        })) as *mut PmSource,
        Err(error) => {
            boxed.store_error(error);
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
    if width.is_null() || height.is_null() {
        return;
    }
    let Some(source) = decoded_source(handle) else { return };
    *width = source.width;
    *height = source.height;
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
    if kelvin.is_null() || tint.is_null() {
        return 1;
    }
    match decoded_source(handle).and_then(|source| source.as_shot_wb) {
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
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let Some(decoded) = decoded_source(source) else { return -1 };
    boxed.backend_status(boxed.engine.load_source(decoded))
}

/// Request explicit renderer recovery; returns an error if unsupported by the backend.
/// Returns 0 on success.
///
/// # Safety
/// `handle` must be a live engine.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_retry_renderer(handle: *mut PmEngine) -> i32 {
    let Some(boxed) = engine_mut(handle) else { return -1 };
    boxed.backend_status(boxed.engine.explicit_retry_renderer())
}
