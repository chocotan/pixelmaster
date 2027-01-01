//! The symbol selects the layout before any caller-owned memory is read.
//! The legacy by-value return cannot be changed to a larger struct either.
use super::*;

/// Original 110-record defaults for the unversioned C functions.
#[no_mangle]
pub extern "C" fn pm_adjustments_default() -> PmAdjustmentsV1 {
    PmAdjustmentsV1::defaults()
}

/// # Safety
/// The engine must be live and exclusively accessed. Width and height must be
/// writable. Pass NULL for document state, or the original 110-record layout.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_output_size(
    handle: *mut PmEngine,
    adjustments: *const PmAdjustmentsV1,
    width: *mut u32,
    height: *mut u32,
) -> i32 {
    render::output_size(handle, adjustments, width, height)
}

/// # Safety
/// The engine must be live and exclusively accessed. Pass NULL for document
/// state, or the original 110-record layout. Free results with pm_frame_free.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_render(
    handle: *mut PmEngine,
    width: u32,
    height: u32,
    adjustments: *const PmAdjustmentsV1,
) -> *mut PmFrame {
    render::render(handle, width, height, adjustments)
}

/// # Safety
/// The engine must be live and exclusively accessed. Path must be a valid
/// NUL-terminated UTF-8 string. Pass NULL for document state, or the original
/// 110-record layout.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_export_jpeg(
    handle: *mut PmEngine,
    path: *const c_char,
    quality: u8,
    adjustments: *const PmAdjustmentsV1,
) -> i32 {
    render::export_jpeg(handle, path, quality, adjustments)
}

/// Initialize 134-record defaults. Returns 0 on success and -1 for an invalid
/// pointer or size.
///
/// # Safety
/// Output must point to a writable, aligned buffer of the supplied byte count.
#[no_mangle]
pub unsafe extern "C" fn pm_adjustments_init_v2(output: *mut PmAdjustments, bytes: usize) -> i32 {
    if output.is_null() || !output.is_aligned() || bytes != crate::PM_ADJUSTMENTS_SIZE {
        return -1;
    }
    output.write(super::pm_adjustments_default());
    0
}

/// Apply a 134-record overlay to the document. Pass NULL as the adjustments
/// argument of subsequent output-size, render and export calls. On failure
/// the document stays unchanged and pm_engine_last_error reports the reason.
///
/// # Safety
/// The engine must be live and exclusively accessed. Input must point to an
/// initialized, aligned buffer of the supplied byte count.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_adjustments_v2(
    handle: *mut PmEngine,
    input: *const PmAdjustments,
    bytes: usize,
) -> i32 {
    if handle.is_null() {
        return -1;
    }
    let boxed = engine_mut!(handle);
    let result = (|| {
        anyhow::ensure!(
            !input.is_null() && input.is_aligned(),
            "invalid V2 adjustment pointer"
        );
        anyhow::ensure!(
            bytes == crate::PM_ADJUSTMENTS_SIZE,
            "invalid V2 adjustment size"
        );
        effective_params(&mut boxed.parameters, input)
    })();
    match result {
        Ok(_) => {
            boxed.last_error = None;
            0
        }
        Err(error) => {
            store_error(boxed, error);
            -1
        }
    }
}
