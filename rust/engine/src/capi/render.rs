use super::*;
use pm_render_contract::gpu_abi::warp_mode_b::ROWS_PER_FACE;

/// Accept NULL only for the empty curve reset. Rust tuples have no C layout
/// guarantee, so materialize the backend's points from the interleaved scalars.
unsafe fn curve_points(xy: *const f32, pairs: usize) -> Option<Vec<(f32, f32)>> {
    if pairs == 0 {
        return Some(Vec::new());
    }
    let values = pairs.checked_mul(2)?;
    if xy.is_null() || values > isize::MAX as usize / std::mem::size_of::<f32>() {
        return None;
    }
    let flat = unsafe { std::slice::from_raw_parts(xy, values) };
    Some(flat.as_chunks::<2>().0.iter().map(|&[x, y]| (x, y)).collect())
}

/// The caller owns the initialized bytes for the duration of the upload.
/// A mask buffer must be present even when a dimension is zero.
unsafe fn mask_bytes<'a>(
    width: u32, height: u32, channels: u16, data: *const u8, len: usize,
) -> Option<&'a [u8]> {
    if data.is_null() || channels == 0 || len > isize::MAX as usize {
        return None;
    }
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(usize::from(channels))?;
    if len != expected {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts(data, len) })
}

/// # Safety
/// `frame` must originate from `pm_engine_render` and not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn pm_frame_free(frame: *mut PmFrame) {
    if frame.is_null() {
        return;
    }
    let boxed = Box::from_raw(frame);
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(
        boxed.rgba,
        (boxed.width as usize) * (boxed.height as usize) * 4,
    )));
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
    if channel >= 4 {
        return -1;
    }
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let Some(points) = curve_points(xy, pairs) else { return -1 };
    boxed.backend_status(boxed.engine.set_curve_points(channel, &points))
}

/// Upload one local canonical record's curve (channel 0=master,
/// 1..3=RGB). The LUT remains fixed-size in the renderer sidecar.
#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_local_curve_points(
    handle: *mut PmEngine,
    record: u8,
    channel: u8,
    xy: *const f32,
    pairs: usize,
) -> i32 {
    if record as usize >= crate::LOCAL_ADJUSTMENT_RECORDS || channel >= 4 {
        return -1;
    }
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let Some(points) = curve_points(xy, pairs) else { return -1 };
    boxed.backend_status(boxed.engine.set_local_curve_points(record, channel, &points))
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
    if channels > 8 {
        return -1;
    }
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let Some(bank) = mask_bytes(width, height, channels, data, len) else { return -1 };
    boxed.backend_status(boxed.engine.set_custom_mask_bank(width, height, channels, bank))
}

/// Return the current crop's native output dimensions. Returns 0 on success.
///
/// # Safety
/// `handle` must be live; width/height must be writable u32 pointers. All calls
/// using the same handle must be serialized. NULL adjustments uses JSON state.
pub unsafe extern "C" fn pm_engine_output_size(
    handle: *mut PmEngine,
    adjustments: *const PmAdjustments,
    width: *mut u32,
    height: *mut u32,
) -> i32 {
    output_size(handle, adjustments, width, height)
}

pub(super) unsafe fn output_size<const A: usize, const H: usize, const F: usize>(
    handle: *mut PmEngine,
    adjustments: *const AdjustmentLayout<A, H, F>,
    width: *mut u32,
    height: *mut u32,
) -> i32 {
    if width.is_null() || height.is_null() { return -1; }
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let Some((w, h)) = boxed.with_adjustments(adjustments, |backend, params| {
        backend.output_size(params)
    }) else {
        return -1;
    };
    *width = w;
    *height = h;
    0
}

/// Render the current source at the given size. Caller frees with
/// `pm_frame_free`. Returns NULL on failure.
///
/// # Safety
/// `handle` must be a live engine; `adjustments` may be NULL to use the JSON state.
pub unsafe extern "C" fn pm_engine_render(
    handle: *mut PmEngine,
    width: u32,
    height: u32,
    adjustments: *const PmAdjustments,
) -> *mut PmFrame {
    render(handle, width, height, adjustments)
}

pub(super) unsafe fn render<const A: usize, const H: usize, const F: usize>(
    handle: *mut PmEngine,
    width: u32,
    height: u32,
    adjustments: *const AdjustmentLayout<A, H, F>,
) -> *mut PmFrame {
    let Some(boxed) = engine_mut(handle) else {
        return std::ptr::null_mut();
    };
    let Some(frame) = boxed.with_adjustments(adjustments, |backend, params| {
        backend.render_preview_rgba(width, height, params)
    }) else {
        return std::ptr::null_mut();
    };
    Box::into_raw(Box::new(PmFrame {
        rgba: Box::into_raw(frame.rgba.into_boxed_slice()) as *mut u8,
        width: frame.width,
        height: frame.height,
        mip: frame.mip,
        gpu_ms: frame.gpu_ms,
    }))
}

/// Export the current source as a full-resolution JPEG. Returns 0 on success.
///
/// # Safety
/// `handle` must be live, `path` must be valid UTF-8, and `adjustments` may be NULL.
pub unsafe extern "C" fn pm_engine_export_jpeg(
    handle: *mut PmEngine,
    path: *const c_char,
    quality: u8,
    adjustments: *const PmAdjustments,
) -> i32 {
    export_jpeg(handle, path, quality, adjustments)
}

pub(super) unsafe fn export_jpeg<const A: usize, const H: usize, const F: usize>(
    handle: *mut PmEngine,
    path: *const c_char,
    quality: u8,
    adjustments: *const AdjustmentLayout<A, H, F>,
) -> i32 {
    if path.is_null() {
        return -1;
    }
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let result = boxed.with_adjustments(adjustments, |backend, params| {
        let path = CStr::from_ptr(path).to_str()?;
        anyhow::ensure!((1..=100).contains(&quality), "JPEG quality must be 1..100");
        let frame = backend.export_rgba(params)?;
        anyhow::ensure!(frame.width <= u16::MAX as u32 && frame.height <= u16::MAX as u32,
            "JPEG dimensions exceed 65535");
        let (jpeg, _) = crate::encode_jpeg(&frame, quality)?;
        std::fs::write(path, jpeg)?;
        Ok(())
    });
    match result {
        Some(()) => 0,
        None => -1,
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
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let Some(rgba) = mask_bytes(width, height, 4, data, len) else { return -1 };
    boxed.backend_status(boxed.engine.set_face_mask_rgba(width, height, rgba))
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
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let Some(bank) = mask_bytes(width, height, channels, data, len) else { return -1 };
    boxed.backend_status(boxed.engine.set_local_mask_bank(width, height, channels, bank))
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
    const MAX_PATCHES: usize = 4;
    if count as usize > MAX_PATCHES || rects_len != count as usize * 4 {
        return -1;
    }
    let Some(boxed) = engine_mut(handle) else { return -1 };
    if count == 0 {
        return boxed.backend_status(boxed.engine.clear_inpaint_patches());
    }
    if rects.is_null() || rgba.is_null() || rgba_len > isize::MAX as usize {
        return -1;
    }
    let rects = std::slice::from_raw_parts(rects, rects_len);
    let rgba = std::slice::from_raw_parts(rgba, rgba_len);
    let mut offset = 0usize;
    // Check every byte range before allocating any owned patch data.
    let mut sources: [&[u8]; MAX_PATCHES] = [&[]; MAX_PATCHES];
    let rects = rects.as_chunks::<4>().0;
    for (rect, destination) in rects.iter().zip(&mut sources) {
        let Some(end) = (rect[2] as usize)
            .checked_mul(rect[3] as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .and_then(|length| offset.checked_add(length))
        else {
            return -1;
        };
        let Some(source) = rgba.get(offset..end) else {
            return -1;
        };
        *destination = source;
        offset = end;
    }
    if offset != rgba_len {
        return -1;
    }
    let patches: Vec<_> = rects.iter().zip(sources)
        .map(|(&rect, rgba)| (rect, rgba.to_vec(), false))
        .collect();
    // Replace the complete automatic patch bank, preserving the C ABI's non-manual flags.
    boxed.backend_status(boxed.engine.replace_inpaint_patches(&patches))
}

#[no_mangle]
pub unsafe extern "C" fn pm_engine_set_geometry_anchors(
    handle: *mut PmEngine,
    faces: u32,
    data: *const f32,
    len: usize,
) -> i32 {
    if faces as usize > pm_render_contract::semantics::PERSON_SLOTS {
        return -1;
    }
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let expected = faces as usize * ROWS_PER_FACE * 4;
    if len != expected || (expected > 0 && data.is_null()) {
        return -1;
    }
    let values = if expected == 0 {
        &[][..]
    } else {
        std::slice::from_raw_parts(data, len)
    };
    if values.iter().any(|value| !value.is_finite()) {
        return -1;
    }
    // The exact length check above guarantees whole faces and four-float points.
    let points = values.as_chunks::<4>().0;
    let anchors = points.as_chunks::<ROWS_PER_FACE>().0;
    boxed.backend_status(boxed.engine.set_geometry_anchors(anchors))
}

#[no_mangle]
pub unsafe extern "C" fn pm_engine_clear_analysis_masks(handle: *mut PmEngine) -> i32 {
    let Some(boxed) = engine_mut(handle) else { return -1 };
    let result = boxed
        .engine
        .set_face_mask_rgba(1, 1, &[0, 0, 0, 0])
        .and_then(|_| boxed.engine.set_local_mask_bank(1, 1, 1, &[0]))
        .and_then(|_| boxed.engine.set_geometry_anchors(&[]));
    boxed.backend_status(result)
}

/// Extract a bounded JPEG thumbnail without creating a renderer.
///
/// # Safety
/// `path` must be valid UTF-8. Caller frees the result with `pm_bytes_free`.
#[no_mangle]
pub unsafe extern "C" fn pm_thumbnail_jpeg(path: *const c_char, max_dim: u32) -> *mut PmBytes {
    if path.is_null() || max_dim == 0 {
        return std::ptr::null_mut();
    }
    let Ok(path) = CStr::from_ptr(path).to_str() else {
        return std::ptr::null_mut();
    };
    match crate::decode::thumbnail(Path::new(path), max_dim) {
        Ok(bytes) => owned_bytes(bytes),
        Err(_) => std::ptr::null_mut(),
    }
}

pub(crate) fn owned_bytes(bytes: Vec<u8>) -> *mut PmBytes {
    let len = bytes.len();
    let data = Box::into_raw(bytes.into_boxed_slice()) as *mut u8;
    Box::into_raw(Box::new(PmBytes { data, len }))
}

/// # Safety
/// `bytes` must originate from pm_thumbnail_jpeg or pm_engine_get_params_json;
/// its fields must be unchanged, and it must not be freed twice.
#[no_mangle]
pub unsafe extern "C" fn pm_bytes_free(bytes: *mut PmBytes) {
    if bytes.is_null() {
        return;
    }
    let boxed = Box::from_raw(bytes);
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(boxed.data, boxed.len)));
}

