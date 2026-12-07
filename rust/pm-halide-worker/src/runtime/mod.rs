#[cfg(feature = "halide-aot")]
use anyhow::Context;
use anyhow::{bail, Result};
use pm_render_contract::{
    AiTransform, CandidateCase, GpuIdentity, RenderExtent, RenderMetrics, RenderParameterBlock,
    RenderPurpose, RenderRegion, SourceEncoding, TensorModel,
};
#[cfg(feature = "halide-aot")]
use std::ffi::{c_char, c_void, CStr};

#[cfg(feature = "halide-aot")]
const ERROR_CAPACITY: usize = 512;

#[cfg(feature = "halide-aot")]
#[repr(C)]
struct NativeGpuIdentity {
    device_index: i32,
    compute_capability_major: i32,
    compute_capability_minor: i32,
    cuda_driver_api_version: i32,
    name: [c_char; 256],
    uuid: [c_char; 64],
    platform_name: [c_char; 256],
    platform_vendor: [c_char; 256],
    device_vendor: [c_char; 256],
    device_type: [c_char; 32],
}

#[cfg(feature = "halide-aot")]
#[repr(C)]
struct NativeRenderMetrics {
    submit_p95_ms: f64,
    submit_p99_ms: f64,
    device_sync_p95_ms: f64,
    readback_p95_ms: f64,
    total_p95_ms: f64,
    total_p99_ms: f64,
    checksum: u64,
    mean_luma: f64,
    min_channel: u8,
    max_channel: u8,
    _padding: [u8; 6],
    non_finite_inputs: u64,
}

#[cfg(feature = "halide-aot")]
const _: () = {
    assert!(std::mem::size_of::<NativeGpuIdentity>() == 1136);
    assert!(std::mem::offset_of!(NativeGpuIdentity, name) == 16);
    assert!(std::mem::offset_of!(NativeGpuIdentity, uuid) == 272);
    assert!(std::mem::offset_of!(NativeGpuIdentity, platform_name) == 336);
    assert!(std::mem::offset_of!(NativeGpuIdentity, device_type) == 1104);
    assert!(std::mem::size_of::<NativeRenderMetrics>() == 80);
    assert!(std::mem::offset_of!(NativeRenderMetrics, checksum) == 48);
    assert!(std::mem::offset_of!(NativeRenderMetrics, non_finite_inputs) == 72);
};

#[cfg(feature = "halide-aot")]
unsafe extern "C" {
    fn pm_custom_mask_build(handle:*mut c_void,records:*const f32,record_count:u32,slots:*const f32,
        width:u32,height:u32,diagnostic_slot:i32,bank:*mut u8,bank_len:usize,overlay:*mut u8,overlay_len:usize,
        overlay_width:u32,overlay_height:u32,source_affine:*const f32,error:*mut c_char,capacity:usize)->i32;
    fn pm_remove_diagnostics(handle: *mut c_void, input: *const u8, width: u32,
        height: u32, sensitivity: u32, rgba: *mut u8, byte_len: usize,
        error: *mut c_char, capacity: usize) -> i32;
    fn pm_remove_source_cache_preview(handle: *mut c_void, x: u32, y: u32,
        width: u32, height: u32, rgba: *mut u8, byte_len: usize,
        error: *mut c_char, capacity: usize) -> i32;
    fn pm_remove_evaluate(handle: *mut c_void, points: *const f32, count: u32,
        mode: u32, rect: *const u32, params: *const f32, rgba: *mut u8,
        rgba_len: usize, scores: *mut f32, error: *mut c_char, capacity: usize) -> i32;
    fn pm_u1_probe(
        identity: *mut NativeGpuIdentity,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u1_probe_opencl(
        identity: *mut NativeGpuIdentity,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u1_probe_metal(
        identity: *mut NativeGpuIdentity,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u1_run(
        width: u32,
        height: u32,
        candidate_case: u32,
        exposure: f32,
        samples: u32,
        metrics: *mut NativeRenderMetrics,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u1_run_external(
        width: u32,
        height: u32,
        source_rgb: *const f32,
        source_values: usize,
        samples: u32,
        metrics: *mut NativeRenderMetrics,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u3_source_cache_create(
        rgba_f16: *const u8,
        byte_len: usize,
        width: u32,
        height: u32,
        encoding: i32,
        out_handle: *mut *mut c_void,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u3_source_cache_render(
        handle: *mut c_void,
        width: u32,
        height: u32,
        rgba8: *mut u8,
        byte_len: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u3_source_cache_render_affine(
        handle: *mut c_void,
        width: u32,
        height: u32,
        source_from_output: *const f32,
        rgba8: *mut u8,
        byte_len: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u3_source_cache_rebuild_analysis(
        handle: *mut c_void,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u8_source_cache_rgb_statistics(
        handle: *mut c_void,
        origin_x: i32,
        origin_y: i32,
        region_width: i32,
        region_height: i32,
        use_analysis_proxy: i32,
        rgb: *mut f32,
        rgb_count: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u4_source_cache_load_byte_sidecar(
        handle: *mut c_void,
        slot: u32,
        bytes: *const u8,
        byte_len: usize,
        width: u32,
        height: u32,
        channels: u32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u6_source_cache_load_inpaint(
        handle: *mut c_void,
        bytes: *const u8,
        byte_len: usize,
        width: u32,
        height: u32,
        channels: u32,
        source_revision: u64,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u4_source_cache_load_float_sidecar(
        handle: *mut c_void,
        slot: u32,
        values: *const f32,
        value_count: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u4_source_cache_load_geometry(
        handle: *mut c_void,
        anchors: *const f32,
        anchor_values: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u4_source_cache_load_warp_field(
        handle: *mut c_void,
        warp_xy: *const f32,
        width: u32,
        height: u32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u4_source_cache_load_local_tone(
        handle: *mut c_void,
        slot: u32,
        coverage: *const u8,
        byte_len: usize,
        width: u32,
        height: u32,
        channels: u32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u4_source_cache_load_custom_mask(
        handle: *mut c_void,
        bytes: *const u8,
        byte_len: usize,
        width: u32,
        height: u32,
        channels: u32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u4_source_cache_render_region(
        handle: *mut c_void,
        width: u32,
        height: u32,
        origin_x: u32,
        origin_y: u32,
        canvas_width: u32,
        canvas_height: u32,
        halo: u32,
        rgba8: *mut u8,
        byte_len: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u5_source_cache_render_region(
        handle: *mut c_void,
        parameters: *const f32,
        parameter_count: usize,
        purpose: i32,
        width: u32,
        height: u32,
        origin_x: u32,
        origin_y: u32,
        canvas_width: u32,
        canvas_height: u32,
        halo: u32,
        rgba8: *mut u8,
        byte_len: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u3_source_cache_destroy(handle: *mut c_void);
    fn pm_u3_source_cache_trim_device(
        handle: *mut c_void,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u3_ai_prepare_host(
        rgba: *const u8,
        rgba_len: usize,
        width: u32,
        height: u32,
        model: i32,
        source_from_output: *const f32,
        mask: *const u8,
        mask_len: usize,
        output: *mut f32,
        output_values: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u3_ai_finite_copy_host(
        input: *const f32,
        values: usize,
        output: *mut f32,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u3_ai_parser_postprocess_host(
        logits: *const f32,
        logits_values: usize,
        width: u32,
        height: u32,
        classes: u32,
        model: i32,
        rgba: *const u8,
        rgba_len: usize,
        output_width: u32,
        output_height: u32,
        artifact: *mut u8,
        artifact_len: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
    fn pm_u3_ai_lama_postprocess_host(
        prediction: *const f32,
        prediction_values: usize,
        prediction_width: u32,
        prediction_height: u32,
        original: *const u8,
        original_len: usize,
        width: u32,
        height: u32,
        mask: *const u8,
        mask_len: usize,
        artifact: *mut u8,
        artifact_len: usize,
        error: *mut c_char,
        error_capacity: usize,
    ) -> i32;
}


mod cache;
mod ops;

pub use cache::NativeSourceCache;
pub use ops::{finite_ai_output, postprocess_lama, postprocess_parser, prepare_ai_input, probe, render, render_external};
