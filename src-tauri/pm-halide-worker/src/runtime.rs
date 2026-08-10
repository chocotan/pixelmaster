#[cfg(feature = "halide-aot")]
use anyhow::Context;
use anyhow::{bail, Result};
use pm_render_contract::{CandidateCase, GpuIdentity, RenderExtent, RenderMetrics};
#[cfg(feature = "halide-aot")]
use std::ffi::{c_char, CStr};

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
    assert!(std::mem::size_of::<NativeGpuIdentity>() == 336);
    assert!(std::mem::offset_of!(NativeGpuIdentity, name) == 16);
    assert!(std::mem::offset_of!(NativeGpuIdentity, uuid) == 272);
    assert!(std::mem::size_of::<NativeRenderMetrics>() == 80);
    assert!(std::mem::offset_of!(NativeRenderMetrics, checksum) == 48);
    assert!(std::mem::offset_of!(NativeRenderMetrics, non_finite_inputs) == 72);
};

#[cfg(feature = "halide-aot")]
unsafe extern "C" {
    fn pm_u1_probe(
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
}

#[cfg(feature = "halide-aot")]
pub fn probe() -> Result<GpuIdentity> {
    let mut native = NativeGpuIdentity {
        device_index: -1,
        compute_capability_major: 0,
        compute_capability_minor: 0,
        cuda_driver_api_version: 0,
        name: [0; 256],
        uuid: [0; 64],
    };
    let mut error = [0 as c_char; ERROR_CAPACITY];
    let status = unsafe { pm_u1_probe(&mut native, error.as_mut_ptr(), error.len()) };
    check_native(status, &error, "CUDA probe")?;
    Ok(GpuIdentity {
        backend: "cuda".to_owned(),
        device_index: native.device_index,
        name: char_array(&native.name)?,
        uuid: char_array(&native.uuid)?,
        compute_capability_major: native.compute_capability_major,
        compute_capability_minor: native.compute_capability_minor,
        cuda_driver_api_version: native.cuda_driver_api_version,
        nvidia_kernel_driver: nvidia_kernel_driver().unwrap_or_else(|| "unknown".to_owned()),
        halide_target: "host-cuda-cuda_capability_86".to_owned(),
        ptx_target: "sm_86".to_owned(),
    })
}

#[cfg(not(feature = "halide-aot"))]
pub fn probe() -> Result<GpuIdentity> {
    bail!("pm-halide-worker was built without the development-only halide-aot feature")
}

#[cfg(feature = "halide-aot")]
pub fn render(
    extent: RenderExtent,
    case: CandidateCase,
    exposure: f32,
    samples: u32,
) -> Result<RenderMetrics> {
    if samples == 0 {
        bail!("candidate sample count must be non-zero");
    }
    let mut native = NativeRenderMetrics {
        submit_p95_ms: 0.0,
        submit_p99_ms: 0.0,
        device_sync_p95_ms: 0.0,
        readback_p95_ms: 0.0,
        total_p95_ms: 0.0,
        total_p99_ms: 0.0,
        checksum: 0,
        mean_luma: 0.0,
        min_channel: 0,
        max_channel: 0,
        _padding: [0; 6],
        non_finite_inputs: 0,
    };
    let mut error = [0 as c_char; ERROR_CAPACITY];
    let status = unsafe {
        pm_u1_run(
            extent.width,
            extent.height,
            case.as_u32(),
            exposure,
            samples,
            &mut native,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    check_native(status, &error, "Halide CUDA render")?;
    Ok(metrics_from_native(extent, case, exposure, samples, native))
}

#[cfg(not(feature = "halide-aot"))]
pub fn render(
    _extent: RenderExtent,
    _case: CandidateCase,
    _exposure: f32,
    _samples: u32,
) -> Result<RenderMetrics> {
    bail!("pm-halide-worker was built without the development-only halide-aot feature")
}

#[cfg(feature = "halide-aot")]
pub fn render_external(
    extent: RenderExtent,
    source_rgb: &[f32],
    samples: u32,
) -> Result<RenderMetrics> {
    let expected = usize::try_from(extent.pixels())
        .ok()
        .and_then(|pixels| pixels.checked_mul(3))
        .context("external source size overflow")?;
    if source_rgb.len() != expected || samples == 0 {
        bail!("external source or sample count does not match the render contract");
    }
    let mut native = NativeRenderMetrics {
        submit_p95_ms: 0.0,
        submit_p99_ms: 0.0,
        device_sync_p95_ms: 0.0,
        readback_p95_ms: 0.0,
        total_p95_ms: 0.0,
        total_p99_ms: 0.0,
        checksum: 0,
        mean_luma: 0.0,
        min_channel: 0,
        max_channel: 0,
        _padding: [0; 6],
        non_finite_inputs: 0,
    };
    let mut error = [0 as c_char; ERROR_CAPACITY];
    let status = unsafe {
        pm_u1_run_external(
            extent.width,
            extent.height,
            source_rgb.as_ptr(),
            source_rgb.len(),
            samples,
            &mut native,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    check_native(status, &error, "Halide CUDA external-source render")?;
    Ok(metrics_from_native(
        extent,
        CandidateCase::Ramp,
        0.0,
        samples,
        native,
    ))
}

#[cfg(not(feature = "halide-aot"))]
pub fn render_external(
    _extent: RenderExtent,
    _source_rgb: &[f32],
    _samples: u32,
) -> Result<RenderMetrics> {
    bail!("pm-halide-worker was built without the development-only halide-aot feature")
}

#[cfg(feature = "halide-aot")]
fn metrics_from_native(
    extent: RenderExtent,
    case: CandidateCase,
    exposure: f32,
    samples: u32,
    native: NativeRenderMetrics,
) -> RenderMetrics {
    RenderMetrics {
        extent,
        case,
        exposure,
        samples,
        command_wall_ms: 0.0,
        submit_p95_ms: native.submit_p95_ms,
        submit_p99_ms: native.submit_p99_ms,
        device_sync_p95_ms: native.device_sync_p95_ms,
        readback_p95_ms: native.readback_p95_ms,
        total_p95_ms: native.total_p95_ms,
        total_p99_ms: native.total_p99_ms,
        checksum: native.checksum,
        mean_luma: native.mean_luma,
        min_channel: native.min_channel,
        max_channel: native.max_channel,
        non_finite_inputs: native.non_finite_inputs,
    }
}

#[cfg(feature = "halide-aot")]
fn check_native(status: i32, error: &[c_char], operation: &str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let detail = char_array(error).unwrap_or_else(|_| "invalid native error text".to_owned());
    bail!("{operation} failed ({status}): {detail}")
}

#[cfg(feature = "halide-aot")]
fn char_array(value: &[c_char]) -> Result<String> {
    let cstr = CStr::from_bytes_until_nul(unsafe {
        std::slice::from_raw_parts(value.as_ptr().cast::<u8>(), value.len())
    })
    .context("native string has no terminator")?;
    cstr.to_str()
        .context("native string is not UTF-8")
        .map(str::to_owned)
}

#[cfg(feature = "halide-aot")]
fn nvidia_kernel_driver() -> Option<String> {
    let version = std::fs::read_to_string("/proc/driver/nvidia/version").ok()?;
    version
        .split_whitespace()
        .find(|part| {
            part.chars()
                .all(|value| value.is_ascii_digit() || value == '.')
                && part.matches('.').count() == 2
        })
        .map(str::to_owned)
}
