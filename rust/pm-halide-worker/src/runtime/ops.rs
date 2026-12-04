use super::*;

pub fn prepare_ai_input(
    rgba: &[u8],
    width: u32,
    height: u32,
    model: TensorModel,
    transform: &AiTransform,
    mask: Option<&[u8]>,
) -> Result<Vec<f32>> {
    #[cfg(feature = "halide-aot")]
    {
        let (model_width, model_height) = model.input_extent();
        let image_values = usize::try_from(u64::from(model_width) * u64::from(model_height) * 3)?;
        let values = image_values
            + if model == TensorModel::Lama {
                usize::try_from(u64::from(model_width) * u64::from(model_height))?
            } else {
                0
            };
        let mut output = vec![0.0f32; values];
        let (mask_ptr, mask_len) =
            mask.map_or((std::ptr::null(), 0), |value| (value.as_ptr(), value.len()));
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u3_ai_prepare_host(
                rgba.as_ptr(),
                rgba.len(),
                width,
                height,
                model_index(model),
                transform.source_from_output.as_ptr(),
                mask_ptr,
                mask_len,
                output.as_mut_ptr(),
                output.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U3 AI input preparation")?;
        Ok(output)
    }
    #[cfg(not(feature = "halide-aot"))]
    {
        let _ = (rgba, width, height, model, transform, mask);
        bail!("AI input preparation requires the development-only halide-aot feature")
    }
}

pub fn finite_ai_output(input: &[f32]) -> Result<Vec<f32>> {
    #[cfg(feature = "halide-aot")]
    {
        let mut output = vec![0.0; input.len()];
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u3_ai_finite_copy_host(
                input.as_ptr(),
                input.len(),
                output.as_mut_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U3 finite AI output")?;
        Ok(output)
    }
    #[cfg(not(feature = "halide-aot"))]
    {
        let _ = input;
        bail!("AI output postprocessing requires the development-only halide-aot feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn postprocess_parser(
    logits: &[f32],
    width: u32,
    height: u32,
    classes: u32,
    model: TensorModel,
    rgba: &[u8],
    output_width: u32,
    output_height: u32,
) -> Result<Vec<u8>> {
    #[cfg(feature = "halide-aot")]
    {
        let (artifact_width, artifact_height, channels) = if model == TensorModel::FaceParser {
            (width, height, 4)
        } else {
            (output_width, output_height, 1)
        };
        let mut artifact =
            vec![
                0u8;
                usize::try_from(u64::from(artifact_width) * u64::from(artifact_height) * channels)?
            ];
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u3_ai_parser_postprocess_host(
                logits.as_ptr(),
                logits.len(),
                width,
                height,
                classes,
                model_index(model),
                rgba.as_ptr(),
                rgba.len(),
                output_width,
                output_height,
                artifact.as_mut_ptr(),
                artifact.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U3 parser postprocess")?;
        Ok(artifact)
    }
    #[cfg(not(feature = "halide-aot"))]
    {
        let _ = (
            logits,
            width,
            height,
            classes,
            model,
            rgba,
            output_width,
            output_height,
        );
        bail!("AI parser postprocessing requires the development-only halide-aot feature")
    }
}

#[allow(clippy::too_many_arguments)]
pub fn postprocess_lama(
    prediction: &[f32],
    prediction_width: u32,
    prediction_height: u32,
    original: &[u8],
    width: u32,
    height: u32,
    mask: &[u8],
) -> Result<Vec<u8>> {
    #[cfg(feature = "halide-aot")]
    {
        let mut artifact = vec![0u8; usize::try_from(u64::from(width) * u64::from(height) * 4)?];
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u3_ai_lama_postprocess_host(
                prediction.as_ptr(),
                prediction.len(),
                prediction_width,
                prediction_height,
                original.as_ptr(),
                original.len(),
                width,
                height,
                mask.as_ptr(),
                mask.len(),
                artifact.as_mut_ptr(),
                artifact.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U3 LaMa postprocess")?;
        Ok(artifact)
    }
    #[cfg(not(feature = "halide-aot"))]
    {
        let _ = (
            prediction,
            prediction_width,
            prediction_height,
            original,
            width,
            height,
            mask,
        );
        bail!("AI LaMa postprocessing requires the development-only halide-aot feature")
    }
}

#[cfg(feature = "halide-aot")]
const fn model_index(model: TensorModel) -> i32 {
    match model {
        TensorModel::Scrfd => 0,
        TensorModel::Landmark => 1,
        TensorModel::Pose => 2,
        TensorModel::FaceParser => 3,
        TensorModel::BodyParser => 4,
        TensorModel::Lama => 5,
        TensorModel::RawNindBayer => 6,
    }
}

#[cfg(feature = "halide-aot")]
pub fn probe() -> Result<GpuIdentity> {
    let backend = env!("PM_HALIDE_BACKEND");
    let mut native = NativeGpuIdentity {
        device_index: -1,
        compute_capability_major: 0,
        compute_capability_minor: 0,
        cuda_driver_api_version: 0,
        name: [0; 256],
        uuid: [0; 64],
        platform_name: [0; 256],
        platform_vendor: [0; 256],
        device_vendor: [0; 256],
        device_type: [0; 32],
    };
    if backend == "cuda" {
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe { pm_u1_probe(&mut native, error.as_mut_ptr(), error.len()) };
        check_native(status, &error, "CUDA identity probe")?;
    } else if backend == "opencl" {
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe { pm_u1_probe_opencl(&mut native, error.as_mut_ptr(), error.len()) };
        check_native(status, &error, "OpenCL identity probe")?;
        // Pin stock Halide to the exact device selected and attested above before
        // its OpenCL runtime performs its first lazy context initialization.
        std::env::set_var("HL_GPU_DEVICE", native.device_index.to_string());
    } else if backend == "metal" {
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe { pm_u1_probe_metal(&mut native, error.as_mut_ptr(), error.len()) };
        check_native(status, &error, "Metal identity probe")?;
    }

    // Every selectable backend must execute both a representative render and
    // the product's mandatory source-cache/preview path in this process.
    let metrics = render(RenderExtent::preview(8, 8)?, CandidateCase::Neutral, 0.0, 1)
        .with_context(|| format!("{backend} backend execution probe"))?;
    if metrics.checksum == 0 {
        bail!("{backend} backend execution probe returned an empty frame");
    }
    probe_source_cache(backend)?;

    if backend == "cpu" {
        return Ok(GpuIdentity {
            backend: backend.to_owned(),
            device_index: -1,
            name: cpu_model_name().unwrap_or_else(|| "Host CPU".to_owned()),
            uuid: String::new(),
            compute_capability_major: 0,
            compute_capability_minor: 0,
            cuda_driver_api_version: 0,
            nvidia_kernel_driver: String::new(),
            halide_target: env!("PM_HALIDE_TARGET").to_owned(),
            ptx_target: String::new(),
            platform_name: String::new(),
            platform_vendor: String::new(),
            device_vendor: String::new(),
            device_type: "cpu".to_owned(),
        });
    }

    Ok(GpuIdentity {
        backend: backend.to_owned(),
        device_index: native.device_index,
        name: char_array(&native.name)?,
        uuid: char_array(&native.uuid)?,
        compute_capability_major: native.compute_capability_major,
        compute_capability_minor: native.compute_capability_minor,
        cuda_driver_api_version: native.cuda_driver_api_version,
        nvidia_kernel_driver: if backend == "cuda" {
            nvidia_kernel_driver().unwrap_or_else(|| "unknown".to_owned())
        } else {
            String::new()
        },
        halide_target: env!("PM_HALIDE_TARGET").to_owned(),
        ptx_target: if backend == "cuda" {
            "sm_86".to_owned()
        } else {
            String::new()
        },
        platform_name: char_array(&native.platform_name)?,
        platform_vendor: char_array(&native.platform_vendor)?,
        device_vendor: if backend == "cuda" {
            "NVIDIA".to_owned()
        } else {
            char_array(&native.device_vendor)?
        },
        device_type: if backend == "cuda" {
            "gpu".to_owned()
        } else {
            char_array(&native.device_type)?
        },
    })
}

#[cfg(feature = "halide-aot")]
fn probe_source_cache(backend: &str) -> Result<()> {
    let one = half::f16::from_f32(1.0).to_bits().to_ne_bytes();
    let mid = half::f16::from_f32(0.25).to_bits().to_ne_bytes();
    let mut rgba_f16 = Vec::with_capacity(2 * 2 * 4 * 2);
    for _ in 0..4 {
        for channel in 0..4 {
            rgba_f16.extend_from_slice(if channel == 3 { &one } else { &mid });
        }
    }
    let mut cache = NativeSourceCache::build(&rgba_f16, 2, 2, SourceEncoding::LinearSrgb)
        .with_context(|| format!("{backend} product source-cache probe"))?;
    let frame = cache
        .render(RenderExtent::preview(2, 2)?)
        .with_context(|| format!("{backend} product source-preview probe"))?;
    if frame.len() != 16 || frame.iter().all(|byte| *byte == 0) {
        bail!("{backend} product source probe returned an empty frame");
    }
    let extent = RenderExtent::preview(2, 2)?;
    let adjusted = cache
        .render_adjusted_region(
            RenderRegion::preview(extent),
            RenderPurpose::Preview,
            &RenderParameterBlock::default(),
        )
        .with_context(|| format!("{backend} fused product render probe"))?;
    if adjusted.len() != 16 || adjusted.iter().all(|byte| *byte == 0) {
        bail!("{backend} fused product render probe returned an empty frame");
    }
    Ok(())
}

#[cfg(feature = "halide-aot")]
fn cpu_model_name() -> Option<String> {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("model name\t: ").map(str::to_owned))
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
pub(super) fn metrics_from_native(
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
pub(super) fn check_native(status: i32, error: &[c_char], operation: &str) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    let detail = char_array(error).unwrap_or_else(|_| "invalid native error text".to_owned());
    bail!("{operation} failed ({status}): {detail}")
}

#[cfg(all(test, feature = "halide-aot"))]
mod idle_cache_tests {
    use super::*;
    use pm_render_contract::{SidecarKind, SourceRgbStatisticsRegion};

    #[test]
    fn native_idle_trim_preserves_resumed_render_ai_export_and_statistics() {
        let source: Vec<u8> = (0..8 * 8)
            .flat_map(|pixel| {
                [pixel as f32 / 128.0, 0.2, 0.4, 1.0]
                    .into_iter()
                    .flat_map(|value| half::f16::from_f32(value).to_le_bytes())
            })
            .collect();
        let mut cache = NativeSourceCache::build(&source, 8, 8, SourceEncoding::LinearSrgb).unwrap();
        cache
            .load_render_sidecar(SidecarKind::FaceMask, &[127; 8 * 8 * 4], 8, 8, 4)
            .unwrap();
        cache
            .load_local_tone(SidecarKind::SubjectMask, &[63; 8 * 8], 8, 8, 1)
            .unwrap();
        cache.load_custom_mask(&[191; 8 * 8], 8, 8, 1).unwrap();
        let extent = RenderExtent::preview(8, 8).unwrap();
        let region = RenderRegion::preview(extent);
        let mut parameters = RenderParameterBlock::default();
        let index = pm_render_contract::render_parameter_index::LOCAL_ADJUSTMENT_BANK;
        let (mask,semantic)=pm_render_contract::local_adjustment_address(102).unwrap();
        parameters.set(pm_render_contract::render_parameter_index::LOCAL_ADJUSTMENT_COUNT,1.0);
        parameters.set(index,f32::from(mask)*32.0+f32::from(semantic));
        parameters.set(index+1,0.75);
        let before_ai = cache.render(extent).unwrap();
        let before_preview = cache
            .render_adjusted_region(region, RenderPurpose::Preview, &parameters)
            .unwrap();
        let before_export = cache
            .render_adjusted_region(region, RenderPurpose::ExportTile, &parameters)
            .unwrap();
        let before_statistics = cache
            .rgb_statistics(SourceRgbStatisticsRegion::WholeSourceAnalysis)
            .unwrap();
        let neutral=cache.render_adjusted_region(region,RenderPurpose::Preview,&RenderParameterBlock::default()).unwrap();
        assert_ne!(before_preview,neutral,"nonzero custom local edit must exercise retained sidecars");
        for _ in 0..2 {
            cache.trim_device_cache().unwrap();
            assert_eq!(cache.render(extent).unwrap(), before_ai);
            assert_eq!(
                cache.render_adjusted_region(region, RenderPurpose::Preview, &parameters).unwrap(),
                before_preview
            );
            assert_eq!(
                cache.render_adjusted_region(region, RenderPurpose::ExportTile, &parameters).unwrap(),
                before_export
            );
            assert_eq!(
                cache.rgb_statistics(SourceRgbStatisticsRegion::WholeSourceAnalysis).unwrap(),
                before_statistics
            );
        }
    }
}

#[cfg(feature = "halide-aot")]
pub(super) fn char_array(value: &[c_char]) -> Result<String> {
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
