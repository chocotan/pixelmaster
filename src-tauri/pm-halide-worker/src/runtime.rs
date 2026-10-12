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

#[cfg(feature = "halide-aot")]
pub struct NativeSourceCache {
    handle: *mut c_void,
}

#[cfg(feature = "halide-aot")]
unsafe impl Send for NativeSourceCache {}

#[cfg(feature = "halide-aot")]
impl NativeSourceCache {
    pub(crate) fn denoise_handle(&mut self)->*mut c_void {self.handle}
    pub fn custom_mask(&mut self,request:&pm_render_contract::CustomMaskRequest)->Result<(Vec<u8>,Option<Vec<u8>>)> {
        request.validate()?;let controls=request.document.pack_controls()?;let extent=request.proxy_extent();
        let mut bank=vec![0;extent.pixels() as usize*8];
        let overlay_descriptor=request.overlay_descriptor()?;
        let (overlay_width,overlay_height)=overlay_descriptor.map_or((0,0),|d|(d.width,d.height));
        let mut overlay=overlay_descriptor.map(|d|vec![0;d.byte_len as usize]);
        let affine=request.diagnostic_transform.as_ref().map_or([
            request.source_width as f32/extent.width as f32,0.0,0.0,
            0.0,request.source_height as f32/extent.height as f32,0.0],|t|t.source_from_output);
        let mut error=[0 as c_char;ERROR_CAPACITY];
        let status=unsafe {pm_custom_mask_build(self.handle,controls.records.as_ptr().cast(),controls.records.len() as u32,
            controls.slots.as_ptr().cast(),extent.width,extent.height,request.diagnostic_slot.map_or(-1,i32::from),
            bank.as_mut_ptr(),bank.len(),overlay.as_mut().map_or(std::ptr::null_mut(),|o|o.as_mut_ptr()),
            overlay.as_ref().map_or(0,|o|o.len()),overlay_width,overlay_height,affine.as_ptr(),error.as_mut_ptr(),error.len())};
        check_native(status,&error,"custom mask AOT")?;Ok((bank,overlay))
    }
    pub fn remove_diagnostics(&mut self, op: &pm_render_contract::RemoveDiagnostic, input: Option<&[u8]>) -> Result<Vec<u8>> {
        op.validate()?;
        let len=op.width as usize*op.height as usize*4;
        anyhow::ensure!(op.visualize == input.is_some() && input.is_none_or(|bytes| bytes.len()==len), "invalid Remove diagnostic input");
        let mut rgba=vec![0;len];
        let mut error=[0 as c_char; ERROR_CAPACITY];
        let status=unsafe { pm_remove_diagnostics(self.handle,input.map_or(std::ptr::null(),|b| b.as_ptr()),
            op.width,op.height,u32::from(op.sensitivity),rgba.as_mut_ptr(),rgba.len(),error.as_mut_ptr(),error.len()) };
        check_native(status,&error,"Remove diagnostics AOT")?;
        Ok(rgba)
    }
    pub fn remove(&mut self, op: &pm_render_contract::RemoveOperation, scoring: bool) -> Result<Vec<u8>> {
        op.validate()?;
        let mut params = [op.radius, op.feather, op.opacity, op.offset[0], op.offset[1],
            op.radius, 0.5, 0.5, 0.0, 0.0, 0.0];
        if let Some(eye) = &op.eye {
            params[5] = eye.radius_y;
            params[6] = eye.pupil_size;
            params[7] = eye.darken;
            if let Some([x, y]) = eye.catchlight {
                params[8] = 1.0;
                params[9] = x;
                params[10] = y;
            }
        }
        let points: Vec<f32> = op.points.iter().flatten().copied().collect();
        let mut rgba = if scoring { Vec::new() } else { vec![0; op.rect[2] as usize * op.rect[3] as usize * 4] };
        let mut scores = [0.0f32;48];
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe { pm_remove_evaluate(self.handle, points.as_ptr(), op.points.len() as u32,
            op.mode as u32, op.rect.as_ptr(), params.as_ptr(),
            if scoring { std::ptr::null_mut() } else { rgba.as_mut_ptr() }, rgba.len(),
            if scoring { scores.as_mut_ptr() } else { std::ptr::null_mut() }, error.as_mut_ptr(),error.len()) };
        check_native(status,&error,"Remove AOT")?;
        if scoring { Ok(scores.iter().flat_map(|v| v.to_le_bytes()).collect()) } else { Ok(rgba) }
    }
    pub fn build(
        rgba_f16: &[u8],
        width: u32,
        height: u32,
        encoding: SourceEncoding,
    ) -> Result<Self> {
        let mut handle = std::ptr::null_mut();
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let encoding = match encoding {
            SourceEncoding::LinearSrgb => 0,
            SourceEncoding::GammaSrgb => 1,
        };
        let status = unsafe {
            pm_u3_source_cache_create(
                rgba_f16.as_ptr(),
                rgba_f16.len(),
                width,
                height,
                encoding,
                &mut handle,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U3 source-cache build")?;
        if handle.is_null() {
            bail!("Halide U3 source-cache build returned a null handle");
        }
        Ok(Self { handle })
    }

    pub fn rebuild_analysis(&mut self) -> Result<()> {
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u3_source_cache_rebuild_analysis(self.handle, error.as_mut_ptr(), error.len())
        };
        check_native(status, &error, "Halide U3 source-analysis rebuild")
    }

    pub fn trim_device_cache(&mut self) -> Result<()> {
        let mut error = [0 as c_char; ERROR_CAPACITY];
        // SAFETY: the cache owns the live native handle; the error buffer is
        // writable for error.len() bytes. The serialized worker invokes this
        // only when no native render or AI command is running.
        let status = unsafe {
            pm_u3_source_cache_trim_device(self.handle, error.as_mut_ptr(), error.len())
        };
        check_native(status, &error, "Halide source-cache device reclamation")
    }

    pub fn rgb_statistics(
        &mut self,
        region: pm_render_contract::SourceRgbStatisticsRegion,
    ) -> Result<pm_render_contract::SourceRgbStatistics> {
        let (origin_x, origin_y, width, height, use_analysis_proxy) = match region {
            pm_render_contract::SourceRgbStatisticsRegion::WholeSourceAnalysis => (0, 0, 0, 0, 1),
            pm_render_contract::SourceRgbStatisticsRegion::SourceRoi {
                x,
                y,
                width,
                height,
            } => (
                i32::try_from(x)?,
                i32::try_from(y)?,
                i32::try_from(width)?,
                i32::try_from(height)?,
                0,
            ),
        };
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let mut rgb = [0.0f32; 4];
        let status = unsafe {
            pm_u8_source_cache_rgb_statistics(
                self.handle,
                origin_x,
                origin_y,
                width,
                height,
                use_analysis_proxy,
                rgb.as_mut_ptr(),
                rgb.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U8 source RGB statistics")?;
        let samples = rgb[3].round().clamp(0.0, u32::MAX as f32) as u32;
        Ok(pm_render_contract::SourceRgbStatistics {
            rgb: [rgb[0], rgb[1], rgb[2]],
            samples,
        })
    }

    pub fn load_inpaint(
        &mut self,
        bytes: &[u8],
        width: u32,
        height: u32,
        channels: u16,
        source_revision: u64,
    ) -> Result<()> {
        let descriptor = pm_render_contract::MappingDescriptor::tight(
            pm_render_contract::MappingRole::Sidecar,
            pm_render_contract::ElementType::U8,
            width,
            height,
            channels,
            1,
            1,
        )?;
        let header = pm_render_contract::validate_inpaint_bundle(descriptor, bytes)?;
        anyhow::ensure!(
            header.source_revision == source_revision,
            "inpaint bundle belongs to another source revision"
        );
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u6_source_cache_load_inpaint(
                self.handle,
                bytes.as_ptr(),
                bytes.len(),
                width,
                height,
                u32::from(channels),
                source_revision,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U6 inpaint cache build")
    }

    pub fn load_render_sidecar(
        &mut self,
        kind: pm_render_contract::SidecarKind,
        bytes: &[u8],
        width: u32,
        height: u32,
        channels: u16,
    ) -> Result<()> {
        let slot = match kind {
            pm_render_contract::SidecarKind::FaceMask => 0,
            pm_render_contract::SidecarKind::BodyMask => 2,
            pm_render_contract::SidecarKind::Curve => 3,
            pm_render_contract::SidecarKind::LocalCurve => 5,
            pm_render_contract::SidecarKind::LocalHsl => 6,
            pm_render_contract::SidecarKind::ColorEditor => 4,
            _ => bail!("{kind:?} does not use the generic U4 sidecar cache"),
        };
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = if matches!(
            kind,
            pm_render_contract::SidecarKind::Curve
                | pm_render_contract::SidecarKind::LocalCurve
                | pm_render_contract::SidecarKind::LocalHsl
                | pm_render_contract::SidecarKind::ColorEditor
        ) {
            if !bytes.len().is_multiple_of(std::mem::size_of::<f32>()) {
                bail!("float sidecar is not aligned to f32 elements");
            }
            unsafe {
                pm_u4_source_cache_load_float_sidecar(
                    self.handle,
                    slot,
                    bytes.as_ptr().cast::<f32>(),
                    bytes.len() / std::mem::size_of::<f32>(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            }
        } else {
            unsafe {
                pm_u4_source_cache_load_byte_sidecar(
                    self.handle,
                    slot,
                    bytes.as_ptr(),
                    bytes.len(),
                    width,
                    height,
                    u32::from(channels),
                    error.as_mut_ptr(),
                    error.len(),
                )
            }
        };
        check_native(status, &error, "Halide render-sidecar cache build")
    }

    pub fn load_geometry(&mut self, anchors: &[u8]) -> Result<()> {
        if anchors.is_empty() || !anchors.len().is_multiple_of(4) {
            bail!("geometry sidecar is not an aligned f32 anchor table");
        }
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u4_source_cache_load_geometry(
                self.handle,
                anchors.as_ptr().cast::<f32>(),
                anchors.len() / 4,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U4 warp cache build")
    }

    pub fn load_custom_mask(
        &mut self,
        bytes: &[u8],
        width: u32,
        height: u32,
        channels: u16,
    ) -> Result<()> {
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u4_source_cache_load_custom_mask(
                self.handle,
                bytes.as_ptr(),
                bytes.len(),
                width,
                height,
                u32::from(channels),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide custom-mask cache build")
    }
    pub fn load_local_tone(
        &mut self,
        kind: pm_render_contract::SidecarKind,
        coverage: &[u8],
        width: u32,
        height: u32,
        channels: u16,
    ) -> Result<()> {
        let slot = match kind {
            pm_render_contract::SidecarKind::SubjectMask => 1,
            pm_render_contract::SidecarKind::LocalTone => 3,
            _ => bail!("{kind:?} does not use the complementary mask cache"),
        };
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u4_source_cache_load_local_tone(
                self.handle,
                slot,
                coverage.as_ptr(),
                coverage.len(),
                width,
                height,
                u32::from(channels),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U4 local-tone cache build")
    }

    pub fn render_region(&mut self, region: RenderRegion) -> Result<Vec<u8>> {
        region.validate()?;
        let mut rgba = vec![0; region.extent.rgba8_bytes()?];
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u4_source_cache_render_region(
                self.handle,
                region.extent.width,
                region.extent.height,
                region.origin_x,
                region.origin_y,
                region.canvas_width,
                region.canvas_height,
                region.halo,
                rgba.as_mut_ptr(),
                rgba.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U4 global-coordinate render")?;
        Ok(rgba)
    }

    pub fn render_adjusted_region(
        &mut self,
        region: RenderRegion,
        purpose: RenderPurpose,
        parameters: &RenderParameterBlock,
    ) -> Result<Vec<u8>> {
        let hdr=parameters.get(pm_render_contract::render_parameter_index::EXPORT_HDR)==1.0;
        let mut rgba = vec![0; region.extent.rgba8_bytes()? * if hdr {4} else {1}];
        self.render_adjusted_region_into(region, purpose, parameters, &mut rgba)?;
        Ok(rgba)
    }

    pub fn render_adjusted_region_into(
        &mut self,
        region: RenderRegion,
        purpose: RenderPurpose,
        parameters: &RenderParameterBlock,
        rgba: &mut [u8],
    ) -> Result<()> {
        region.validate()?;
        parameters.validate()?;
        let hdr=parameters.get(pm_render_contract::render_parameter_index::EXPORT_HDR)==1.0;
        anyhow::ensure!(!hdr || (purpose==RenderPurpose::ExportTile && region.extent.width<=1024 && region.extent.height<=1024),"HDR requires export tiles <=1024");
        if rgba.len() != region.extent.rgba8_bytes()? * if hdr {4} else {1} {
            bail!("Halide U5 output mapping length does not match the render extent");
        }
        let values = parameters.as_flat_vec();
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u5_source_cache_render_region(
                self.handle,
                values.as_ptr(),
                values.len(),
                match purpose {
                    RenderPurpose::Preview => 0,
                    RenderPurpose::ExportTile => 1,
                },
                region.extent.width,
                region.extent.height,
                region.origin_x,
                region.origin_y,
                region.canvas_width,
                region.canvas_height,
                region.halo,
                rgba.as_mut_ptr(),
                rgba.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U5 fused tone/color render")
    }

    pub fn render_affine(
        &mut self,
        extent: RenderExtent,
        transform: &AiTransform,
    ) -> Result<Vec<u8>> {
        let mut rgba = vec![0; extent.rgba8_bytes()?];
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u3_source_cache_render_affine(
                self.handle,
                extent.width,
                extent.height,
                transform.source_from_output.as_ptr(),
                rgba.as_mut_ptr(),
                rgba.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U3 affine source preview")?;
        Ok(rgba)
    }

    pub fn render_repaired_region(&mut self, extent: RenderExtent, transform: &AiTransform) -> Result<Vec<u8>> {
        let [a,b,x,c,d,y] = transform.source_from_output;
        anyhow::ensure!(a==1.0 && b==0.0 && c==0.0 && d==1.0
            && x.is_finite() && y.is_finite() && x>=0.0 && y>=0.0
            && x.fract()==0.0 && y.fract()==0.0
            && x<=u32::MAX as f32 && y<=u32::MAX as f32
            && extent.width==transform.output_width && extent.height==transform.output_height,
            "LaMa requires an integer source ROI");
        let mut rgba=vec![0; extent.rgba8_bytes()?];
        let mut error=[0 as c_char; ERROR_CAPACITY];
        let status=unsafe { pm_remove_source_cache_preview(self.handle,x as u32,y as u32,
            extent.width,extent.height,rgba.as_mut_ptr(),rgba.len(),error.as_mut_ptr(),error.len()) };
        check_native(status,&error,"Halide repaired source ROI")?;
        Ok(rgba)
    }

    pub fn render(&mut self, extent: RenderExtent) -> Result<Vec<u8>> {
        let mut rgba = vec![0; extent.rgba8_bytes()?];
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u3_source_cache_render(
                self.handle,
                extent.width,
                extent.height,
                rgba.as_mut_ptr(),
                rgba.len(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U3 source preview")?;
        Ok(rgba)
    }
}

#[cfg(feature = "halide-aot")]
impl Drop for NativeSourceCache {
    fn drop(&mut self) {
        unsafe { pm_u3_source_cache_destroy(self.handle) };
    }
}

#[cfg(not(feature = "halide-aot"))]
pub struct NativeSourceCache;

#[cfg(not(feature = "halide-aot"))]
impl NativeSourceCache {
    pub fn custom_mask(&mut self,_request:&pm_render_contract::CustomMaskRequest)->Result<(Vec<u8>,Option<Vec<u8>>)> {
        bail!("custom mask requires halide-aot")
    }
    pub fn remove_diagnostics(&mut self, _op: &pm_render_contract::RemoveDiagnostic, _input: Option<&[u8]>) -> Result<Vec<u8>> {
        bail!("Remove diagnostics require halide-aot")
    }
    pub fn remove(&mut self, _op: &pm_render_contract::RemoveOperation, _scoring: bool) -> Result<Vec<u8>> {
        bail!("Remove requires halide-aot")
    }
    pub fn build(
        _rgba_f16: &[u8],
        _width: u32,
        _height: u32,
        _encoding: SourceEncoding,
    ) -> Result<Self> {
        Ok(Self)
    }

    pub fn rebuild_analysis(&mut self) -> Result<()> {
        Ok(())
    }

    pub fn trim_device_cache(&mut self) -> Result<()> {
        Ok(())
    }

    pub fn rgb_statistics(
        &mut self,
        _region: pm_render_contract::SourceRgbStatisticsRegion,
    ) -> Result<pm_render_contract::SourceRgbStatistics> {
        bail!("source RGB statistics require the development-only halide-aot feature")
    }

    pub fn load_inpaint(
        &mut self,
        _bytes: &[u8],
        _width: u32,
        _height: u32,
        _channels: u16,
        _source_revision: u64,
    ) -> Result<()> {
        bail!("inpaint cache requires the development-only halide-aot feature")
    }

    pub fn load_render_sidecar(
        &mut self,
        _kind: pm_render_contract::SidecarKind,
        _bytes: &[u8],
        _width: u32,
        _height: u32,
        _channels: u16,
    ) -> Result<()> {
        bail!("sidecar cache requires the development-only halide-aot feature")
    }

    pub fn load_geometry(&mut self, _anchors: &[u8]) -> Result<()> {
        bail!("geometry cache requires the development-only halide-aot feature")
    }

    pub fn load_custom_mask(
        &mut self,
        _bytes: &[u8],
        _width: u32,
        _height: u32,
        _channels: u16,
    ) -> Result<()> {
        bail!("custom-mask cache requires the development-only halide-aot feature")
    }

    pub fn load_local_tone(
        &mut self,
        _kind: pm_render_contract::SidecarKind,
        _coverage: &[u8],
        _width: u32,
        _height: u32,
        _channels: u16,
    ) -> Result<()> {
        bail!("local-tone cache requires the development-only halide-aot feature")
    }

    pub fn render_region(&mut self, _region: RenderRegion) -> Result<Vec<u8>> {
        bail!("global-coordinate rendering requires the development-only halide-aot feature")
    }

    pub fn render_adjusted_region(
        &mut self,
        _region: RenderRegion,
        _purpose: RenderPurpose,
        _parameters: &RenderParameterBlock,
    ) -> Result<Vec<u8>> {
        bail!("fused tone/color rendering requires the development-only halide-aot feature")
    }

    pub fn render_adjusted_region_into(
        &mut self,
        _region: RenderRegion,
        _purpose: RenderPurpose,
        _parameters: &RenderParameterBlock,
        _rgba: &mut [u8],
    ) -> Result<()> {
        bail!("fused tone/color rendering requires the development-only halide-aot feature")
    }

    pub fn render_affine(
        &mut self,
        _extent: RenderExtent,
        _transform: &AiTransform,
    ) -> Result<Vec<u8>> {
        bail!("pm-halide-worker was built without the development-only halide-aot feature")
    }

    pub fn render_repaired_region(&mut self, _extent: RenderExtent, _transform: &AiTransform) -> Result<Vec<u8>> {
        bail!("repaired source rendering requires the halide-aot feature")
    }

    pub fn render(&mut self, _extent: RenderExtent) -> Result<Vec<u8>> {
        bail!("pm-halide-worker was built without the development-only halide-aot feature")
    }
}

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
