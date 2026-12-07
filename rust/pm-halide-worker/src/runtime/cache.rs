use super::*;
#[cfg(feature = "halide-aot")]
use super::ops::check_native;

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

    pub fn load_warp_field(&mut self, bytes: &[u8], width: u32, height: u32) -> Result<()> {
        let expected = usize::try_from(u64::from(width) * u64::from(height) * 2 * 4)
            .map_err(|_| anyhow::anyhow!("dense warp field byte count overflow"))?;
        if bytes.len() != expected || width == 0 || height == 0 {
            bail!(
                "dense warp field size mismatch: expected {expected} bytes for {width}x{height}x2 f32, got {}",
                bytes.len()
            );
        }
        let mut error = [0 as c_char; ERROR_CAPACITY];
        let status = unsafe {
            pm_u4_source_cache_load_warp_field(
                self.handle,
                bytes.as_ptr().cast::<f32>(),
                width,
                height,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        check_native(status, &error, "Halide U4 dense warp field load")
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

    pub fn load_warp_field(&mut self, _bytes: &[u8], _width: u32, _height: u32) -> Result<()> {
        bail!("dense warp field requires the development-only halide-aot feature")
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

