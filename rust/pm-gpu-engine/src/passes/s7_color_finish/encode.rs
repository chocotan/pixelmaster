use super::*;
impl ColorPass {
    /// The original detail guide; taps remain in guide-pixel units.
    /// Tile origins/canvas dimensions belong to the full preview, preserving grain seams.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        guide: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &ColorParams,
        sidecars: &ColorSidecars,
    ) -> Result<()> {
        self.encode_with_guide_coordinates(
            device, encoder, input, guide, None, output, params, sidecars,
        )
    }
    /// Output-sized RG coordinate map. By default RG is original-guide pixel
    /// coordinates. Set params.guide_options[1] = 1 for S1 normalized source centers;
    /// conversion to guide pixels is performed in the shader without an extra image.
    pub fn encode_with_guide_coordinates(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        guide: &wgpu::Texture,
        coordinates: Option<&wgpu::Texture>,
        output: &wgpu::Texture,
        params: &ColorParams,
        sidecars: &ColorSidecars,
    ) -> Result<()> {
        self.encode_with_local_color(
            device,
            encoder,
            input,
            guide,
            coordinates,
            output,
            params,
            sidecars,
            None,
        )
    }
    pub fn encode_with_local_color(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        guide: &wgpu::Texture,
        coordinates: Option<&wgpu::Texture>,
        output: &wgpu::Texture,
        params: &ColorParams,
        sidecars: &ColorSidecars,
        local: Option<&LocalColorBindings>,
    ) -> Result<()> {
        self.encode_with_alpha_source(
            device,
            encoder,
            input,
            guide,
            coordinates,
            output,
            params,
            sidecars,
            local,
            None,
        )
    }
    /// Optional authoritative F32 S1 alpha, in the output ROI. None preserves the
    /// standalone contract by taking alpha from input. RGB always comes from input.
    pub fn encode_with_alpha_source(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        guide: &wgpu::Texture,
        coordinates: Option<&wgpu::Texture>,
        output: &wgpu::Texture,
        params: &ColorParams,
        sidecars: &ColorSidecars,
        local: Option<&LocalColorBindings>,
        s1_alpha: Option<&wgpu::Texture>,
    ) -> Result<()> {
        ensure!(
            !self.native_hdr,
            "use encode_native_hdr with the explicit HDR factory"
        );
        if let Some(alpha) = s1_alpha {
            crate::passes::s5_tone_local::hdr::validate_texture(
                alpha,
                output,
                wgpu::TextureFormat::Rgba32Float,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )?;
            ensure!(alpha != output, "S7 alpha source must not alias output");
        }
        self.encode_impl(
            device,
            encoder,
            input,
            guide,
            coordinates,
            output,
            params,
            sidecars,
            local,
            s1_alpha,
            None,
        )
    }
    pub(super) fn encode_impl(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        guide: &wgpu::Texture,
        coordinates: Option<&wgpu::Texture>,
        output: &wgpu::Texture,
        params: &ColorParams,
        sidecars: &ColorSidecars,
        local: Option<&LocalColorBindings>,
        s1_alpha: Option<&wgpu::Texture>,
        hdr: Option<(
            hdr::NativeColorInputs<'_>,
            &crate::passes::s5_tone_local::hdr::NativeHdrParams,
        )>,
    ) -> Result<()> {
        if let Some(local) = local {
            local.validate(device)?;
            ensure!(
                coordinates.is_some() && params.guide_options[1] > 0.5,
                "S7 local color requires normalized S1 source coordinates"
            );
        }
        params.validate()?;
        sidecars.validate()?;
        ensure!(
            input.width() == output.width() && input.height() == output.height(),
            "S7 input/output extent mismatch"
        );
        if let Some(map) = coordinates {
            ensure!(
                !std::ptr::eq(map, output),
                "S7 cannot sample its output as guide coordinates"
            );
            ensure!(
                map.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
                "S7 coordinate map must be sampleable"
            );
            ensure!(
                map.width() == output.width() && map.height() == output.height(),
                "S7 guide-coordinate extent mismatch"
            );
        }
        ensure!(
            input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && guide.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "S7 inputs must be sampleable"
        );
        ensure!(
            output
                .usage()
                .contains(wgpu::TextureUsages::STORAGE_BINDING),
            "S7 output must support storage writes"
        );
        ensure!(
            output.format()
                == if self.native_hdr {
                    wgpu::TextureFormat::Rgba32Float
                } else {
                    wgpu::TextureFormat::Rgba8Unorm
                },
            "S7 output format must match the SDR or native Float factory"
        );
        ensure!(
            !std::ptr::eq(input, output) && !std::ptr::eq(guide, output),
            "S7 cannot sample its output"
        );
        let mut params = *params;
        params.config[2] = sidecars.curves.len() as u32;
        params.config[3] = u32::from(params.parametric != [0.; 4]);
        params.guide_options[0] = if coordinates.is_some() { 1. } else { 0. };
        if params.guide_transform[0] == 0. && params.guide_transform[1] == 0. {
            params.guide_transform[0] = guide.width() as f32 / output.width() as f32;
            params.guide_transform[1] = guide.height() as f32 / output.height() as f32;
        }
        let parameters = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S7 typed color parameters"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let lut = sidecars.packed(&params);
        let lut_bytes = std::mem::size_of_val(lut.as_slice()) as u64;
        ensure!(
            lut_bytes <= u64::from(device.limits().max_storage_buffer_binding_size)
                && lut_bytes <= device.limits().max_buffer_size,
            "S7 curve payload exceeds adapter storage binding limits"
        );
        let storage = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S7 exact curves"),
            contents: bytemuck::cast_slice(&lut),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let hsl_floats = crate::uniforms::local_color::LOCAL_HSL_FLOATS as u32;
        let words = local
            .map(|local| {
                [
                    local.ai_metadata,
                    local.custom_metadata,
                    [local.record_count, 0, hsl_floats, 0],
                ]
            })
            .unwrap_or([[1, 1, 1, 0], [1, 1, 1, 0], [0, 0, hsl_floats, 0]]);
        let local_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S7 local metadata"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let alpha = s1_alpha.unwrap_or(input).create_view(&Default::default());
        let coordinates = coordinates
            .unwrap_or(input)
            .create_view(&Default::default());
        let input = input.create_view(&Default::default());
        let guide = guide.create_view(&Default::default());
        let out = output.create_view(&Default::default());
        let mut entries = vec![
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&input),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&guide),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&out),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: parameters.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: storage.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&coordinates),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: local_uniform.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: local.map_or(&storage, |l| &l.curves).as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: local.map_or(&storage, |l| &l.data).as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: local.map_or(&storage, |l| &l.ai).as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: local.map_or(&storage, |l| &l.custom).as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&alpha),
            },
        ];
        let hdr_view = hdr.map(|(inputs, _)| inputs.headroom.create_view(&Default::default()));
        let hdr_uniform = hdr.map(|(_, params)| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("S7 native HDR companion"),
                contents: bytemuck::bytes_of(params),
                usage: wgpu::BufferUsages::UNIFORM,
            })
        });
        if let (Some(view), Some(uniform)) = (&hdr_view, &hdr_uniform) {
            entries.extend([
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: uniform.as_entire_binding(),
                },
            ]);
        }
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("S7 bindings"),
            layout: &self.layout,
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("S7 color"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
        Ok(())
    }
}
