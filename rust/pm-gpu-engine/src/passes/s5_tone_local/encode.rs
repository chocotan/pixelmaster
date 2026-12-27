use super::*;
impl TonePass {
    /// Input and output are linear sRGB; alpha passes through. S7 owns final encoding.
    /// SDR display luma limiting and RAW sigmoid are part of S5, as in Halide.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &ToneParams,
    ) -> Result<()> {
        self.encode_with_aux(device, encoder, input, output, params, ToneAux::default())
    }

    pub fn encode_with_aux(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &ToneParams,
        aux: ToneAux<'_>,
    ) -> Result<()> {
        if self.native_hdr { bail!("use encode_native_hdr with the explicit HDR factory"); }
        self.encode_impl(device, encoder, input, output, params, aux, None)
    }
    pub(super) fn encode_impl(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture, output: &wgpu::Texture, params: &ToneParams, aux: ToneAux<'_>,
        hdr: Option<(&hdr::NativeHdrParams, &wgpu::Texture)>) -> Result<()> {
        params.validate()?;
        if input == output {
            bail!("S5 input and output must be distinct textures");
        }
        if output.format() != self.output_format
            || output.depth_or_array_layers() != 1
            || output.sample_count() != 1
            || output.dimension() != wgpu::TextureDimension::D2
            || !output
                .usage()
                .contains(wgpu::TextureUsages::STORAGE_BINDING)
        {
            bail!(
                "S5 output must be a writable 2D {:?} texture",
                self.output_format
            );
        }
        validate_sampled(input, output, 1, false)?;
        if params.needs_guide() && aux.detail.is_none() {
            bail!("S5 active tone/detail controls require source guide and sampled luma fields");
        }
        if (params.basic[2].abs() > 1e-3
            || params.basic[3].abs() > 1e-3
            || aux.local_controls.is_some())
            && params.statistics[3] <= 0.5
        {
            bail!("S5 highlights/shadows or local controls require source scene EV statistics");
        }
        if (params.sharpen[2] > 0.0 && params.detail[2] > 1e-4 || params.source[3] > 0.5)
            && aux.support.is_none()
        {
            bail!("S5 sharpen masking/repairs require gradient and repair coverage fields");
        }
        // Local texture, clarity and highlights may be nonzero even at global zero.
        if aux.local_controls.is_some() && aux.detail.is_none() {
            bail!("S5 local controls require detail/guide fields");
        }
        if let Some(coordinates) = aux.local_coordinates {
            let local = aux.local_controls.ok_or_else(|| {
                anyhow::anyhow!("S5 local coordinates require a source control grid")
            })?;
            validate_sampled(coordinates, output, 1, false)?;
            if coordinates.format() != wgpu::TextureFormat::Rgba32Float
                || local.width().max(local.height()) > 2048
                || local.depth_or_array_layers() != crate::uniforms::local::LOCAL_CONTROL_LAYERS
                || local.format() != wgpu::TextureFormat::Rgba32Float
                || local.sample_count() != 1
                || local.mip_level_count() != 1
                || local.dimension() != wgpu::TextureDimension::D2
                || !local.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
            {
                bail!("S5 source controls require <=2048 RGBA32Float four-layer grid and core RGBA32Float coordinates");
            }
        }
        for (texture, layers) in [
            (aux.detail, 1),
            (aux.support, 1),
            (
                if aux.local_coordinates.is_none() {
                    aux.local_controls
                } else {
                    None
                },
                crate::uniforms::local::LOCAL_CONTROL_LAYERS,
            ),
        ] {
            if let Some(texture) = texture {
                validate_sampled(texture, output, layers, true)?;
            }
        }
        let mut packed = *params;
        packed.resources = [
            u32::from(aux.detail.is_some()),
            u32::from(aux.local_controls.is_some()),
            u32::from(aux.support.is_some()),
            u32::from(aux.local_coordinates.is_some()),
        ];
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S5 tone uniforms"),
            contents: bytemuck::bytes_of(&packed),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let input_view = input.create_view(&Default::default());
        let output_view = output.create_view(&wgpu::TextureViewDescriptor {
            mip_level_count: Some(1),
            ..Default::default()
        });
        let detail_view = aux
            .detail
            .unwrap_or(&self.zero)
            .create_view(&Default::default());
        let support_view = aux
            .support
            .unwrap_or(&self.zero)
            .create_view(&Default::default());
        let local_view = aux.local_controls.unwrap_or(&self.zero_local).create_view(
            &wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                ..Default::default()
            },
        );
        let coordinates_view = aux
            .local_coordinates
            .unwrap_or(&self.zero)
            .create_view(&Default::default());
        let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&input_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&detail_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&support_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&local_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&coordinates_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: self.luts.as_entire_binding(),
                },
            ];
        let headroom_view = hdr.map(|(_, texture)| texture.create_view(&Default::default()));
        let hdr_uniform = hdr.map(|(params, _)| device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S5 native HDR companion"), contents: bytemuck::bytes_of(params), usage: wgpu::BufferUsages::UNIFORM,
        }));
        if let (Some(view), Some(uniform)) = (&headroom_view, &hdr_uniform) {
            entries.extend([
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(view) },
                wgpu::BindGroupEntry { binding: 9, resource: uniform.as_entire_binding() },
            ]);
        }
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("S5 tone bindings"), layout: &self.layout, entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("S5 tone exposure local"),
            timestamp_writes: None,
        });
        let detail = aux.local_controls.is_some() || params.detail[..3].iter().any(|&v| v != 0.0);
        pass.set_pipeline(&self.pipelines[usize::from(detail)]);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
        Ok(())
    }
}

fn validate_sampled(
    texture: &wgpu::Texture,
    output: &wgpu::Texture,
    layers: u32,
    constant_ok: bool,
) -> Result<()> {
    if !matches!(
        texture.format(),
        wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float
    ) || texture.sample_count() != 1
        || texture.dimension() != wgpu::TextureDimension::D2
        || texture.depth_or_array_layers() != layers
        || !texture
            .usage()
            .contains(wgpu::TextureUsages::TEXTURE_BINDING)
        || !((texture.width() == output.width() && texture.height() == output.height())
            || constant_ok && texture.width() == 1 && texture.height() == 1)
    {
        bail!("S5 sampled inputs must be RGBA16/32Float, match the output extent (or constant 1x1 auxiliary), and have {layers} layers");
    }
    Ok(())
}
