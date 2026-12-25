use super::*;

impl GeometryPass {
    /// Warp: RG32F full-source pixel displacements or normalized RGBA32F (222, RG only).
    /// Person mask: optional RGBA8Unorm packed R=union(persons), G=background hint.
    /// The adapter must union channels 0/17/34/51 and copy channel 11 from local_masks.
    /// None selects Halide's radial background fallback; it never implies a full-person mask.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &GeometryParams,
        warp: Option<GeometryTexture<'_>>,
        person_mask: Option<GeometryTexture<'_>>,
    ) -> Result<()> {
        self.encode_with_fields_and_optical(
            device,
            encoder,
            input,
            output,
            params,
            warp,
            person_mask,
            None,
            0,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_optical(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &GeometryParams,
        warp: Option<GeometryTexture<'_>>,
        person_mask: Option<GeometryTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
    ) -> Result<()> {
        self.encode_with_fields_and_optical(
            device,
            encoder,
            input,
            output,
            params,
            warp,
            person_mask,
            optical_lut,
            0,
            None,
        )
    }

    /// Output is core + 2*halo; tile_origin and canvas_size still describe the real core/canvas.
    /// Halo samples the complete crop/lens/stretch/flow mapping outside the canvas, not its edge.
    /// Optional core-sized RGBA32F fields contain source center UV, zero local dehaze, lens bounds.
    /// Caller owns/budgets both full-size outputs; the disabled 1x1 fields binding costs 16 bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_fields(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &GeometryParams,
        warp: Option<GeometryTexture<'_>>,
        person_mask: Option<GeometryTexture<'_>>,
        halo: u32,
        source_fields: Option<&wgpu::Texture>,
    ) -> Result<()> {
        self.encode_field_domain(
            device,
            encoder,
            input,
            output,
            params,
            warp,
            person_mask,
            None,
            halo,
            source_fields,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_fields_and_optical(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &GeometryParams,
        warp: Option<GeometryTexture<'_>>,
        person_mask: Option<GeometryTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        halo: u32,
        source_fields: Option<&wgpu::Texture>,
    ) -> Result<()> {
        self.encode_field_domain(
            device,
            encoder,
            input,
            output,
            params,
            warp,
            person_mask,
            optical_lut,
            halo,
            source_fields,
            false,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_with_halo_fields_and_optical(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &GeometryParams,
        warp: Option<GeometryTexture<'_>>,
        person_mask: Option<GeometryTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        halo: u32,
        fields: &wgpu::Texture,
    ) -> Result<()> {
        self.encode_field_domain(
            device,
            encoder,
            input,
            output,
            params,
            warp,
            person_mask,
            optical_lut,
            halo,
            Some(fields),
            true,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode_field_domain(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &GeometryParams,
        warp: Option<GeometryTexture<'_>>,
        person_mask: Option<GeometryTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        halo: u32,
        source_fields: Option<&wgpu::Texture>,
        full_fields: bool,
        window: Option<&window::SourceWindowBinding>,
    ) -> Result<()> {
        if let Some(opt) = optical_lut {
            opt.validate(device)?;
        }
        let core = if let Some(binding) = window {
            binding.validate_input(
                input,
                params,
                [output.width(), output.height()],
                warp,
                person_mask,
                optical_lut,
            )?;
            [output.width(), output.height()]
        } else {
            params.validate_with_halo([output.width(), output.height()], halo)?
        };
        if let Some(fields) = source_fields {
            validate_texture(fields)?;
            ensure!(
                fields.format() == wgpu::TextureFormat::Rgba32Float,
                "geometry source fields must be RGBA32F"
            );
            ensure!(
                [fields.width(), fields.height()] == if full_fields {[output.width(),output.height()]} else {core},
                "geometry source fields must match core size"
            );
            ensure!(
                fields
                    .usage()
                    .contains(wgpu::TextureUsages::STORAGE_BINDING),
                "geometry source fields are not writable"
            );
        }
        ensure!(
            input != output,
            "geometry input/output textures must differ"
        );
        ensure!(
            matches!(
                input.format(),
                wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float
            ),
            "geometry input must be linear RGBA16/32F"
        );
        ensure!(
            output.format() == self.output_format,
            "geometry output precision differs from prepared pipeline"
        );
        for texture in [input, output] {
            validate_texture(texture)?;
        }
        ensure!(
            input.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "geometry input is not sampleable"
        );
        ensure!(
            output
                .usage()
                .contains(wgpu::TextureUsages::STORAGE_BINDING),
            "geometry output is not writable"
        );
        let normalized = WarpKernel::validate(warp, params.full_size)? == WarpKernel::NormalizedCatmull9;
        let warp = warp.map_or(&self.zero_warp, |resource| resource.texture);
        let mask = person_mask.map_or(&self.zero_mask, |resource| resource.texture);
        ensure!(
            mask.format() == wgpu::TextureFormat::Rgba8Unorm,
            "geometry person mask must be RGBA8Unorm"
        );
        for texture in [warp, mask] {
            validate_texture(texture)?;
            ensure!(
                texture
                    .usage()
                    .contains(wgpu::TextureUsages::TEXTURE_BINDING),
                "geometry resource is not sampleable"
            );
        }
        let mip = window.map_or([input.width(), input.height()], |w| w.domain().mip.extent);
        let mut words = [0.0f32; 44];
        words[..36].copy_from_slice(&params.words(mip));
        words[36..38].copy_from_slice(&mip.map(|v| v as f32));
        words[40..44].copy_from_slice(&[output.width() as f32, output.height() as f32, input.width() as f32, input.height() as f32]);
        words[4] = (i64::from(params.tile_origin[0]) - i64::from(halo)) as f32;
        words[5] = (i64::from(params.tile_origin[1]) - i64::from(halo)) as f32;
        if let Some(binding) = window {
            words[4..6].copy_from_slice(&binding.domain().render_origin.map(|v| v as f32));
            words[38..40].copy_from_slice(&binding.window().origin.map(|v| v as f32));
        }
        words[15] = u8::from(normalized) as f32;
        words[32] = halo as f32;
        words[33] = u8::from(source_fields.is_some()) as f32;
        words[34] = u8::from(full_fields) as f32;
        words[24..28].copy_from_slice(&[
            mask.width() as f32 / params.full_size[0] as f32,
            mask.height() as f32 / params.full_size[1] as f32,
            warp.width() as f32 / params.full_size[0] as f32,
            warp.height() as f32 / params.full_size[1] as f32,
        ]);
        ensure!(words[35].to_bits()==0, "S1 rounding fence requires uniform +0");
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S1 complete geometry params"),
            contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let views = [
            input,
            output,
            warp,
            mask,
            source_fields.unwrap_or(&self.zero_fields),
        ]
        .map(|t| {
            t.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: 0,
                mip_level_count: Some(1),
                ..Default::default()
            })
        });
        let optical_buffer = optical_lut.map_or(&self.identity_optical_lut, |o| o.buffer);
        let linear = normalized && (input.format() == wgpu::TextureFormat::Rgba16Float
            || device.features().contains(wgpu::Features::FLOAT32_FILTERABLE));
        let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&views[0]),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&views[1]),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&views[2]),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&views[3]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&views[4]),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: optical_buffer.as_entire_binding(),
                },
        ];
        let (pipeline, layout, label) = if linear {
            entries.push(wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
            });
            (&self.catmull9_linear, self.catmull9_linear.get_bind_group_layout(0), "S1 222 Catmull9 linear")
        } else {
            let label = if normalized { "S1 222 Catmull9 manual" } else { "S1 complete geometry" };
            (&self.pipeline, self.layout.clone(), label)
        };
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &layout,
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
        Ok(())
    }
}

fn validate_texture(texture: &wgpu::Texture) -> Result<()> {
    ensure!(
        texture.dimension() == wgpu::TextureDimension::D2
            && texture.depth_or_array_layers() == 1
            && texture.sample_count() == 1,
        "geometry textures must be single-layer, single-sample 2D"
    );
    Ok(())
}
