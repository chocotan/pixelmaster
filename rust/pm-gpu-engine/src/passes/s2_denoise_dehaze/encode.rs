use super::*;

impl DenoiseDehazePass {
    /// Source is the original scene-linear RGBA32Float source mip (not the S1
    /// crop/warp preview). Output RG = guided dark channel / unclipped luma.
    /// Use the first ceil-halved source mip whose longest edge is at most 512.
    pub fn encode_guide(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        source_mip: &wgpu::Texture,
        output: &wgpu::Texture,
        scratch: &GuideScratch<'_>,
    ) -> Result<()> {
        let width = source_mip.width();
        let height = source_mip.height();
        let extents = guide_scratch_extents(width, height)?;
        ensure!(source_mip != output, "S2 guide output must not alias its source mip");
        validate_texture(source_mip, (width, height), wgpu::TextureFormat::Rgba32Float, false)?;
        validate_texture(output, (width, height), wgpu::TextureFormat::Rgba32Float, true)?;
        let intermediates = [
            scratch.horizontal_stats,
            scratch.coefficients,
            scratch.horizontal_coefficients,
        ];
        for (index, (texture, size)) in intermediates.iter().zip(extents).enumerate() {
            ensure!(
                *texture != source_mip && *texture != output && !intermediates[..index].contains(texture),
                "S2 guide scratch must not alias another guide resource"
            );
            validate_texture(texture, size, wgpu::TextureFormat::Rgba32Float, true)?;
        }
        // The first entry point has no previous stage, but shares the layout.
        let stages = [
            (source_mip, scratch.horizontal_stats),
            (scratch.horizontal_stats, scratch.coefficients),
            (scratch.coefficients, scratch.horizontal_coefficients),
            (scratch.horizontal_coefficients, output),
        ];
        let source_view = source_mip.create_view(&Default::default());
        for (index, (previous, destination)) in stages.into_iter().enumerate() {
            let previous_view = previous.create_view(&Default::default());
            let output_view = destination.create_view(&Default::default());
            let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("S2 guided-filter stage"),
                layout: &self.guide_layout,
                entries: &[view(0, &source_view), view(1, &previous_view), view(2, &output_view)],
            });
            dispatch(encoder, &self.guide_pipelines[index], &bindings, destination);
        }
        Ok(())
    }

    /// Sampled input is linear RGBA16/32Float; output matches the constructor:
    /// explicit-RNE RGBA16Float (`new`) or unrounded RGBA32Float (`new_f32`).
    /// The input must contain S1's evaluated 4px halo on every side;
    /// repeating cropped output edges is wrong.
    ///
    /// `source_fields` is output-sized RGBA32Float: RG are normalized full-source
    /// pixel centers (after geometry), B is local_controls channel 9, sampled with
    /// nearest-neighbor sampling. S1 and the local controls supply these fields.
    /// Guide and `tone_high_ev` must come from the same source revision.
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        guide: &wgpu::Texture,
        source_fields: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &DenoiseParams,
    ) -> Result<()> {
        self.encode_with_local(device, encoder, input, guide, source_fields, output, params, None)
    }

    /// Local grid is source-space RGBA32Float, exactly 3 layers, longest edge <=2048.
    /// Control 9 is sampled bilinearly at source_fields.RG; legacy B is used only without a grid.
    pub fn encode_with_local(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        input: &wgpu::Texture,
        guide: &wgpu::Texture,
        source_fields: &wgpu::Texture,
        output: &wgpu::Texture,
        params: &DenoiseParams,
        local: Option<&wgpu::Texture>,
    ) -> Result<()> {
        params.validate()?;
        if let Some(local) = local {
            ensure!(
                local.format() == wgpu::TextureFormat::Rgba32Float
                    && local.depth_or_array_layers() == crate::uniforms::local::LOCAL_CONTROL_LAYERS
                    && local.dimension() == wgpu::TextureDimension::D2
                    && local.sample_count() == 1
                    && local.mip_level_count() == 1
                    && local.width().max(local.height()) <= 2048
                    && local.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
                "S2 local controls require a sampled <=2048 RGBA32Float four-layer source grid"
            );
        }
        let size = (output.width(), output.height());
        validate_texture(output, size, self.output_format, true)?;
        ensure!(
            [input, guide, source_fields].into_iter().all(|texture| texture != output)
                && local.is_none_or(|texture| texture != output),
            "S2 output must not alias a sampled input"
        );
        ensure!(
            matches!(input.format(), wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float),
            "S2 input must be linear RGBA16/32Float"
        );
        validate_texture(input, (input.width(), input.height()), input.format(), false)?;
        validate_texture(guide, (guide.width(), guide.height()), wgpu::TextureFormat::Rgba32Float, false)?;
        guide_scratch_extents(guide.width(), guide.height())?;
        validate_texture(source_fields, size, wgpu::TextureFormat::Rgba32Float, false)?;
        for (origin, extent, input_extent) in [
            (params.input_origin[0], size.0, input.width()),
            (params.input_origin[1], size.1, input.height()),
        ] {
            ensure!(
                origin >= DENOISE_HALO
                    && u64::from(origin) + u64::from(extent) + u64::from(DENOISE_HALO) <= u64::from(input_extent),
                "S2 input is missing the sampled 4px halo"
            );
        }
        let mut packed = *params;
        packed.padding[0] = u32::from(local.is_some());
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S2 denoise parameters"),
            contents: bytemuck::bytes_of(&packed),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let input_view = input.create_view(&Default::default());
        let guide_view = guide.create_view(&Default::default());
        let fields_view = source_fields.create_view(&Default::default());
        let output_view = output.create_view(&Default::default());
        let local_view = local.unwrap_or(input).create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("S2 denoise/dehaze bindings"),
            layout: &self.layout,
            entries: &[
                view(0, &input_view),
                view(1, &guide_view),
                view(2, &fields_view),
                view(3, &output_view),
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: uniform.as_entire_binding(),
                },
                view(5, &local_view),
            ],
        });
        dispatch(encoder, &self.pipeline, &bindings, output);
        Ok(())
    }
}
