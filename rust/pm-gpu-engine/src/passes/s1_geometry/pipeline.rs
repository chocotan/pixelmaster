use super::*;
fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

impl GeometryPass {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_for_format(device, wgpu::TextureFormat::Rgba16Float)
    }
    pub(crate) fn new_for_format(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
    ) -> Self {
        Self::new_for_format_cached(device, output_format, None)
    }
    pub(crate) fn new_for_format_cached(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("S1 complete geometry bindings"),
            entries: &[
                texture_entry(0),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: output_format,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(176),
                    },
                    count: None,
                },
                texture_entry(3),
                texture_entry(4),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            pm_render_contract::OpticalCorrectionLut::BYTE_SIZE as u64,
                        ),
                    },
                    count: None,
                },
            ],
        });
        let source = Self::shader_source_for_format(output_format)
            .expect("S1 pipeline requires a validated linear output format");
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S1 complete geometry"),
            source: wgpu::ShaderSource::Wgsl(source.as_str().into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("S1 complete geometry pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("S1 complete geometry"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache,
        });
        // Infer filtering only for the source/sampler pair used by textureSampleLevel.
        let label = Some("S1 222 Catmull9 linear clamp");
        assert_eq!(source.matches("bilinear(tap)").count(), 1);
        let linear_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(source.replace("bilinear(tap)", "filtered_tap(tap)").into()),
        });
        let catmull9_linear = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label,
            layout: None,
            module: &linear_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        // WebGPU initializes unfilled resources to zero before their first read.
        let zero = |format, label| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: if format == wgpu::TextureFormat::Rgba32Float {
                    wgpu::TextureUsages::STORAGE_BINDING
                } else {
                    wgpu::TextureUsages::TEXTURE_BINDING
                },
                view_formats: &[],
            })
        };
        Self {
            pipeline,
            layout,
            catmull9_linear,
            linear_sampler,
            output_format,
            zero_warp: zero(wgpu::TextureFormat::Rg32Float, "S1 zero flow"),
            zero_mask: zero(wgpu::TextureFormat::Rgba8Unorm, "S1 empty person coverage"),
            zero_fields: zero(
                wgpu::TextureFormat::Rgba32Float,
                "S1 disabled source fields",
            ),
            identity_optical_lut: create_identity_optical_lut(device, "S1 identity optical LUT"),
        }
    }

}
