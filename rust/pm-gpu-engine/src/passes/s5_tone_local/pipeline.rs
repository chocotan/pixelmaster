use super::*;
impl TonePass {
    pub const IMMUTABLE_ASSET_BYTES: u64 = luts::GPU_BYTES;

    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_for_format(device, wgpu::TextureFormat::Rgba16Float)
    }
    pub(crate) fn new_for_format(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
    ) -> Self {
        Self::build_cached(device, output_format, false, None)
    }
    pub(crate) fn new_for_format_cached(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        Self::build_cached(device, output_format, false, cache)
    }
    pub(crate) fn new_native_hdr_cached(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        Self::build_cached(device, wgpu::TextureFormat::Rgba32Float, true, cache)
    }
    pub(super) fn build(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        native_hdr: bool,
    ) -> Self {
        Self::build_cached(device, output_format, native_hdr, None)
    }
    pub(crate) fn build_cached(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        native_hdr: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let sampled = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let mut entries = vec![
                sampled(0, wgpu::TextureViewDimension::D2),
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
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<ToneParams>() as u64
                        ),
                    },
                    count: None,
                },
                sampled(3, wgpu::TextureViewDimension::D2),
                sampled(4, wgpu::TextureViewDimension::D2),
                sampled(5, wgpu::TextureViewDimension::D2Array),
                sampled(6, wgpu::TextureViewDimension::D2),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(luts::GPU_BYTES),
                    },
                    count: None,
                },
            ];
        if native_hdr {
            entries.extend([
                wgpu::BindGroupLayoutEntry { binding: 8, visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture { access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float, view_dimension: wgpu::TextureViewDimension::D2 }, count: None },
                wgpu::BindGroupLayoutEntry { binding: 9, visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<hdr::NativeHdrParams>() as u64) }, count: None },
            ]);
        }
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("S5 tone bindings"), entries: &entries,
        });
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S5 tone mapping"),
            source: wgpu::ShaderSource::Wgsl(
                if native_hdr {
                    hdr::native_hdr_shader_source()
                } else if output_format == wgpu::TextureFormat::Rgba32Float {
                    crate::passes::precision::storage_format(
                        include_str!("../../shaders/s5_tone_local.wgsl"),
                        &["output_image"],
                        output_format,
                    )
                } else {
                    crate::passes::precision::nearest_even_fp16(
                        include_str!("../../shaders/s5_tone_local.wgsl"),
                        "output_image",
                    )
                }
                .into(),
            ),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("S5 tone layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipelines = [false, true].map(|detail| {
            let constants = std::collections::HashMap::from([(
                "STRUCTURE_ENABLED".into(),
                if detail { 1.0 } else { 0.0 },
            )]);
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(if detail {
                    "S5 tone with detail"
                } else {
                    "S5 guide-only tone"
                }),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
                cache,
            })
        });
        let zero_texture = |layers| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some("S5 zero auxiliary fallback"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: layers,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba32Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        Self {
            native_hdr,
            pipelines,
            layout,
            output_format,
            zero: zero_texture(1),
            zero_local: zero_texture(crate::uniforms::local::LOCAL_CONTROL_LAYERS),
            luts: luts::upload(device),
        }
    }

}
