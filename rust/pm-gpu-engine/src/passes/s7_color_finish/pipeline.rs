use super::*;

// Both the SDR and HDR entry points use the engine's original f32 constants.
fn match_calibration() -> std::collections::HashMap<String, f64> {
    use pm_render_contract::color::matching as m;
    std::collections::HashMap::from([
        ("STATS_LIGHTNESS_GAIN".into(), m::STATS_LIGHTNESS_GAIN.into()),
        ("LIGHTNESS_LIMIT".into(), m::LIGHTNESS_LIMIT.into()),
        ("CHROMA_LIMIT".into(), m::CHROMA_LIMIT.into()),
        ("SOURCE_STD_FLOOR".into(), m::SOURCE_STD_FLOOR.into()),
        ("CHROMA_SCALE_MIN".into(), m::CHROMA_SCALE_MIN.into()),
        ("CHROMA_SCALE_MAX".into(), m::CHROMA_SCALE_MAX.into()),
        ("SKIN_LIGHTNESS_ATTENUATION".into(), m::SKIN_LIGHTNESS_ATTENUATION.into()),
        ("SKIN_CHROMA_ATTENUATION".into(), m::SKIN_CHROMA_ATTENUATION.into()),
        ("SKIN_CHROMA_CAP".into(), m::SKIN_CHROMA_CAP.into()),
    ])
}

impl ColorPass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::build(device, false)
    }
    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Result<Self> {
        Self::build_cached(device, false, cache)
    }
    pub fn new_native_hdr_cached(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        Self::build_cached(device, true, cache)
    }
    pub(super) fn build(device: &wgpu::Device, native_hdr: bool) -> Result<Self> {
        Self::build_cached(device, native_hdr, None)
    }
    pub(super) fn build_cached(
        device: &wgpu::Device,
        native_hdr: bool,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        let limits = device.limits();
        ensure!(
            limits.max_storage_buffers_per_shader_stage >= 6
                && u64::from(limits.max_storage_buffer_binding_size)
                    >= std::mem::size_of::<ColorParams>() as u64
                && limits.max_buffer_size >= std::mem::size_of::<ColorParams>() as u64,
            "S7 requires six storage bindings and an 800-byte parameter binding"
        );
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let entries: Vec<_> = (0..if native_hdr { 14 } else { 13 })
            .filter(|&binding| native_hdr || binding != 11)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                count: None,
                ty: match binding {
                    0 | 1 | 5 | 11 | 12 => wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    2 => wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: if native_hdr {
                            wgpu::TextureFormat::Rgba32Float
                        } else {
                            wgpu::TextureFormat::Rgba8Unorm
                        },
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    _ => wgpu::BindingType::Buffer {
                        ty: if binding == 6 || binding == 13 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage { read_only: true }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                },
            })
            .collect();
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("S7 color"),
            entries: &entries,
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("S7 color"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S7 ProPhoto/OKLab finish"),
            source: wgpu::ShaderSource::Wgsl(
                if native_hdr {
                    hdr::native_hdr_shader_source()
                } else {
                    include_str!("../../shaders/s7_color_finish.wgsl").to_owned()
                }
                .into(),
            ),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("S7 color"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &match_calibration(),
                ..Default::default()
            },
            cache,
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("S7 pipeline validation failed: {error}");
        }
        Ok(Self {
            native_hdr,
            pipeline,
            layout,
        })
    }
}
