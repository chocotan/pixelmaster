//! Strict S2 translation of tone_color.cpp and source_cache.cpp::DetailGuide.
//!
//! All textures belong to the graph/pool. `encode` only allocates a 48-byte
//! uniform buffer. Guide scratch is source-dependent and can be recycled after
//! `encode_guide`; the two-channel guide stays cached until the source changes.

use crate::uniforms::denoise::DenoiseParams;
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;
mod encode;

pub const DENOISE_HALO: u32 = 4;
pub const DETAIL_GUIDE_MAX_EXTENT: u32 = 512;

/// RGBA32Float scratch; the last two channels of coefficients are unused.
pub struct GuideScratch<'a> {
    pub horizontal_stats: &'a wgpu::Texture,
    pub coefficients: &'a wgpu::Texture,
    pub horizontal_coefficients: &'a wgpu::Texture,
}

/// Scratch dimensions in `GuideScratch` member order. Guide output is W x H.
/// The extended domains preserve Halide's unbounded intermediate functions.
pub fn guide_scratch_extents(width: u32, height: u32) -> Result<[(u32, u32); 3]> {
    ensure!(
        width > 0 && height > 0 && width.max(height) <= DETAIL_GUIDE_MAX_EXTENT,
        "S2 detail guide requires the source mip with longest edge <=512"
    );
    Ok([(width + 8, height + 16), (width + 8, height + 8), (width, height + 8)])
}

pub struct DenoiseDehazePass {
    guide_layout: wgpu::BindGroupLayout,
    guide_pipelines: [wgpu::ComputePipeline; 4],
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
    output_format: wgpu::TextureFormat,
}

impl DenoiseDehazePass {
    /// Exact source consumed by both constructors and the parent shader registry.
    pub fn shader_source_for_format(format: wgpu::TextureFormat) -> Result<String> {
        Self::shader_source_from_components(include_str!("../shaders/s2_denoise_dehaze.wgsl"), format)
    }

    /// Allows registry validation against the real on-disk component.
    pub fn shader_source_from_components(source: &str, format: wgpu::TextureFormat) -> Result<String> {
        match format {
            wgpu::TextureFormat::Rgba16Float => Ok(super::precision::nearest_even_fp16(source, "output")),
            wgpu::TextureFormat::Rgba32Float => Ok(source.replace(
                "texture_storage_2d<rgba16float, write>", "texture_storage_2d<rgba32float, write>")),
            _ => anyhow::bail!("S2 output must be linear RGBA16/32Float, got {format:?}"),
        }
    }

    /// Legacy explicit-RNE RGBA16Float output.
    pub fn new(device: &wgpu::Device) -> Self {
        Self::build(device, wgpu::TextureFormat::Rgba16Float, None)
    }

    /// Full-precision output for S3/HDR chains; guide and 48-byte uniform are unchanged.
    pub fn new_f32(device: &wgpu::Device) -> Self {
        Self::build(device, wgpu::TextureFormat::Rgba32Float, None)
    }

    pub fn build(
        device: &wgpu::Device,
        output_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Self {
        let guide_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("S2 guide layout"),
            entries: &[sampled(0), sampled(1), storage(2, wgpu::TextureFormat::Rgba32Float)],
        });
        let guide_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S2 Halide DetailGuide"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/s2_detail_guide.wgsl").into()),
        });
        let guide_pipelines = ["box_h", "coefficients", "coefficients_h", "guide"]
            .map(|entry| pipeline(device, &guide_layout, &guide_shader, entry, cache));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("S2 denoise/dehaze layout"),
            entries: &[
                sampled(0),
                sampled(1),
                sampled(2),
                storage(3, output_format),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<DenoiseParams>() as u64),
                    },
                    count: None,
                },
                sampled(5),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S2 Halide denoise/dehaze"),
            source: wgpu::ShaderSource::Wgsl(Self::shader_source_for_format(output_format)
                .expect("S2 constructors select a supported output format").into()),
        });
        let pipeline = pipeline(device, &layout, &shader, "main", cache);
        Self {
            guide_layout,
            guide_pipelines,
            layout,
            pipeline,
            output_format,
        }
    }
}

fn validate_texture(
    texture: &wgpu::Texture,
    size: (u32, u32),
    format: wgpu::TextureFormat,
    storage: bool,
) -> Result<()> {
    let mut usage = wgpu::TextureUsages::TEXTURE_BINDING;
    if storage {
        usage |= wgpu::TextureUsages::STORAGE_BINDING;
    }
    ensure!(
        size.0 > 0
            && size.1 > 0
            && texture.width() == size.0
            && texture.height() == size.1
            && texture.dimension() == wgpu::TextureDimension::D2
            && texture.depth_or_array_layers() == 1
            && texture.sample_count() == 1
            && texture.mip_level_count() == 1
            && texture.format() == format
            && texture.usage().contains(usage),
        "S2 texture must be a single-mip {size:?} {format:?} 2D texture with {usage:?}"
    );
    Ok(())
}

fn sampled(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: if binding == 5 {
                wgpu::TextureViewDimension::D2Array
            } else {
                wgpu::TextureViewDimension::D2
            },
            multisampled: false,
        },
        count: None,
    }
}

fn storage(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn pipeline(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    entry: &str,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("S2 pipeline layout"),
        bind_group_layouts: &[layout],
        push_constant_ranges: &[],
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache,
    })
}

fn view(binding: u32, texture: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry {
        binding,
        resource: wgpu::BindingResource::TextureView(texture),
    }
}

fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bindings: &wgpu::BindGroup,
    output: &wgpu::Texture,
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("S2"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bindings, &[]);
    pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
}
