//! Format variants share one binding contract; only the storage boundary changes.
use crate::GpuContext;
use anyhow::{bail, Result};

pub(super) struct Variant {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}
pub(super) struct Pipelines {
    half: [Variant; 2],
    float: [Variant; 2],
}
impl Pipelines {
    pub fn new(context: &GpuContext) -> Result<Self> {
        Ok(Self {
            half: family(context, wgpu::TextureFormat::Rgba16Float)?,
            float: family(context, wgpu::TextureFormat::Rgba32Float)?,
        })
    }
    pub fn get(&self, format: wgpu::TextureFormat, full: bool) -> Result<&Variant> {
        match format {
            wgpu::TextureFormat::Rgba16Float => Ok(&self.half[usize::from(full)]),
            wgpu::TextureFormat::Rgba32Float => Ok(&self.float[usize::from(full)]),
            _ => bail!("S4 output must be RGBA16Float or RGBA32Float"),
        }
    }
}
fn family(context: &GpuContext, format: wgpu::TextureFormat) -> Result<[Variant; 2]> {
    context.check()?;
    let raw = include_str!("../../shaders/s4_skin_tone.wgsl");
    let source = if format == wgpu::TextureFormat::Rgba16Float {
        crate::passes::precision::nearest_even_fp16(raw, "output")
    } else {
        raw.replace("rgba16float,write", "rgba32float,write")
    };
    let variants = context.with_validation_and_oom_scope(&format!("S4 {format:?}"), |device, _| {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S4 native color / selected output precision"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let cache = context.pipeline_cache();
        let build = |full| {
            let entries = layout_entries(full, format);
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("S4 skin layout"),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("S4 skin pipeline layout"),
                bind_group_layouts: &[&layout],
                push_constant_ranges: &[],
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("S4 skin color"),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(if full { "main" } else { "curves_only" }),
                compilation_options: Default::default(),
                cache,
            });
            Variant { pipeline, layout }
        };
        Ok([build(false), build(true)])
    })?;
    context.mark_pipeline_cache_dirty();
    Ok(variants)
}
fn layout_entries(full: bool, format: wgpu::TextureFormat) -> Vec<wgpu::BindGroupLayoutEntry> {
    let buffer = |binding, uniform| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: if uniform {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage { read_only: true }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let texture = |binding, view_dimension, filterable| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension,
            multisampled: false,
        },
        count: None,
    };
    let mut entries = vec![
        texture(0, wgpu::TextureViewDimension::D2, false),
        wgpu::BindGroupLayoutEntry {
            binding: 1,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        },
        texture(2, wgpu::TextureViewDimension::D2, false),
        buffer(3, true),
        buffer(4, false),
        buffer(5, false),
        buffer(13, false),
    ];
    if full {
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: 6,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        });
        entries
            .extend((7..13).map(|binding| texture(binding, wgpu::TextureViewDimension::D3, true)));
    }
    entries
}
