use super::{GeometryAnchors, shader_source};
use crate::passes::compute;
use crate::uniforms::warp::WarpBuildParams;
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;
use pm_render_contract::gpu_abi::{warp_mode_b as wire, WarpProtectMask};

/// The reference GPU builder handles MLS pairs and legacy scale/push rows.
/// Dense operations (rotation, stretch, eye and semantic protection) are
/// sampled on the CPU before publishing an RG32F field.
fn shader_constants() -> std::collections::HashMap<String, f64> {
    std::collections::HashMap::from([
        ("ROWS_PER_FACE".into(), wire::ROWS_PER_FACE as f64),
        ("HEADER_ROWS".into(), wire::HEADER_ROWS as f64),
        ("ROWS_PER_OP".into(), wire::ROWS_PER_OP as f64),
        ("MAX_OPS".into(), wire::MAX_OPS as f64),
        ("SENTINEL_THRESHOLD".into(), wire::SENTINEL_THRESHOLD.into()),
        ("OP_SCALE".into(), wire::OP_SCALE.into()),
        ("OP_PUSH".into(), wire::OP_PUSH.into()),
        ("SCALE_CLAMP".into(), wire::SCALE_CLAMP.into()),
        ("PUSH_UV_CLAMP".into(), wire::PUSH_UV_CLAMP.into()),
        ("PROTECT_ELLIPSES".into(), WarpProtectMask::ELLIPSES.bits().into()),
        ("PROTECT_SOFT".into(), WarpProtectMask::SOFT_65.bits().into()),
        ("SOFT_STRENGTH".into(), wire::PROTECT_SOFT_STRENGTH.into()),
    ])
}

pub struct WarpBuild { pipeline: wgpu::ComputePipeline, layout: wgpu::BindGroupLayout }

impl WarpBuild {
    pub fn new(device: &wgpu::Device) -> Self {
        Self::new_cached(device, None)
    }

    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry { binding, visibility: wgpu::ShaderStages::COMPUTE, ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None }, count: None };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("WarpBuild bindings"),
            entries: &[
                entry(0,wgpu::BufferBindingType::Uniform),
                entry(1,wgpu::BufferBindingType::Storage { read_only: true }),
                entry(2,wgpu::BufferBindingType::Storage { read_only: true }),
                entry(3,wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("WarpBuild MLS + analytical"), source: wgpu::ShaderSource::Wgsl(shader_source().into()) });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("WarpBuild layout"), bind_group_layouts: &[&layout], push_constant_ranges: &[] });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("WarpBuild"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &shader_constants(),
                ..Default::default()
            },
            cache,
        });
        Self { pipeline, layout }
    }

    /// Owner reserves resource_plan.required_buffer_bytes until this submission completes.
    /// No hidden texture allocation: output must be a pooled RG32F candidate kept beside old.
    pub fn encode(&self, device: &wgpu::Device, encoder: &mut wgpu::CommandEncoder, output: &wgpu::Texture, params: &WarpBuildParams, anchors: &GeometryAnchors) -> Result<()> {
        let plan = Self::resource_plan(params,anchors.count())?;
        ensure!(output.format() == plan.output.format && [output.width(),output.height()] == params.field_size && output.depth_or_array_layers() == 1 && output.sample_count() == 1 && output.dimension() == wgpu::TextureDimension::D2, "warp output layout mismatch");
        ensure!(output.usage().contains(wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING), "warp output must accept copies and S1 sampling");
        ensure!(plan.output_buffer_bytes <= u64::from(device.limits().max_storage_buffer_binding_size) && plan.output_buffer_bytes <= device.limits().max_buffer_size, "warp output buffer exceeds adapter limit");
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("WarpBuild params"), contents: bytemuck::cast_slice(&params.words(anchors.count(),plan.row_bytes/8)), usage: wgpu::BufferUsages::UNIFORM });
        let empty = [[0.0_f32;4]];
        let rows = if anchors.rows().is_empty() { &empty[..] } else { anchors.rows() };
        let table = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("WarpBuild raw anchors"), contents: bytemuck::cast_slice(rows), usage: wgpu::BufferUsages::STORAGE });
        let bounds = device.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: Some("WarpBuild face bounds"), contents: bytemuck::cast_slice(anchors.stats()), usage: wgpu::BufferUsages::STORAGE });
        let scratch = device.create_buffer(&wgpu::BufferDescriptor { label: Some("WarpBuild aligned RG32F"), size: plan.output_buffer_bytes, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
        let entries: Vec<_> = [&uniform,&table,&bounds,&scratch].iter().enumerate().map(|(binding,buffer)| wgpu::BindGroupEntry { binding: binding as u32, resource: buffer.as_entire_binding() }).collect();
        let bindings = device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("WarpBuild"), layout: &self.layout, entries: &entries });
        compute::dispatch(
            encoder, &self.pipeline, &bindings, Some("WarpBuild"),
            compute::groups_8x8(params.field_size),
        );
        encoder.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo { buffer: &scratch, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(plan.row_bytes), rows_per_image: Some(params.field_size[1]) } },
            wgpu::TexelCopyTextureInfo { texture: output, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            output.size(),
        );
        Ok(())
    }
}
