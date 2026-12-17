//! Public factory transfer exit baseline; no beauty algorithm or native result is injected.
use super::support::*;
use pm_gpu_engine::{passes::portrait_beauty::composition::shader_sources, GpuContext};
use wgpu::util::DeviceExt;
pub fn exit_baseline(
    ctx: &GpuContext,
    original: &wgpu::Texture,
    bytes: &wgpu::Texture,
    mask: &wgpu::Texture,
    fields: &wgpu::Texture,
    pouch: f32,
) -> Vec<[f32; 4]> {
    let data = read(
        ctx,
        ctx.device.create_command_encoder(&Default::default()),
        original,
    );
    let source = rgba(&data, original.format());
    let clamped: Vec<u8> = source
        .iter()
        .flat_map(|v| [v[0].min(1.), v[1].min(1.), v[2].min(1.), v[3]])
        .flat_map(f32::to_le_bytes)
        .collect();
    let input = texture(
        &ctx.device,
        original.width(),
        original.height(),
        wgpu::TextureFormat::Rgba32Float,
    );
    upload(ctx, &input, &clamped);
    let output = texture(
        &ctx.device,
        original.width(),
        original.height(),
        wgpu::TextureFormat::Rgba32Float,
    );
    let source = shader_sources(wgpu::TextureFormat::Rgba32Float)
        .unwrap()
        .into_iter()
        .find(|(n, _)| *n == "exit")
        .unwrap()
        .1;
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("public factory exit baseline"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("finish"),
            compilation_options: Default::default(),
            cache: None,
        });
    let mut u = bytemuck::cast_slice(&[original.width(), original.height(), 0, 0]).to_vec();
    u.extend_from_slice(bytemuck::cast_slice(&[pouch, 0., 0., 0.]));
    let uniform = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: &u,
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let views: Vec<_> = [&input, mask, fields, bytes, &output]
        .iter()
        .map(|t| t.create_view(&Default::default()))
        .collect();
    let mut entries: Vec<_> = views
        .iter()
        .enumerate()
        .map(|(i, v)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: wgpu::BindingResource::TextureView(v),
        })
        .collect();
    entries.push(wgpu::BindGroupEntry {
        binding: 5,
        resource: uniform.as_entire_binding(),
    });
    let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut e = ctx.device.create_command_encoder(&Default::default());
    {
        let mut p = e.begin_compute_pass(&Default::default());
        p.set_pipeline(&pipeline);
        p.set_bind_group(0, &bind, &[]);
        p.dispatch_workgroups(
            original.width().div_ceil(8),
            original.height().div_ceil(8),
            1,
        );
    }
    rgba(&read(ctx, e, &output), wgpu::TextureFormat::Rgba32Float)
}
