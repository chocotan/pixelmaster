//! Compute passes with a single bind group and no dynamic offsets.
//! Callers own resource validation, cache lifetime, error scopes and submission.

/// Default compilation options only. Pipelines with shader overrides keep
/// their own descriptors so their specialization constants remain visible.
pub(crate) fn pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: Option<&wgpu::PipelineLayout>,
    label: &str,
    entry: &str,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache,
    })
}

/// Infer the layout and use the entry point itself as the debug label.
pub(crate) fn entry_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    cache: Option<&wgpu::PipelineCache>,
) -> wgpu::ComputePipeline {
    pipeline(device, module, None, entry, entry, cache)
}

/// An inferred layout is specific to the pipeline that produced it.
pub(crate) fn bind_group(
    device: &wgpu::Device,
    pipeline: &wgpu::ComputePipeline,
    label: Option<&str>,
    entries: &[wgpu::BindGroupEntry<'_>],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label,
        layout: &pipeline.get_bind_group_layout(0),
        entries,
    })
}

pub(crate) fn texture_views(textures: &[(u32, &wgpu::Texture)]) -> Vec<(u32, wgpu::TextureView)> {
    textures
        .iter()
        .map(|&(slot, texture)| (slot, texture.create_view(&Default::default())))
        .collect()
}

pub(crate) fn texture_entries(
    views: &[(u32, wgpu::TextureView)],
) -> impl ExactSizeIterator<Item = wgpu::BindGroupEntry<'_>> {
    views.iter().map(|(slot, view)| wgpu::BindGroupEntry {
        binding: *slot,
        resource: wgpu::BindingResource::TextureView(view),
    })
}

/// Only for kernels declaring @workgroup_size(8, 8).
pub(crate) fn groups_8x8([width, height]: [u32; 2]) -> [u32; 3] {
    [width.div_ceil(8), height.div_ceil(8), 1]
}

/// Record one pass. Workgroup counts are supplied by the kernel's planner.
pub(crate) fn dispatch(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bindings: &wgpu::BindGroup,
    label: Option<&str>,
    [x, y, z]: [u32; 3],
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label,
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bindings, &[]);
    pass.dispatch_workgroups(x, y, z);
}
