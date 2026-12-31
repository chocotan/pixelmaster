use super::super::pipeline::{STAGE_AFTER_RED, STAGE_BEFORE_RED};
use super::super::MakeupBoundary;
use super::{tile_shader_source, MakeupTileNode};
use crate::{aux::local_controls::PackedMask, GpuContext};
use anyhow::Result;
pub(super) struct Pipelines {
    stages: [wgpu::ComputePipeline; 3],
}
impl Pipelines {
    pub(super) fn new(ctx: &GpuContext, boundary: MakeupBoundary) -> Result<Self> {
        let device = &ctx.device;
        device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S6 production global-window variant"),
            source: wgpu::ShaderSource::Wgsl(tile_shader_source(boundary).into()),
        });
        let stages = [
            "main",
            "probe_before_red",
            "probe_after_red",
        ]
        .map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: ctx.pipeline_cache(),
            })
        });
        let validation = pollster::block_on(device.pop_error_scope());
        let allocation = pollster::block_on(device.pop_error_scope());
        if let Some(error) = validation.or(allocation) {
            anyhow::bail!("S6 tile pipeline failed: {error}");
        }
        ctx.check()?;
        Ok(Self { stages })
    }
    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        node: &MakeupTileNode<'_, '_>,
        output: &wgpu::Texture,
        finish: usize,
    ) -> Result<()> {
        let ctx = node.factory.context;
        ctx.check()?;
        let images = node.images;
        let r = images.resources;
        let uniforms = node.uniforms.as_ref().unwrap();
        let highlights = super::super::eyes::highlight_buffer(
            &ctx.device,
            node.inputs.eye_highlight,
            node.inputs.eye_highlight.is_some_and(|b| !b.rects().is_empty())
                && node.plan.controls_eye_bright(),
            node.plan.controls_silkworm(),
        );
        let sampled = match finish {
            STAGE_BEFORE_RED | STAGE_AFTER_RED => vec![
                (0, images.source.texture()),
                (2, images.source_fields.texture()),
                (6, r.curves),
                (21, output),
            ],
            _ => vec![
                (0, images.source.texture()),
                (1, output),
                (2, images.source_fields.texture()),
                (6, r.curves),
                (7, r.contour),
            ],
        };
        let views: Vec<_> = sampled
            .iter()
            .map(|(slot, t)| (*slot, t.create_view(&Default::default())))
            .collect();
        let mut entries: Vec<_> = views
            .iter()
            .map(|(slot, view)| wgpu::BindGroupEntry {
                binding: *slot,
                resource: wgpu::BindingResource::TextureView(view),
            })
            .collect();
        entries.extend([
            wgpu::BindGroupEntry { binding: 22, resource: uniforms[1].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: uniforms[0].as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: binding(node.inputs.masks.face) },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: binding(node.inputs.masks.semantics.unwrap_or(node.inputs.masks.face)),
            },
            wgpu::BindGroupEntry { binding: 9, resource: highlights.as_entire_binding() },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: node.bindings.as_ref().unwrap().buffer.as_entire_binding(),
            },
        ]);
        if finish == super::super::pipeline::STAGE_MAIN {
            entries.extend(node.eyelight.as_ref().unwrap().entries());
        }
        let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("S6 actual stage windows"),
            layout: &self.stages[finish].get_bind_group_layout(0),
            entries: &entries,
        });
        let extent = node.plan.output_window.extent;
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("S6 full-coordinate production stage"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.stages[finish]);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(extent[0].div_ceil(8), extent[1].div_ceil(8), 1);
        Ok(())
    }
}
fn binding(mask: PackedMask<'_>) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: mask.buffer,
        offset: 0,
        size: wgpu::BufferSize::new(mask.byte_len.div_ceil(4) * 4),
    })
}
