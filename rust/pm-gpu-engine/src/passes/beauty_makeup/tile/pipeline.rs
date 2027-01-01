use crate::passes::compute;
use super::super::pipeline::{stage_buffers, stage_views, STAGE_ENTRIES, STAGE_MAIN};
use super::super::MakeupBoundary;
use super::{tile_shader_source, MakeupTileNode};
use crate::GpuContext;
use anyhow::Result;
pub(super) struct Pipelines {
    stages: [wgpu::ComputePipeline; STAGE_ENTRIES.len()],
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
        let stages = STAGE_ENTRIES
            .map(|entry| compute::entry_pipeline(device, &module, entry, ctx.pipeline_cache()));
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
        let views = stage_views(
            finish, images.source.texture(), output, images.source_fields.texture(), &r,
        );
        let mut entries: Vec<_> = compute::texture_entries(&views).collect();
        entries.push(wgpu::BindGroupEntry { binding: 22, resource: uniforms[1].as_entire_binding() });
        entries.extend(stage_buffers(
            &uniforms[0], node.inputs.masks, &highlights, node.bindings.as_ref().unwrap().buffer,
        ));
        if finish == STAGE_MAIN {
            entries.extend(node.eyelight.as_ref().unwrap().entries());
        }
        let group = compute::bind_group(
            &ctx.device, &self.stages[finish], Some("S6 actual stage windows"), &entries,
        );
        let extent = node.plan.output_window.extent;
        compute::dispatch(
            encoder, &self.stages[finish], &group, Some("S6 full-coordinate production stage"),
            compute::groups_8x8(extent),
        );
        Ok(())
    }
}
