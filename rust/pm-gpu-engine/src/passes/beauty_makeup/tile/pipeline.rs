use super::super::MakeupBoundary;
use super::{tile_shader_source, MakeupTileNode};
use crate::{aux::local_controls::PackedMask, GpuContext};
use anyhow::Result;
pub(super) struct Pipelines {
    stages: [wgpu::ComputePipeline; 5],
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
            "detect",
            "feather_h",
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
                cache: None,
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
        for stage in (if node.plan.dispatches == 3 {
            0..2
        } else {
            0..0
        })
        .chain(std::iter::once(finish))
        {
            let sampled = match stage {
                0 => vec![
                    (0, images.source.texture()),
                    (2, images.source_fields.texture()),
                    (20, r.catchlight_raw),
                ],
                1 => vec![
                    (6, r.curves),
                    (8, r.catchlight_raw),
                    (20, r.catchlight_horizontal),
                ],
                3 | 4 => vec![
                    (0, images.source.texture()),
                    (2, images.source_fields.texture()),
                    (6, r.curves),
                    (8, r.catchlight_horizontal),
                    (21, output),
                ],
                _ => vec![
                    (0, images.source.texture()),
                    (1, output),
                    (2, images.source_fields.texture()),
                    (6, r.curves),
                    (7, r.contour),
                    (8, r.catchlight_horizontal),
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
            entries.push(wgpu::BindGroupEntry {
                binding: 22,
                resource: uniforms[1].as_entire_binding(),
            });
            if stage != 1 {
                entries.extend([
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniforms[0].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: binding(node.inputs.masks.face),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: binding(
                            node.inputs
                                .masks
                                .semantics
                                .unwrap_or(node.inputs.masks.face),
                        ),
                    },
                ]);
            }
            if stage >= 2 {
                entries.push(wgpu::BindGroupEntry {
                    binding: 10,
                    resource: node.bindings.as_ref().unwrap().buffer.as_entire_binding(),
                });
            }
            let group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("S6 actual stage windows"),
                layout: &self.stages[stage].get_bind_group_layout(0),
                entries: &entries,
            });
            let extent = match stage {
                0 => node.plan.detect_window.extent,
                1 => node.plan.horizontal_window.extent,
                _ => node.plan.output_window.extent,
            };
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("S6 full-coordinate production stage"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.stages[stage]);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(extent[0].div_ceil(8), extent[1].div_ceil(8), 1);
        }
        Ok(())
    }
}
fn binding(mask: PackedMask<'_>) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer: mask.buffer,
        offset: 0,
        size: wgpu::BufferSize::new(mask.metadata.packed_byte_len().unwrap()),
    })
}
