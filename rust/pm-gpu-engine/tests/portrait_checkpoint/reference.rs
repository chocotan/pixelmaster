//! QA-only whole-canvas CURRENT production leaf, without the window lowering.
use crate::{
    texture_pool::{TextureKey, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct U {
    size: [u32; 4],
    effects: [f32; 4],
    blur: [u32; 4],
    mixing: [f32; 4],
}
unsafe impl bytemuck::Zeroable for U {}
unsafe impl bytemuck::Pod for U {}
pub(super) struct WholeGpu {
    pipelines: [wgpu::ComputePipeline; 3],
}
impl WholeGpu {
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        let source = crate::passes::portrait_beauty::composition::shader_sources(
            wgpu::TextureFormat::Rgba32Float,
        )?
        .into_iter()
        .find(|(n, _)| *n == "surface")
        .unwrap()
        .1;
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("QA whole-canvas unchanged production surface"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipelines = ["triangular", "skin_reference", "skin_wide"].map(|entry| {
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        });
        if let Some(e) = pollster::block_on(ctx.device.pop_error_scope()) {
            anyhow::bail!("whole reference validation {e}");
        }
        Ok(Self { pipelines })
    }
    pub fn stage(
        &self,
        ctx: &GpuContext,
        size: [u32; 2],
        stage: &crate::passes::portrait_beauty::surface_plan::SurfaceStage,
        bytes: &[u8],
        masks: &[u8],
    ) -> Result<Vec<u8>> {
        let [w, h] = size;
        let mut pool = TexturePool::new(384 << 20);
        let row = (w * 4).div_ceil(256) * 256;
        pool.reserve_pipeline_assets(u64::from(row) * u64::from(h) * 3 + 512)?;
        let index = match stage.entry {
            "triangular" => 0,
            "skin_reference" => 1,
            "skin_wide" => 2,
            _ => unreachable!(),
        };
        let mut textures = Vec::new();
        for _ in 0..3 {
            textures.push(pool.acquire(
                &ctx.device,
                TextureKey {
                    width: w,
                    height: h,
                    format: wgpu::TextureFormat::Rgba8Uint,
                },
            )?);
        }
        for (t, data) in [(&textures[0].texture, bytes), (&textures[1].texture, masks)] {
            ctx.queue.write_texture(
                t.as_image_copy(),
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                t.size(),
            );
        }
        let uniform = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents: bytemuck::bytes_of(&U {
                    size: [w, h, 0, 0],
                    effects: [0.; 4],
                    blur: stage.blur,
                    mixing: [0.; 4],
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let mut bindings = vec![
            (
                if index == 0 {
                    3
                } else if index == 1 {
                    7
                } else {
                    8
                },
                &textures[0].texture,
            ),
            (10, &textures[2].texture),
        ];
        if index != 0 {
            bindings.push((5, &textures[1].texture));
        }
        let views: Vec<_> = bindings
            .iter()
            .map(|(b, t)| (*b, t.create_view(&Default::default())))
            .collect();
        let mut entries: Vec<_> = views
            .iter()
            .map(|(b, v)| wgpu::BindGroupEntry {
                binding: *b,
                resource: wgpu::BindingResource::TextureView(v),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 13,
            resource: uniform.as_entire_binding(),
        });
        let pipeline = &self.pipelines[index];
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let output = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(row) * u64::from(h),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        }
        encoder.copy_texture_to_buffer(
            textures[2].texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &output,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            textures[2].texture.size(),
        );
        ctx.queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        output.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).unwrap();
        });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv()??;
        let view = output.slice(..).get_mapped_range();
        let mut result = Vec::new();
        for row in view.chunks_exact(row as usize) {
            result.extend_from_slice(&row[..w as usize * 4]);
        }
        drop(view);
        output.unmap();
        for t in textures {
            pool.discard(t);
        }
        pool.reserve_pipeline_assets(0)?;
        ctx.check()?;
        ensure!(pool.allocated_bytes() == 0, "whole QA pool leaked");
        Ok(result)
    }
}
