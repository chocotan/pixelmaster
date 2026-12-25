//! QA-only unchanged full-canvas public Glow dominant entries.
use super::*;
use crate::texture_pool::TextureKey;
use wgpu::util::DeviceExt;
pub(super) struct Whole {
    rows: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
}
impl Whole {
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        let source = crate::passes::portrait_beauty::composition::shader_sources(
            wgpu::TextureFormat::Rgba32Float,
        )?
        .into_iter()
        .find(|(name, _)| *name == "glow")
        .unwrap()
        .1;
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("QA unchanged whole-canvas dominant"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipeline = |entry| {
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module: &module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let result = Self {
            rows: pipeline("dominant_rows"),
            finish: pipeline("dominant_finish"),
        };
        if let Some(e) = pollster::block_on(ctx.device.pop_error_scope()) {
            anyhow::bail!("whole reference {e}");
        }
        Ok(result)
    }
    pub fn run(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        size: [u32; 2],
        regional: &[u8],
        masks: &[u8],
    ) -> Result<Vec<u8>> {
        let [w, h] = size;
        let base = pool.pipeline_asset_bytes();
        pool.reserve_pipeline_assets(
            base + 2 * u64::from((w * 4).div_ceil(256) * 256) * u64::from(h) + 768,
        )?;
        let mut owned = Vec::new();
        let result = (|| {
            for (width, height, format) in [
                (w, h, wgpu::TextureFormat::Rgba8Uint),
                (w, h, wgpu::TextureFormat::Rgba8Uint),
                (2, 12, wgpu::TextureFormat::Rgba32Float),
                (2, 1, wgpu::TextureFormat::Rgba32Float),
            ] {
                owned.push(pool.acquire(
                    &ctx.device,
                    TextureKey {
                        width,
                        height,
                        format,
                    },
                )?);
            }
            for (i, bytes) in [(0, regional), (1, masks)] {
                let t = &owned[i].texture;
                ctx.queue.write_texture(
                    t.as_image_copy(),
                    bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(w * 4),
                        rows_per_image: Some(h),
                    },
                    t.size(),
                );
            }
            let u = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: bytemuck::cast_slice(&[w, h, 0, 0, 0, 0, 0, 0]),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let views: Vec<_> = owned
                .iter()
                .map(|t| t.texture.create_view(&Default::default()))
                .collect();
            let mut entries: Vec<_> = [(1, 1), (2, 0), (9, 2)]
                .map(|(binding, i)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(&views[i]),
                })
                .to_vec();
            entries.push(wgpu::BindGroupEntry {
                binding: 12,
                resource: u.as_entire_binding(),
            });
            let rows = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.rows.get_bind_group_layout(0),
                entries: &entries,
            });
            let finish = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.finish.get_bind_group_layout(0),
                entries: &[(5, 2), (10, 3)].map(|(binding, i)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(&views[i]),
                }),
            });
            let map = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 256,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            for (pipeline, bind, height) in [(&self.rows, &rows, 12), (&self.finish, &finish, 1)] {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, bind, &[]);
                pass.dispatch_workgroups(2, height, 1);
            }
            encoder.copy_texture_to_buffer(
                owned[3].texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &map,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(1),
                    },
                },
                owned[3].texture.size(),
            );
            ctx.queue.submit(Some(encoder.finish()));
            let (tx, rx) = std::sync::mpsc::channel();
            map.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            ctx.device.poll(wgpu::Maintain::Wait);
            rx.recv()??;
            let mapped = map.slice(..).get_mapped_range();
            let bytes = mapped[..32].to_vec();
            drop(mapped);
            map.unmap();
            Ok(bytes)
        })();
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        for image in owned {
            pool.discard(image);
        }
        pool.reserve_pipeline_assets(base)?;
        ctx.check()?;
        result
    }
}
