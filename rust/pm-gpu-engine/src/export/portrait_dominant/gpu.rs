use super::actual_shader_sources_with_arithmetic;
use crate::passes::portrait_beauty::NativeArithmetic;
use crate::{
    texture_pool::{TextureKey, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Context, Result};
use wgpu::util::DeviceExt;
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Uniform {
    size: [u32; 4],
    controls: [f32; 4],
}
unsafe impl bytemuck::Pod for Uniform {}
unsafe impl bytemuck::Zeroable for Uniform {}
pub(super) struct DominantGpu {
    coordinates: wgpu::ComputePipeline,
    rows: wgpu::ComputePipeline,
    finish: wgpu::ComputePipeline,
}
fn uniform(ctx: &GpuContext, size: [u32; 2]) -> wgpu::Buffer {
    ctx.device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dominant full canvas"),
            contents: bytemuck::bytes_of(&Uniform {
                size: [size[0], size[1], 0, 0],
                controls: [0.; 4],
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        })
}
fn readback(
    ctx: &GpuContext,
    buffer: &wgpu::Buffer,
    check: &mut impl FnMut() -> Result<()>,
) -> Result<Vec<u8>> {
    check()?;
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().context("dominant map callback lost")??;
    check()?;
    let view = buffer.slice(..).get_mapped_range();
    let bytes = view.to_vec();
    drop(view);
    buffer.unmap();
    check()?;
    Ok(bytes)
}
impl DominantGpu {
    #[cfg(test)]
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        Self::with_arithmetic(ctx, NativeArithmetic::HostFma)
    }
    pub fn with_arithmetic(ctx: &GpuContext, arithmetic: NativeArithmetic) -> Result<Self> {
        ctx.check()?;
        let sources = actual_shader_sources_with_arithmetic(arithmetic)?;
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let modules = sources.map(|source| {
            ctx.device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("bounded dominant actual source"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                })
        });
        let pipeline = |module: &wgpu::ShaderModule, entry| {
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: None,
                    module,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        let result = Self {
            coordinates: pipeline(&modules[0], "coordinate_points"),
            rows: pipeline(&modules[1], "dominant_rows"),
            finish: pipeline(&modules[1], "dominant_finish"),
        };
        if let Some(e) = pollster::block_on(ctx.device.pop_error_scope()) {
            anyhow::bail!("dominant source validation: {e}");
        }
        ctx.check()?;
        Ok(result)
    }
    pub fn coordinates(
        &self,
        ctx: &GpuContext,
        size: [u32; 2],
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<[[u32; 2]; 144]> {
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = (|| {
            check()?;
            let u = uniform(ctx, size);
            let points = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("144 global dominant points"),
                size: 1152,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let mapped = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bounded point metadata readback"),
                size: 1152,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.coordinates.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: points.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: u.as_entire_binding(),
                    },
                ],
            });
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.coordinates);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(12, 12, 1);
            }
            encoder.copy_buffer_to_buffer(&points, 0, &mapped, 0, 1152);
            check()?;
            ctx.queue.submit(Some(encoder.finish()));
            check()?;
            let bytes = readback(ctx, &mapped, check)?;
            let points = std::array::from_fn(|i| {
                std::array::from_fn(|axis| {
                    u32::from_ne_bytes(
                        bytes[i * 8 + axis * 4..i * 8 + axis * 4 + 4]
                            .try_into()
                            .unwrap(),
                    )
                })
            });
            ensure!(
                points
                    .iter()
                    .all(|p: &[u32; 2]| p[0] < size[0] && p[1] < size[1]),
                "dominant global coordinate outside full canvas"
            );
            Ok(points)
        })();
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        if let Some(e) = pollster::block_on(ctx.device.pop_error_scope()) {
            anyhow::bail!("dominant coordinates validation: {e}");
        }
        ctx.check()?;
        result
    }
    pub fn reduce(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        regional: &[u8; 576],
        masks: &[u8; 576],
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<[f32; 8]> {
        let mut images = Vec::new();
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = (|| {
            check()?;
            for (width, height, format) in [
                (12, 12, wgpu::TextureFormat::Rgba8Uint),
                (12, 12, wgpu::TextureFormat::Rgba8Uint),
                (2, 12, wgpu::TextureFormat::Rgba32Float),
                (2, 1, wgpu::TextureFormat::Rgba32Float),
            ] {
                images.push(pool.acquire(
                    &ctx.device,
                    TextureKey {
                        width,
                        height,
                        format,
                    },
                )?);
            }
            for (i, bytes) in [(0, regional), (1, masks)] {
                let t = &images[i].texture;
                ctx.queue.write_texture(
                    t.as_image_copy(),
                    bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(48),
                        rows_per_image: Some(12),
                    },
                    t.size(),
                );
                check()?;
            }
            let views: Vec<_> = images
                .iter()
                .map(|t| t.texture.create_view(&Default::default()))
                .collect();
            let entries = [(1, 1), (2, 0), (9, 2)].map(|(binding, i)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(&views[i]),
            });
            let entries = entries.to_vec();
            let row_bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.rows.get_bind_group_layout(0),
                entries: &entries,
            });
            let finish_bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &self.finish.get_bind_group_layout(0),
                entries: &[(5, 2), (10, 3)].map(|(binding, i)| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::TextureView(&views[i]),
                }),
            });
            let mapped = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("32B dominant padded readback"),
                size: 256,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            for (pipeline, bind, height) in
                [(&self.rows, &row_bind, 12), (&self.finish, &finish_bind, 1)]
            {
                check()?;
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default());
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, bind, &[]);
                    pass.dispatch_workgroups(2, height, 1);
                }
                if height == 1 {
                    encoder.copy_texture_to_buffer(
                        images[3].texture.as_image_copy(),
                        wgpu::TexelCopyBufferInfo {
                            buffer: &mapped,
                            layout: wgpu::TexelCopyBufferLayout {
                                offset: 0,
                                bytes_per_row: Some(256),
                                rows_per_image: Some(1),
                            },
                        },
                        images[3].texture.size(),
                    );
                }
                check()?;
                ctx.queue.submit(Some(encoder.finish()));
                ctx.device.poll(wgpu::Maintain::Wait);
                check()?;
            }
            let bytes = readback(ctx, &mapped, check)?;
            Ok(std::array::from_fn(|i| {
                f32::from_ne_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
            }))
        })();
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        for image in images {
            pool.discard(image);
        }
        if let Some(e) = validation {
            anyhow::bail!("dominant reduction validation: {e}");
        }
        ctx.check()?;
        result
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn uniform_boundary() {
        assert_eq!(std::mem::size_of::<super::Uniform>(), 32);
        assert_eq!(std::mem::size_of::<super::super::DominantValue>(), 32);
    }
}
