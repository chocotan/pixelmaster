use super::shader::actual_shader_source;
use crate::{
    export::SourceWindow,
    passes::portrait_beauty::surface_plan::SurfaceStage,
    texture_pool::{TextureKey, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Context, Result};
use wgpu::util::DeviceExt;
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Uniform {
    size: [u32; 4],
    effects: [f32; 4],
    blur: [u32; 4],
    mixing: [f32; 4],
    window: [u32; 4],
    tile: [u32; 4],
}
unsafe impl bytemuck::Zeroable for Uniform {}
unsafe impl bytemuck::Pod for Uniform {}
pub(super) struct WindowGpu {
    pipelines: [wgpu::ComputePipeline; 3],
}
impl WindowGpu {
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        ctx.check()?;
        let source = actual_shader_source()?;
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("S3 original checkpoint window consumer"),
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
            anyhow::bail!("checkpoint shader validation: {e}");
        }
        ctx.check()?;
        Ok(Self { pipelines })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        stage: &SurfaceStage,
        canvas: [u32; 2],
        core: SourceWindow,
        window: SourceWindow,
        source: &[u8],
        masks: Option<&[u8]>,
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<Vec<u8>> {
        let mut textures = Vec::new();
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = (|| {
            check()?;
            for extent in [
                Some(window.extent),
                masks.map(|_| window.extent),
                Some(core.extent),
            ]
            .into_iter()
            .flatten()
            {
                textures.push(pool.acquire(
                    &ctx.device,
                    TextureKey {
                        width: extent.width,
                        height: extent.height,
                        format: wgpu::TextureFormat::Rgba8Uint,
                    },
                )?);
            }
            let input = &textures[0].texture;
            let output = &textures.last().unwrap().texture;
            let mask = masks.map(|_| &textures[1].texture);
            ensure!(
                input != output && mask.is_none_or(|m| m != input && m != output),
                "checkpoint texture alias"
            );
            let upload = |texture: &wgpu::Texture, bytes: &[u8]| {
                ctx.queue.write_texture(
                    texture.as_image_copy(),
                    bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(window.extent.width * 4),
                        rows_per_image: Some(window.extent.height),
                    },
                    texture.size(),
                )
            };
            ensure!(
                source.len() == window.extent.pixels() as usize * 4,
                "source upload size mismatch"
            );
            upload(input, source);
            check()?;
            if let Some(bytes) = masks {
                ensure!(bytes.len() == source.len(), "mask upload size mismatch");
                upload(mask.unwrap(), bytes);
                check()?;
            }
            let u = Uniform {
                size: [canvas[0], canvas[1], 0, 0],
                effects: [0.; 4],
                blur: stage.blur,
                mixing: [0.; 4],
                window: [
                    window.origin[0],
                    window.origin[1],
                    window.extent.width,
                    window.extent.height,
                ],
                tile: [
                    core.origin[0],
                    core.origin[1],
                    core.extent.width,
                    core.extent.height,
                ],
            };
            let uniform = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("checkpoint full-canvas + window coordinates"),
                    contents: bytemuck::bytes_of(&u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let index = match stage.entry {
                "triangular" => 0,
                "skin_reference" => 1,
                "skin_wide" => 2,
                _ => anyhow::bail!("invalid checkpoint entry"),
            };
            let mut bindings = vec![
                (
                    if index == 0 {
                        3
                    } else if index == 1 {
                        7
                    } else {
                        8
                    },
                    input,
                ),
                (10, output),
            ];
            if let Some(mask) = mask {
                bindings.push((5, mask));
            }
            let views: Vec<_> = bindings
                .iter()
                .map(|(b, t)| (*b, t.create_view(&Default::default())))
                .collect();
            let mut entries: Vec<_> = views
                .iter()
                .map(|(binding, view)| wgpu::BindGroupEntry {
                    binding: *binding,
                    resource: wgpu::BindingResource::TextureView(view),
                })
                .collect();
            entries.push(wgpu::BindGroupEntry {
                binding: 13,
                resource: uniform.as_entire_binding(),
            });
            let pipeline = &self.pipelines[index];
            let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(stage.entry),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            let row = (core.extent.width * 4).div_ceil(256) * 256;
            let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bounded checkpoint tile readback"),
                size: u64::from(row) * u64::from(core.extent.height),
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bind, &[]);
                pass.dispatch_workgroups(
                    core.extent.width.div_ceil(8),
                    core.extent.height.div_ceil(8),
                    1,
                );
            }
            encoder.copy_texture_to_buffer(
                output.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(row),
                        rows_per_image: Some(core.extent.height),
                    },
                },
                output.size(),
            );
            check()?;
            ctx.queue.submit(Some(encoder.finish()));
            check()?;
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            ctx.device.poll(wgpu::Maintain::Wait);
            rx.recv().context("checkpoint readback callback lost")??;
            check()?;
            let mapped = readback.slice(..).get_mapped_range();
            let mut bytes = Vec::with_capacity(core.extent.pixels() as usize * 4);
            for r in mapped.chunks_exact(row as usize) {
                bytes.extend_from_slice(&r[..core.extent.width as usize * 4]);
            }
            drop(mapped);
            readback.unmap();
            ensure!(
                bytes.chunks_exact(4).all(|p| p[3] == 0),
                "checkpoint reserved byte lane is nonzero"
            );
            check()?;
            Ok(bytes)
        })();
        // Flush even on cancellation after queue.write_texture: no pending upload
        // can outlive its reservation or a discarded pooled texture.
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        for texture in textures {
            pool.discard(texture);
        }
        if let Some(e) = validation {
            anyhow::bail!("checkpoint GPU validation: {e}");
        }
        ctx.check()?;
        result
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn uniform_is_static_and_bounded() {
        assert_eq!(std::mem::size_of::<super::Uniform>(), 96);
    }
}
