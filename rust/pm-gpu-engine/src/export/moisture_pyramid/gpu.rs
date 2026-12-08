use super::{plan::GatherWindow, NativeYuv, PyramidStage};
use crate::{
    export::SourceWindow,
    texture_pool::{TextureKey, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Context, Result};
use pm_render_contract::RenderExtent;
use wgpu::util::DeviceExt;
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct Uniform {
    size: [u32; 4],
    ab: [u32; 4],
    cd: [u32; 4],
    canvas: [u32; 4],
    controls: [f32; 4],
    window: [u32; 4],
    tile: [u32; 4],
    strip: [u32; 4],
}
unsafe impl bytemuck::Zeroable for Uniform {}
unsafe impl bytemuck::Pod for Uniform {}
pub(super) enum Upload<'a> {
    Working(&'a [u8]),
    Packed(&'a [NativeYuv]),
}
pub(super) struct PyramidGpu {
    pipelines: [wgpu::ComputePipeline; 2],
}
impl PyramidGpu {
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        ctx.check()?;
        let source = super::actual_shader_source()?;
        ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("native Moisture pyramid window IO"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipelines = ["build", "down"].map(|entry| {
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
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        let oom = pollster::block_on(ctx.device.pop_error_scope());
        ensure!(
            validation.is_none() && oom.is_none(),
            "pyramid pipeline error: {validation:?} {oom:?}"
        );
        ctx.check()?;
        Ok(Self { pipelines })
    }
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        stage: PyramidStage,
        canvas: [u32; 2],
        input: RenderExtent,
        core: SourceWindow,
        gather: GatherWindow,
        source: Upload<'_>,
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<Vec<NativeYuv>> {
        let mut texture = None;
        ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = (|| {
            check()?;
            let output_bytes = core.extent.pixels() * 8;
            ensure!(
                output_bytes <= u64::from(ctx.device.limits().max_storage_buffer_binding_size)
                    && gather.pixels() * 8
                        <= u64::from(ctx.device.limits().max_storage_buffer_binding_size),
                "pyramid tile exceeds binding limit"
            );
            let mut input_buffer = None;
            match source {
                Upload::Working(bytes) => {
                    ensure!(
                        stage.entry == "build"
                            && bytes.len() == gather.window.extent.pixels() as usize * 4,
                        "working upload contract"
                    );
                    texture = Some(pool.acquire(
                        &ctx.device,
                        TextureKey {
                            width: gather.window.extent.width,
                            height: gather.window.extent.height,
                            format: wgpu::TextureFormat::Rgba8Uint,
                        },
                    )?);
                    let t = &texture.as_ref().unwrap().texture;
                    ctx.queue.write_texture(
                        t.as_image_copy(),
                        bytes,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(t.width() * 4),
                            rows_per_image: Some(t.height()),
                        },
                        t.size(),
                    );
                }
                Upload::Packed(words) => {
                    ensure!(
                        stage.entry == "down" && words.len() == gather.pixels() as usize,
                        "packed upload contract"
                    );
                    input_buffer = Some(ctx.device.create_buffer_init(
                        &wgpu::util::BufferInitDescriptor {
                            label: Some("bounded native packed halo + carry strip"),
                            contents: bytemuck::cast_slice(words),
                            usage: wgpu::BufferUsages::STORAGE,
                        },
                    ));
                }
            }
            check()?;
            let output = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bounded packed pyramid output"),
                size: output_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bounded packed pyramid readback"),
                size: output_bytes,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });
            let w = gather.window;
            let u = Uniform {
                size: [
                    stage.extent.width,
                    stage.extent.height,
                    stage.level as u32,
                    0,
                ],
                ab: [input.width, input.height, 1, 1],
                cd: [1; 4],
                canvas: [canvas[0], canvas[1], 0, 0],
                controls: [0.; 4],
                window: [w.origin[0], w.origin[1], w.extent.width, w.extent.height],
                tile: [
                    core.origin[0],
                    core.origin[1],
                    core.extent.width,
                    core.extent.height,
                ],
                strip: [
                    (w.extent.pixels() * 2) as u32,
                    gather.strip_y,
                    ((w.extent.pixels() + u64::from(gather.strip_height)) * 2) as u32,
                    0,
                ],
            };
            let uniform = ctx
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("native global dimensions + bounded IO"),
                    contents: bytemuck::bytes_of(&u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: output.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: uniform.as_entire_binding(),
                },
            ];
            let view = texture
                .as_ref()
                .map(|t| t.texture.create_view(&Default::default()));
            if let Some(v) = &view {
                entries.push(wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(v),
                });
            }
            if let Some(b) = &input_buffer {
                entries.push(wgpu::BindGroupEntry {
                    binding: 0,
                    resource: b.as_entire_binding(),
                });
            }
            let pipeline = &self.pipelines[usize::from(stage.entry == "down")];
            let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(stage.entry),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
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
            encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, output_bytes);
            check()?;
            ctx.queue.submit(Some(encoder.finish()));
            check()?;
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            ctx.device.poll(wgpu::Maintain::Wait);
            rx.recv().context("pyramid readback callback lost")??;
            check()?;
            let mapped = readback.slice(..).get_mapped_range();
            let mut words = vec![NativeYuv::default(); core.extent.pixels() as usize];
            bytemuck::cast_slice_mut(&mut words).copy_from_slice(&mapped);
            drop(mapped);
            readback.unmap();
            ensure!(
                words.iter().all(|p| p.words[1] <= 65535),
                "native packed reserved bits changed"
            );
            check()?;
            Ok(words)
        })();
        // Pending write_texture uploads must finish before pool or budget release.
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        let oom = pollster::block_on(ctx.device.pop_error_scope());
        if let Some(t) = texture {
            pool.discard(t);
        }
        ensure!(
            validation.is_none() && oom.is_none(),
            "pyramid GPU error: {validation:?} {oom:?}"
        );
        ctx.check()?;
        result
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn bounded_uniform() {
        assert_eq!(std::mem::size_of::<super::Uniform>(), 128);
    }
}
