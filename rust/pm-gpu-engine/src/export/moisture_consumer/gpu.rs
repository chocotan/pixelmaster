use super::{
    plan::{ConsumerStage, PlaneFootprint},
    ConsumerEpoch, MaskProjection,
};
use crate::{
    export::SourceWindow,
    texture_pool::{PoolTexture, TextureKey, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Context, Result};
use pm_render_contract::RenderExtent;
use wgpu::util::DeviceExt;
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct Uniform {
    size: [u32; 4],
    ab: [u32; 4],
    cd: [u32; 4],
    canvas: [u32; 4],
    controls: [f32; 4],
    windows: [[u32; 4]; 6],
    tile: [u32; 4],
    guide: [u32; 4],
    mask: [u32; 4],
}
unsafe impl bytemuck::Zeroable for Uniform {}
unsafe impl bytemuck::Pod for Uniform {}
fn rect(w: SourceWindow) -> [u32; 4] {
    [w.origin[0], w.origin[1], w.extent.width, w.extent.height]
}
impl Uniform {
    pub fn new(
        epoch: &ConsumerEpoch,
        stage: &ConsumerStage,
        core: SourceWindow,
        dimensions: [[u32; 2]; 4],
        windows: &[Option<PlaneFootprint>; 6],
    ) -> Self {
        let [w, h] = epoch.pyramid.prepared.key.canvas;
        Self {
            size: [
                stage.extent.width,
                stage.extent.height,
                stage.level,
                stage.flags,
            ],
            ab: [
                dimensions[0][0],
                dimensions[0][1],
                dimensions[1][0],
                dimensions[1][1],
            ],
            cd: [
                dimensions[2][0],
                dimensions[2][1],
                dimensions[3][0],
                dimensions[3][1],
            ],
            canvas: [w, h, w.div_ceil(64) * 64, h.div_ceil(64) * 64],
            controls: [
                f32::from_bits(epoch.amount_bits[0]) / 100.,
                f32::from_bits(epoch.amount_bits[1]) / 100.,
                if epoch.projection == MaskProjection::OriginalCanvas {
                    1.
                } else {
                    0.
                },
                0.,
            ],
            windows: windows.map(|v| v.map_or([0; 4], |f| rect(f.primary))),
            tile: rect(core),
            guide: windows[1].and_then(|f| f.guide).map_or([0; 4], rect),
            mask: [epoch.mask.extent.width, epoch.mask.extent.height, 0, 0],
        }
    }
}
pub(super) struct TextureUpload<'a> {
    pub binding: u32,
    pub extent: RenderExtent,
    pub format: wgpu::TextureFormat,
    pub bytes: &'a [u8],
}
pub(super) struct ConsumerGpu {
    pipelines: Vec<(String, wgpu::ComputePipeline)>,
}
impl ConsumerGpu {
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        ctx.check()?;
        ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = (|| {
            let mut pipelines = vec![];
            for (source, names) in super::actual_shader_sources()?.into_iter().zip([
                &["init", "refine", "clean"][..],
                &["top", "direction", "majority", "directed"][..],
                &["up", "finish"][..],
                &["mask_gather"][..],
            ]) {
                let module = ctx
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("bounded native moisture consumer"),
                        source: wgpu::ShaderSource::Wgsl(source.into()),
                    });
                for entry in names {
                    pipelines.push((
                        entry.to_string(),
                        ctx.device
                            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                                label: Some(entry),
                                layout: None,
                                module: &module,
                                entry_point: Some(entry),
                                compilation_options: Default::default(),
                                cache: None,
                            }),
                    ));
                }
            }
            Ok(Self { pipelines })
        })();
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        let oom = pollster::block_on(ctx.device.pop_error_scope());
        ensure!(
            validation.is_none() && oom.is_none(),
            "consumer pipeline error: {validation:?} {oom:?}"
        );
        ctx.check()?;
        result
    }
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        entry: &str,
        u: &Uniform,
        inputs: &[Option<Vec<u8>>; 6],
        textures: &[TextureUpload<'_>],
        words: u32,
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<Vec<u8>> {
        let mut pooled = vec![];
        ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let result = self.dispatch(
            ctx,
            pool,
            entry,
            u,
            inputs,
            textures,
            words,
            check,
            &mut pooled,
        );
        // Flush pending queue texture uploads even on cancellation before submit.
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        let oom = pollster::block_on(ctx.device.pop_error_scope());
        for t in pooled {
            pool.discard(t);
        }
        ensure!(
            validation.is_none() && oom.is_none(),
            "consumer GPU error: {validation:?} {oom:?}"
        );
        ctx.check()?;
        result
    }
    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        entry: &str,
        u: &Uniform,
        inputs: &[Option<Vec<u8>>; 6],
        textures: &[TextureUpload<'_>],
        words: u32,
        check: &mut impl FnMut() -> Result<()>,
        pooled: &mut Vec<PoolTexture>,
    ) -> Result<Vec<u8>> {
        check()?;
        let finish = entry == "finish";
        let pixels = u64::from(u.tile[2]) * u64::from(u.tile[3]);
        let output_bytes = pixels * u64::from(words) * 4;
        let limit = u64::from(ctx.device.limits().max_storage_buffer_binding_size);
        ensure!(
            output_bytes <= limit && inputs.iter().flatten().all(|b| b.len() as u64 <= limit),
            "consumer window exceeds binding limit"
        );
        let buffers: Vec<_> = inputs
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                b.as_ref().map(|b| {
                    (
                        i,
                        ctx.device
                            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                                label: Some("bounded native plane window"),
                                contents: b,
                                usage: wgpu::BufferUsages::STORAGE,
                            }),
                    )
                })
            })
            .collect();
        let uniform = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("native global extents and disjoint windows"),
                contents: bytemuck::bytes_of(u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        for t in textures {
            let bytes_per_pixel = match t.format {
                wgpu::TextureFormat::Rgba32Float => 16,
                _ => 4,
            };
            ensure!(
                t.bytes.len() as u64 == t.extent.pixels() * u64::from(bytes_per_pixel),
                "consumer texture upload length"
            );
            let texture = pool.acquire(
                &ctx.device,
                TextureKey {
                    width: t.extent.width,
                    height: t.extent.height,
                    format: t.format,
                },
            )?;
            pooled.push(texture);
            let texture = &pooled.last().unwrap().texture;
            ctx.queue.write_texture(
                texture.as_image_copy(),
                t.bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(t.extent.width * bytes_per_pixel),
                    rows_per_image: Some(t.extent.height),
                },
                texture.size(),
            );
        }
        let output = if finish {
            pooled.push(pool.acquire(
                &ctx.device,
                TextureKey {
                    width: u.tile[2],
                    height: u.tile[3],
                    format: wgpu::TextureFormat::Rgba8Uint,
                },
            )?);
            None
        } else {
            Some(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bounded native plane output"),
                size: output_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }))
        };
        let stride = if finish {
            (u.tile[2] * 4).div_ceil(256) * 256
        } else {
            u.tile[2] * words * 4
        };
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bounded consumer readback"),
            size: u64::from(stride) * u64::from(u.tile[3]),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let tables = if matches!(
            entry,
            "init" | "top" | "direction" | "directed" | "up" | "finish"
        ) {
            Some(
                ctx.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("native fixed moisture tables"),
                        contents: &crate::passes::portrait_beauty::moisture::table_bytes(),
                        usage: wgpu::BufferUsages::STORAGE,
                    }),
            )
        } else {
            None
        };
        let views: Vec<_> = pooled
            .iter()
            .map(|p| p.texture.create_view(&Default::default()))
            .collect();
        let mut entries: Vec<_> = buffers
            .iter()
            .map(|(b, r)| wgpu::BindGroupEntry {
                binding: *b as u32,
                resource: r.as_entire_binding(),
            })
            .collect();
        entries.push(wgpu::BindGroupEntry {
            binding: 7,
            resource: uniform.as_entire_binding(),
        });
        if let Some(b) = &output {
            entries.push(wgpu::BindGroupEntry {
                binding: 6,
                resource: b.as_entire_binding(),
            });
        }
        if let Some(b) = &tables {
            entries.push(wgpu::BindGroupEntry {
                binding: 12,
                resource: b.as_entire_binding(),
            });
        }
        for (i, t) in textures.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: t.binding,
                resource: wgpu::BindingResource::TextureView(&views[i]),
            });
        }
        if finish {
            entries.push(wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::TextureView(views.last().unwrap()),
            });
        }
        let pipeline = &self
            .pipelines
            .iter()
            .find(|(n, _)| n == entry)
            .context("unknown consumer entry")?
            .1;
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        check()?;
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(u.tile[2].div_ceil(8), u.tile[3].div_ceil(8), 1);
        }
        if let Some(b) = &output {
            encoder.copy_buffer_to_buffer(b, 0, &readback, 0, output_bytes);
        } else {
            encoder.copy_texture_to_buffer(
                pooled.last().unwrap().texture.as_image_copy(),
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride),
                        rows_per_image: Some(u.tile[3]),
                    },
                },
                pooled.last().unwrap().texture.size(),
            );
        }
        check()?;
        ctx.queue.submit(Some(encoder.finish()));
        check()?;
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv().context("consumer readback callback lost")??;
        check()?;
        let mapped = readback.slice(..).get_mapped_range();
        let mut bytes = vec![0; output_bytes as usize];
        let row = u.tile[2] as usize * words as usize * 4;
        for (out, input) in bytes
            .chunks_exact_mut(row)
            .zip(mapped.chunks_exact(stride as usize))
        {
            out.copy_from_slice(&input[..row]);
        }
        drop(mapped);
        readback.unmap();
        check()?;
        Ok(bytes)
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn uniform_bound() {
        assert_eq!(std::mem::size_of::<super::Uniform>(), 224);
    }
}
