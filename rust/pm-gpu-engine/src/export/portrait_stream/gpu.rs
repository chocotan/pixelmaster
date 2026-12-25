use super::{shader, SourceWindow};
use crate::{
    texture_pool::{PoolTexture, TextureKey, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Context, Result};
use std::collections::HashMap;
use wgpu::util::DeviceExt;
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub(super) struct Address {
    pub tile: [u32; 4],
    pub windows: [[i32; 4]; 16],
}
unsafe impl bytemuck::Zeroable for Address {}
unsafe impl bytemuck::Pod for Address {}
impl Address {
    pub fn new(core: SourceWindow) -> Self {
        Self {
            tile: [
                core.origin[0],
                core.origin[1],
                core.extent.width,
                core.extent.height,
            ],
            windows: [[0, 0, 1, 1]; 16],
        }
    }
    pub fn input(&mut self, binding: u32, origin: [u32; 2], full: [u32; 2]) {
        self.windows[binding as usize] = [
            origin[0] as i32,
            origin[1] as i32,
            full[0] as i32,
            full[1] as i32,
        ];
    }
}
pub(super) struct Upload {
    pub binding: u32,
    pub extent: [u32; 2],
    pub format: wgpu::TextureFormat,
    pub bytes: Vec<u8>,
}
pub(crate) struct WindowGpu {
    pipelines: HashMap<(String, String), wgpu::ComputePipeline>,
    hlf_lut: Option<wgpu::Buffer>,
}
impl WindowGpu {
    pub fn new(ctx: &GpuContext, hlf: bool) -> Result<Self> {
        ctx.check()?;
        let result = ctx.with_validation_and_oom_scope("stream pipeline", |device, _| {
            let cache = ctx.pipeline_cache();
            let mut pipelines = HashMap::new();
            for (name, source) in shader::actual_shader_sources()? {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some(name),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
                let names = if name.ends_with("_gather") {
                    &["gather"][..]
                } else {
                    shader::MODULES.iter().find(|(n, _)| *n == name).unwrap().1
                };
                for entry in names {
                    pipelines.insert(
                        (name.into(), (*entry).into()),
                        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(entry),
                            layout: None,
                            module: &module,
                            entry_point: Some(entry),
                            compilation_options: Default::default(),
                            cache,
                        }),
                    );
                }
            }
            let hlf_lut=hlf.then(||device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label:Some("bounded stream exact HLF spline LUT"),
                contents:bytemuck::cast_slice(crate::passes::portrait_beauty::hlf_math::packed_brightness_lut()),
                usage:wgpu::BufferUsages::STORAGE,
            }));
            Ok(Self { pipelines, hlf_lut })
        })?;
        ctx.mark_pipeline_cache_dirty();
        Ok(result)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        module: &str,
        entry: &str,
        uniform_binding: u32,
        uniform: &[u8],
        address: &Address,
        uploads: &[Upload],
        aux: &[(u32, &[u8])],
        outputs: &[(u32, wgpu::TextureFormat)],
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<Vec<Vec<u8>>> {
        ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut textures = Vec::new();
        let result = self.dispatch(
            ctx,
            pool,
            module,
            entry,
            uniform_binding,
            uniform,
            address,
            uploads,
            aux,
            outputs,
            check,
            &mut textures,
        );
        ctx.queue.submit([]);
        ctx.device.poll(wgpu::Maintain::Wait);
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        let oom = pollster::block_on(ctx.device.pop_error_scope());
        for t in textures {
            pool.discard(t);
        }
        ensure!(
            validation.is_none() && oom.is_none(),
            "stream dispatch {module}/{entry}: {validation:?} {oom:?}"
        );
        ctx.check()?;
        result
    }
    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        module: &str,
        entry: &str,
        uniform_binding: u32,
        uniform: &[u8],
        address: &Address,
        uploads: &[Upload],
        aux: &[(u32, &[u8])],
        outputs: &[(u32, wgpu::TextureFormat)],
        check: &mut impl FnMut() -> Result<()>,
        textures: &mut Vec<PoolTexture>,
    ) -> Result<Vec<Vec<u8>>> {
        check()?;
        if module=="frequency" && matches!(entry,"mean_finish"|"reconstruct_byte"|"reconstruct_face_roi") {
            ensure!(address.windows[4][..2]==[0,0],"HLF global statistics table must retain origin zero");
        }
        let mut views = Vec::with_capacity(uploads.len() + outputs.len());
        let mut sampled_charges = Vec::new();
        for u in uploads {
            let bpp = if u.format == wgpu::TextureFormat::R8Unorm {
                1
            } else if matches!(u.format, wgpu::TextureFormat::Rgba32Float | wgpu::TextureFormat::Rgba32Uint) {
                16
            } else if u.format == wgpu::TextureFormat::Rgba16Float {
                8
            } else {
                4
            };
            ensure!(
                u.bytes.len() == u.extent[0] as usize * u.extent[1] as usize * bpp,
                "stream upload byte count"
            );
            let sampled;
            let t = if u.format == wgpu::TextureFormat::R8Unorm {
                // R8 is sampled only; pooled textures also require storage support.
                sampled_charges.push(pool.reserve_external(u.bytes.len() as u64)?);
                sampled = ctx.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("S3 skin plane"),
                    size: wgpu::Extent3d { width: u.extent[0], height: u.extent[1], depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: u.format,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                &sampled
            } else {
                textures.push(pool.acquire(&ctx.device, TextureKey {
                    width: u.extent[0], height: u.extent[1], format: u.format,
                })?);
                &textures.last().unwrap().texture
            };
            views.push(t.create_view(&Default::default()));
            ctx.queue.write_texture(
                t.as_image_copy(),
                &u.bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(u.extent[0] * bpp as u32),
                    rows_per_image: Some(u.extent[1]),
                },
                t.size(),
            );
            check()?;
        }
        let first_output = textures.len();
        for (_, format) in outputs {
            textures.push(pool.acquire(
                &ctx.device,
                TextureKey {
                    width: address.tile[2],
                    height: address.tile[3],
                    format: *format,
                },
            )?);
        }
        views.extend(textures[first_output..].iter().map(|t| t.texture.create_view(&Default::default())));
        let mut entries: Vec<_> = uploads
            .iter()
            .map(|u| u.binding)
            .chain(outputs.iter().map(|o| o.0))
            .zip(&views)
            .map(|(binding, view)| wgpu::BindGroupEntry {
                binding,
                resource: wgpu::BindingResource::TextureView(view),
            })
            .collect();
        let params = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("original production stage uniform"),
                contents: uniform,
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let skin_window = [
            address.tile[0], address.tile[1],
            address.windows[0][0] as u32, address.windows[0][1] as u32,
            address.windows[1][0] as u32, address.windows[1][1] as u32, 0, 0,
        ];
        let skin = module == "skin_texture";
        let address_buffer = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("full coordinates and independent input windows"),
                contents: if skin { bytemuck::bytes_of(&skin_window) } else { bytemuck::bytes_of(address) },
                usage: wgpu::BufferUsages::UNIFORM,
            });
        if !matches!(module, "prepare_gather" | "exit_gather") {
            entries.push(wgpu::BindGroupEntry {
                binding: uniform_binding,
                resource: params.as_entire_binding(),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: if skin { 12 } else { 16 },
            resource: address_buffer.as_entire_binding(),
        });
        let buffers: Vec<_> = aux
            .iter()
            .map(|(binding, data)| {
                (
                    *binding,
                    ctx.device
                        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("bounded stream auxiliary window"),
                            contents: data,
                            usage: wgpu::BufferUsages::STORAGE,
                        }),
                )
            })
            .collect();
        for (binding, b) in &buffers {
            entries.push(wgpu::BindGroupEntry {
                binding: *binding,
                resource: b.as_entire_binding(),
            });
        }
        if module=="frequency" && entry=="reconstruct_byte" {
            let lut=self.hlf_lut.as_ref().context("HLF LUT was not admitted by stream budget")?;
            entries.push(wgpu::BindGroupEntry {binding:14,resource:lut.as_entire_binding()});
        }
        let gather = entry == "gather";
        let requests = gather.then(|| {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("real source sampler integer requests"),
                size: u64::from(address.tile[2]) * u64::from(address.tile[3]) * 40,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        if let Some(b) = &requests {
            entries.push(wgpu::BindGroupEntry {
                binding: 17,
                resource: b.as_entire_binding(),
            });
        }
        let pipeline = self
            .pipelines
            .get(&(module.into(), entry.into()))
            .context("stream pipeline absent")?;
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(entry),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let widths: Vec<u32> = if gather {
            vec![address.tile[2] * 40]
        } else {
            outputs
                .iter()
                .map(|(_, f)| {
                    address.tile[2]
                        * match *f {
                            wgpu::TextureFormat::Rgba32Float | wgpu::TextureFormat::Rgba32Uint => 16,
                            wgpu::TextureFormat::Rgba16Float => 8,
                            _ => 4,
                        }
                })
                .collect()
        };
        let strides: Vec<_> = widths
            .iter()
            .map(|w| if gather { *w } else { w.div_ceil(256) * 256 })
            .collect();
        let readbacks: Vec<_> = strides
            .iter()
            .map(|row| {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("bounded stage readback"),
                    size: u64::from(*row) * u64::from(address.tile[3]),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            })
            .collect();
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            let groups=dispatch_grid(module,entry,[address.tile[2],address.tile[3]]);
            pass.dispatch_workgroups(groups[0],groups[1],1);
        }
        if let Some(b) = &requests {
            encoder.copy_buffer_to_buffer(b, 0, &readbacks[0], 0, b.size());
        } else {
            for (i, b) in readbacks.iter().enumerate() {
                let texture = &textures[first_output + i].texture;
                encoder.copy_texture_to_buffer(
                    texture.as_image_copy(),
                    wgpu::TexelCopyBufferInfo {
                        buffer: b,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(strides[i]),
                            rows_per_image: Some(address.tile[3]),
                        },
                    },
                    texture.size(),
                );
            }
        }
        check()?;
        ctx.queue.submit(Some(encoder.finish()));
        check()?;
        let mut result = Vec::new();
        for ((buffer, row), width) in readbacks.iter().zip(&strides).zip(&widths) {
            let (tx, rx) = std::sync::mpsc::sync_channel(1);
            buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
            ctx.device.poll(wgpu::Maintain::Wait);
            rx.recv().context("stream map callback missing")??;
            check()?;
            let mapped = buffer.slice(..).get_mapped_range();
            let mut bytes = Vec::with_capacity(*width as usize * address.tile[3] as usize);
            for data in mapped.chunks_exact(*row as usize) {
                bytes.extend_from_slice(&data[..*width as usize]);
            }
            drop(mapped);
            buffer.unmap();
            result.push(bytes);
        }
        check()?;
        Ok(result)
    }
}
pub(super) fn dispatch_grid(module: &str, entry: &str, size: [u32;2]) -> [u32;2] {
    match (module,entry) {
        ("frequency","surface")=>[(size[0].div_ceil(32)*size[1]).div_ceil(32),1],
        ("frequency","mean_finish")=>[1,1],
        _=>size.map(|v|v.div_ceil(8)),
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn bounded_uniform() {
        assert_eq!(std::mem::size_of::<super::Address>(), 272);
    }
}
