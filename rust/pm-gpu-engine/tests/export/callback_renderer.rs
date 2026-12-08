use crate::export::*;
use anyhow::{ensure, Result};
use pm_gpu_engine::GpuContext;
use pm_render_contract::ElementType;
use wgpu::util::DeviceExt;

/// An actual GPU test renderer, NOT the product S1/S5/S7 pipeline.
pub struct CallbackRenderer<'a> {
    ctx: &'a GpuContext,
    affine: [f32; 6],
    sdr: wgpu::ComputePipeline,
    hdr: wgpu::ComputePipeline,
    pub observed_peak: u64,
}

impl<'a> CallbackRenderer<'a> {
    pub fn new(ctx: &'a GpuContext, affine: [f32; 6]) -> Self {
        let pipeline = |format: wgpu::TextureFormat, declaration: &str| {
            let layout = ctx
                .device
                .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("export callback layout"),
                    entries: &[
                        wgpu::BindGroupLayoutEntry {
                            binding: 0,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Texture {
                                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                                view_dimension: wgpu::TextureViewDimension::D2,
                                multisampled: false,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 1,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::StorageTexture {
                                access: wgpu::StorageTextureAccess::WriteOnly,
                                format,
                                view_dimension: wgpu::TextureViewDimension::D2,
                            },
                            count: None,
                        },
                        wgpu::BindGroupLayoutEntry {
                            binding: 2,
                            visibility: wgpu::ShaderStages::COMPUTE,
                            ty: wgpu::BindingType::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                min_binding_size: None,
                            },
                            count: None,
                        },
                    ],
                });
            let shader = ctx
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("test-only export callback"),
                    source: wgpu::ShaderSource::Wgsl(
                        include_str!("callback.wgsl")
                            .replace("OUTPUT_FORMAT", declaration)
                            .into(),
                    ),
                });
            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: None,
                        bind_group_layouts: &[&layout],
                        push_constant_ranges: &[],
                    });
            ctx.device
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("export callback fixture"),
                    layout: Some(&pipeline_layout),
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        };
        Self {
            ctx,
            affine,
            sdr: pipeline(wgpu::TextureFormat::Rgba8Unorm, "rgba8unorm"),
            hdr: pipeline(wgpu::TextureFormat::Rgba32Float, "rgba32float"),
            observed_peak: 0,
        }
    }
}

impl TileRenderer for CallbackRenderer<'_> {
    fn resources(&self, r: &TileRequest<'_>) -> Result<ResourceRequirements> {
        let bpp = r.output.format().bytes_per_pixel();
        Ok(ResourceRequirements {
            working_gpu_bytes: r.tile.render_extent.pixels() * bpp + 80,
            readback_slots: 1,
            resident_host_bytes: r.source.extent.pixels() * 32
                + u64::from(r.tile.region.canvas_width)
                    * u64::from(r.tile.region.canvas_height)
                    * 32,
            working_host_bytes: r.tile.render_extent.pixels() * bpp * 3,
            ..Default::default()
        })
    }

    fn render(
        &mut self,
        r: &TileRequest<'_>,
        source: SourceWindowData<'_>,
    ) -> Result<RenderedTile> {
        let ctx = self.ctx;
        let hdr = r.output.format() == ExportFormat::HdrRgba32Float;
        let format = if hdr {
            wgpu::TextureFormat::Rgba32Float
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };
        let bpp = r.output.format().bytes_per_pixel() as u32;
        let tex = |size: [u32; 2], format, usage| {
            ensure!(
                size.into_iter()
                    .all(|v| v <= ctx.device.limits().max_texture_dimension_2d),
                "test texture exceeds GPU dimension limit"
            );
            Ok::<_, anyhow::Error>(ctx.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("bounded export callback texture"),
                size: wgpu::Extent3d {
                    width: size[0],
                    height: size[1],
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            }))
        };
        let input_format = if source.descriptor.element_type == ElementType::F16 {
            wgpu::TextureFormat::Rgba16Float
        } else {
            wgpu::TextureFormat::Rgba32Float
        };
        let input = tex(
            [source.window.extent.width, source.window.extent.height],
            input_format,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        )?;
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &input,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            source.bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(
                    source.window.extent.width * source.descriptor.bytes_per_pixel()? as u32,
                ),
                rows_per_image: Some(source.window.extent.height),
            },
            input.size(),
        );
        let output = tex(
            [r.tile.render_extent.width, r.tile.render_extent.height],
            format,
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        )?;
        let mut words = [0u32; 20];
        words[..4].copy_from_slice(
            &[
                source.descriptor.extent.width as f32,
                source.descriptor.extent.height as f32,
                r.tile.region.canvas_width as f32,
                r.tile.region.canvas_height as f32,
            ]
            .map(f32::to_bits),
        );
        words[4..8].copy_from_slice(&[
            r.tile.render_origin[0] as i32 as u32,
            r.tile.render_origin[1] as i32 as u32,
            source.window.origin[0],
            source.window.origin[1],
        ]);
        words[8..11].copy_from_slice(
            &self.affine[..3]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );
        words[12..15].copy_from_slice(
            &self.affine[3..]
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
        );
        words[16] = r.output.hdr().map_or(1., |m| m.peak_linear).to_bits();
        words[17] = (if hdr { 1.0f32 } else { 0. }).to_bits();
        let uniform = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("80-byte export callback uniform"),
                contents: bytemuck::cast_slice(&words),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let pipeline = if hdr { &self.hdr } else { &self.sdr };
        let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(
                        &input.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(
                        &output.create_view(&Default::default()),
                    ),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let row = output.width() * bpp;
        let padded_row = row.div_ceil(256) * 256;
        let readback_bytes = u64::from(padded_row) * u64::from(output.height());
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("single export callback readback slot"),
            size: readback_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let actual_tracked = source.bytes.len() as u64
            + r.tile.render_extent.pixels() * u64::from(bpp)
            + 80
            + readback_bytes;
        let audit = MemoryAudit::for_tile(
            r.tile,
            r.source,
            r.window,
            u64::from(bpp),
            self.resources(r)?,
            crate::texture_pool::DEFAULT_TEXTURE_BUDGET,
            1 << 30,
        )?;
        ensure!(
            actual_tracked == audit.tracked_gpu_bytes,
            "callback inventory differs from audited GPU allocations"
        );
        self.observed_peak = self.observed_peak.max(actual_tracked);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &output,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(output.height()),
                },
            },
            output.size(),
        );
        ctx.queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |v| {
            tx.send(v).unwrap();
        });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv()??;
        let bytes: Vec<u8> = {
            let mapped = readback.slice(..).get_mapped_range();
            mapped
                .chunks_exact(padded_row as usize)
                .flat_map(|r| r[..row as usize].iter().copied())
                .collect()
        };
        readback.unmap();
        ctx.check()?;
        let pixels = if hdr {
            TilePixels::Rgba32Float(
                bytes
                    .chunks_exact(4)
                    .map(|p| f32::from_ne_bytes(p.try_into().unwrap()))
                    .collect(),
            )
        } else {
            TilePixels::Rgba8(bytes)
        };
        RenderedTile::crop(r, pixels)
    }
}
