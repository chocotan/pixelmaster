//! Cached GPU pass for 2.5D Depth-Aware Lens Blur.

use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

pub const SHADER_SOURCE: &str = include_str!("../shaders/lens_blur.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LensBlurUniform {
    /// `[blur_amount (0..1), focus_depth (0..1), focus_range (0.05..0.5), catseye (0..1)]`
    pub controls: [f32; 4],
    /// `[origin_u, origin_v, span_u, span_v]`
    pub region: [f32; 4],
    /// `[max_radius_px, full_w, full_h, 0.0]`
    pub scale: [f32; 4],
}
unsafe impl bytemuck::Zeroable for LensBlurUniform {}
unsafe impl bytemuck::Pod for LensBlurUniform {}

pub struct LensBlurPass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
}

impl LensBlurPass {
    pub fn new(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lens_blur.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADER_SOURCE.into()),
        });
        let tex_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("LensBlur bind group layout"),
            entries: &[
                tex_entry(0),
                tex_entry(1),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("LensBlur pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("LensBlur compute pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache,
        });
        Self { pipeline, layout }
    }

    pub fn run_rgba8_in_place(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        cache: Option<&wgpu::PipelineCache>,
        rgba: &mut [u8],
        frame_w: u32,
        frame_h: u32,
        depth_w: u32,
        depth_h: u32,
        depth_values: &[f32],
        uniform: LensBlurUniform,
    ) -> Result<()> {
        ensure!(frame_w > 0 && frame_h > 0 && rgba.len() >= (frame_w as usize * frame_h as usize * 4));
        ensure!(depth_w > 0 && depth_h > 0 && depth_values.len() == (depth_w as usize * depth_h as usize));

        let pass = Self::new(device, cache);
        let src_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("LensBlur src"),
            size: wgpu::Extent3d {
                width: frame_w,
                height: frame_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let dst_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("LensBlur dst"),
            size: wgpu::Extent3d {
                width: frame_w,
                height: frame_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("LensBlur depth"),
            size: wgpu::Extent3d {
                width: depth_w,
                height: depth_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            src_tex.as_image_copy(),
            &rgba[..frame_w as usize * frame_h as usize * 4],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(frame_w * 4),
                rows_per_image: Some(frame_h),
            },
            wgpu::Extent3d {
                width: frame_w,
                height: frame_h,
                depth_or_array_layers: 1,
            },
        );
        queue.write_texture(
            depth_tex.as_image_copy(),
            bytemuck::cast_slice(depth_values),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(depth_w * 4),
                rows_per_image: Some(depth_h),
            },
            wgpu::Extent3d {
                width: depth_w,
                height: depth_h,
                depth_or_array_layers: 1,
            },
        );

        let uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("LensBlur uniform"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let src_view = src_tex.create_view(&Default::default());
        let depth_view = depth_tex.create_view(&Default::default());
        let dst_view = dst_tex.create_view(&Default::default());
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("LensBlur bg"),
            layout: &pass.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniform_buf.as_entire_binding(),
                },
            ],
        });

        let padded_bpr = ((frame_w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT))
            * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("LensBlur readback"),
            size: u64::from(padded_bpr) * u64::from(frame_h),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("LensBlur encoder"),
        });
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("LensBlur"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&pass.pipeline);
            cpass.set_bind_group(0, &bg, &[]);
            cpass.dispatch_workgroups(frame_w.div_ceil(8), frame_h.div_ceil(8), 1);
        }
        encoder.copy_texture_to_buffer(
            dst_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bpr),
                    rows_per_image: Some(frame_h),
                },
            },
            wgpu::Extent3d {
                width: frame_w,
                height: frame_h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit(Some(encoder.finish()));
        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|e| anyhow::anyhow!("lens_blur readback recv: {e}"))??;
        let mapped = slice.get_mapped_range();
        let row_bytes = frame_w as usize * 4;
        for y in 0..frame_h as usize {
            let src_off = y * padded_bpr as usize;
            let dst_off = y * row_bytes;
            rgba[dst_off..dst_off + row_bytes].copy_from_slice(&mapped[src_off..src_off + row_bytes]);
        }
        drop(mapped);
        readback.unmap();
        Ok(())
    }
}
