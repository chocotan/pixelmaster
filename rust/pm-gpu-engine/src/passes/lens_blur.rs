//! Depth-aware lens blur. Only the pipeline and layout outlive a frame.

use crate::passes::compute;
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

pub(crate) struct LensBlurFrame<'a> {
    rgba: &'a mut [u8],
    frame_size: [u32; 2],
    depth_size: [u32; 2],
    depth_values: &'a [f32],
    uniform: LensBlurUniform,
}

impl<'a> LensBlurFrame<'a> {
    pub(crate) fn new(
        rgba: &'a mut [u8],
        frame_size: [u32; 2],
        depth_size: [u32; 2],
        depth_values: &'a [f32],
        uniform: LensBlurUniform,
    ) -> Result<Self> {
        let pixels = |[w, h]: [u32; 2]| (w as usize).checked_mul(h as usize);
        ensure!(
            !frame_size.contains(&0)
                && pixels(frame_size)
                    .and_then(|n| n.checked_mul(4))
                    .is_some_and(|n| n <= rgba.len()),
            "invalid lens blur RGBA8 frame"
        );
        ensure!(
            !depth_size.contains(&0) && pixels(depth_size) == Some(depth_values.len()),
            "invalid lens blur depth map"
        );
        Ok(Self {
            rgba,
            frame_size,
            depth_size,
            depth_values,
            uniform,
        })
    }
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
        let pipeline = compute::pipeline(
            device, &module, Some(&pipeline_layout),
            "LensBlur compute pipeline", "main", cache,
        );
        Self { pipeline, layout }
    }

    /// One-shot entry for callers with raw device handles. Repeated product
    /// renders use the validated pass retained by WgpuRenderEngine instead.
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
        let frame = LensBlurFrame::new(
            rgba,
            [frame_w, frame_h],
            [depth_w, depth_h],
            depth_values,
            uniform,
        )?;
        Self::new(device, cache).dispatch(device, queue, frame)
    }

    pub(crate) fn dispatch(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: LensBlurFrame<'_>,
    ) -> Result<()> {
        let LensBlurFrame {
            rgba,
            frame_size: [frame_w, frame_h],
            depth_size: [depth_w, depth_h],
            depth_values,
            uniform,
        } = frame;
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
            layout: &self.layout,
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
        compute::dispatch(
            &mut encoder, &self.pipeline, &bg, Some("LensBlur"),
            compute::groups_8x8([frame_w, frame_h]),
        );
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
            rgba[dst_off..dst_off + row_bytes]
                .copy_from_slice(&mapped[src_off..src_off + row_bytes]);
        }
        drop(mapped);
        readback.unmap();
        Ok(())
    }
}
