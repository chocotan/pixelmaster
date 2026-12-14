use super::{format_shader, RetouchColorSpace};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
struct ConvertParams {
    origin_xy: [u32; 2],
    linear_io: u32,
    pad: u32,
}
unsafe impl bytemuck::Zeroable for ConvertParams {}
unsafe impl bytemuck::Pod for ConvertParams {}

/// GPU compute pass converting between `Rgba8Unorm` host-transfer textures and float working textures (`Rgba16Float`/`Rgba32Float`).
pub struct RetouchRgba8Pass {
    u8_to_work: wgpu::ComputePipeline,
    work_to_u8: wgpu::ComputePipeline,
    work_format: wgpu::TextureFormat,
}

impl RetouchRgba8Pass {
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        Self::with_format_cached(device, wgpu::TextureFormat::Rgba16Float, None)
    }

    pub fn with_format_cached(
        device: &wgpu::Device,
        work_format: wgpu::TextureFormat,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        let src = format_shader(work_format)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("RetouchRgba8Pass"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        let u8_to_work = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("u8_to_work"),
            layout: None,
            module: &module,
            entry_point: Some("u8_to_work"),
            compilation_options: Default::default(),
            cache,
        });
        let work_to_u8 = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("work_to_u8"),
            layout: None,
            module: &module,
            entry_point: Some("work_to_u8"),
            compilation_options: Default::default(),
            cache,
        });
        if let Some(err) = pollster::block_on(device.pop_error_scope()) {
            anyhow::bail!("RetouchRgba8Pass validation failed: {err}");
        }
        Ok(Self {
            u8_to_work,
            work_to_u8,
            work_format,
        })
    }

    pub fn work_format(&self) -> wgpu::TextureFormat {
        self.work_format
    }

    pub fn encode_u8_to_work(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_u8: &wgpu::Texture,
        dst_work: &wgpu::Texture,
        color_space: RetouchColorSpace,
    ) -> Result<()> {
        let [w, h] = [src_u8.width(), src_u8.height()];
        ensure!(w > 0 && h > 0, "RetouchRgba8Pass empty u8_to_work extent");
        ensure!(
            src_u8.format() == wgpu::TextureFormat::Rgba8Unorm,
            "RetouchRgba8Pass u8_to_work src must be Rgba8Unorm"
        );
        ensure!(
            (dst_work.width(), dst_work.height(), dst_work.format()) == (w, h, self.work_format),
            "RetouchRgba8Pass u8_to_work dst extent/format mismatch"
        );
        ensure!(
            src_u8.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && dst_work.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "RetouchRgba8Pass u8_to_work texture usage mismatch"
        );
        let params = ConvertParams {
            origin_xy: [0, 0],
            linear_io: u32::from(color_space == RetouchColorSpace::LinearSrgb),
            pad: 0,
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("RetouchRgba8Params::u8_to_work"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let src_view = src_u8.create_view(&Default::default());
        let dst_view = dst_work.create_view(&Default::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RetouchRgba8Pass::u8_to_work::bind"),
            layout: &self.u8_to_work.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("RetouchRgba8Pass::u8_to_work"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.u8_to_work);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
        Ok(())
    }

    pub fn encode_work_to_u8(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src_work: &wgpu::Texture,
        dst_u8: &wgpu::Texture,
        origin_xy: [u32; 2],
        color_space: RetouchColorSpace,
    ) -> Result<()> {
        let [out_w, out_h] = [dst_u8.width(), dst_u8.height()];
        ensure!(out_w > 0 && out_h > 0, "RetouchRgba8Pass empty work_to_u8 extent");
        ensure!(
            src_work.format() == self.work_format,
            "RetouchRgba8Pass work_to_u8 src format mismatch"
        );
        ensure!(
            dst_u8.format() == wgpu::TextureFormat::Rgba8Unorm,
            "RetouchRgba8Pass work_to_u8 dst must be Rgba8Unorm"
        );
        ensure!(
            origin_xy[0].checked_add(out_w).is_some_and(|r| r <= src_work.width())
                && origin_xy[1].checked_add(out_h).is_some_and(|b| b <= src_work.height()),
            "RetouchRgba8Pass work_to_u8 crop exceeds source working extent"
        );
        ensure!(
            src_work.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING)
                && dst_u8.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "RetouchRgba8Pass work_to_u8 texture usage mismatch"
        );
        let params = ConvertParams {
            origin_xy,
            linear_io: u32::from(color_space == RetouchColorSpace::LinearSrgb),
            pad: 0,
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("RetouchRgba8Params::work_to_u8"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let src_view = src_work.create_view(&Default::default());
        let dst_view = dst_u8.create_view(&Default::default());
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("RetouchRgba8Pass::work_to_u8::bind"),
            layout: &self.work_to_u8.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::TextureView(&src_view),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: wgpu::BindingResource::TextureView(&dst_view),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("RetouchRgba8Pass::work_to_u8"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.work_to_u8);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(out_w.div_ceil(8), out_h.div_ceil(8), 1);
        Ok(())
    }
}
