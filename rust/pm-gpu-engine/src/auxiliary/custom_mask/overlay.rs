use super::uniforms::OverlayParams;
use super::{
    pipeline::{buffer, entry, pipeline},
    PreparedMask,
};
use crate::aux::local_controls::PackedMask;
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

/// Input affine is source pixels per output pixel, including translation.
/// Native bridge scales the *entire row* into proxy-bank pixel units.
pub fn overlay_affine(prepared: &PreparedMask) -> [f32; 6] {
    let r = prepared.request();
    let m = prepared.metadata();
    let original = r.diagnostic_transform.as_ref().map_or(
        [
            r.source_width as f32 / m.width as f32,
            0.0,
            0.0,
            0.0,
            r.source_height as f32 / m.height as f32,
            0.0,
        ],
        |t| t.source_from_output,
    );
    std::array::from_fn(|i| {
        original[i]
            * if i < 3 {
                m.width as f32
            } else {
                m.height as f32
            }
            / if i < 3 {
                r.source_width as f32
            } else {
                r.source_height as f32
            }
    })
}
pub(super) fn validate(prepared: &PreparedMask, output: Option<&wgpu::Texture>) -> Result<()> {
    let descriptor = prepared.request().overlay_descriptor()?;
    ensure!(
        descriptor.is_some() == output.is_some(),
        "diagnostic overlay output presence mismatch"
    );
    if let (Some(d), Some(t)) = (descriptor, output) {
        let affine = overlay_affine(prepared);
        for row in affine.chunks_exact(3) {
            for x in [0.5, d.width as f32 - 0.5] {
                for y in [0.5, d.height as f32 - 0.5] {
                    let coordinate = row[0] * x + row[1] * y + row[2] - 0.5;
                    ensure!(
                        coordinate.is_finite() && coordinate.abs() < i32::MAX as f32,
                        "overlay affine exceeds finite native signed sampling domain"
                    );
                }
            }
        }
        ensure!(
            t.width() == d.width
                && t.height() == d.height
                && t.depth_or_array_layers() == 1
                && t.dimension() == wgpu::TextureDimension::D2
                && t.format() == wgpu::TextureFormat::Rgba8Unorm
                && t.sample_count() == 1
                && t.mip_level_count() == 1
                && t.usage().contains(wgpu::TextureUsages::STORAGE_BINDING),
            "overlay requires exact RGBA8Unorm STORAGE_BINDING output"
        );
    }
    Ok(())
}
pub(super) struct OverlayPass {
    layout: wgpu::BindGroupLayout,
    pipeline: wgpu::ComputePipeline,
}
impl OverlayPass {
    pub fn new_cached(device: &wgpu::Device, cache: Option<&wgpu::PipelineCache>) -> Self {
        let image = wgpu::BindGroupLayoutEntry {
            binding: 2,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format: wgpu::TextureFormat::Rgba8Unorm,
                view_dimension: wgpu::TextureViewDimension::D2,
            },
            count: None,
        };
        let (layout, pipeline) = pipeline(
            device,
            cache,
            &[buffer(0, false, true, 4), buffer(1, true, true, 48), image],
            super::shader_sources()[1],
            "custom mask crop diagnostic overlay",
        );
        Self { layout, pipeline }
    }
    pub fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        prepared: &PreparedMask,
        bank: PackedMask<'_>,
        output: &wgpu::Texture,
    ) {
        let a = overlay_affine(prepared);
        let params = OverlayParams {
            extent_slot: [
                bank.metadata.width,
                bank.metadata.height,
                prepared
                    .request()
                    .diagnostic_slot
                    .expect("validated diagnostic slot") as u32,
                (bank.metadata.channels / 4).max(1),
            ],
            affine_x: [a[0], a[1], a[2], 0.0],
            affine_y: [a[3], a[4], a[5], 0.0],
        };
        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("custom overlay affine"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let view = output.create_view(&Default::default());
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("custom overlay inputs"),
            layout: &self.layout,
            entries: &[
                super::raster::mask_entry(0, bank.buffer, bank.byte_len),
                entry(1, &uniform),
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("custom overlay"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(output.width().div_ceil(8), output.height().div_ceil(8), 1);
    }
}
