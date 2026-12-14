//! F32 diagnostics exercise the public production precision factory and node API.
use super::super::*;

pub fn render(
    context: &GpuContext,
    pass: &SkinTonePass,
    pool: &mut texture_pool::TexturePool,
    registry: &mut lut_registry::LutRegistry,
    params: &SkinToneParams,
    inputs: SkinToneInputs<'_>,
    input: &wgpu::Texture,
) -> wgpu::Texture {
    let output = context.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("S4 public F32 precision output"),
        size: input.size(),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let node = pass
        .prepare_for_format(
            context,
            pool,
            registry,
            params,
            inputs,
            wgpu::TextureFormat::Rgba32Float,
        )
        .unwrap();
    assert_eq!(node.output_format(), wgpu::TextureFormat::Rgba32Float);
    let mut encoder = context.device.create_command_encoder(&Default::default());
    node.encode(&context.device, &mut encoder, input, &output)
        .unwrap();
    context.queue.submit(Some(encoder.finish()));
    drop(node);
    output
}

pub fn read(context: &GpuContext, texture: &wgpu::Texture) -> Vec<u8> {
    let stride = (texture.width() * 16).div_ceil(256) * 256;
    let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(stride * texture.height()),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = context.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(texture.height()),
            },
        },
        texture.size(),
    );
    context.queue.submit(Some(encoder.finish()));
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    context.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range();
    let mut pixels = Vec::new();
    for row in mapped.chunks_exact(stride as usize) {
        pixels.extend_from_slice(&row[..texture.width() as usize * 16]);
    }
    drop(mapped);
    buffer.unmap();
    context.check().unwrap();
    pixels
}
pub fn save(context: &GpuContext, texture: &wgpu::Texture) {
    std::fs::write(
        root().join("ml/qa/wgpu-phase2/skin-tone/case-47.wgpu_math.f32"),
        read(context, texture),
    )
    .unwrap();
}
