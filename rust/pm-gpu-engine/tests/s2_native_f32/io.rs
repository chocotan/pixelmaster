use pm_gpu_engine::GpuContext;
use std::{fs, path::Path};
pub fn texture(ctx: &GpuContext, w: u32, h: u32, layers: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("S2 native F32 QA"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
        format, usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}
pub fn upload(ctx: &GpuContext, tex: &wgpu::Texture, values: &[f32]) {
    let bytes = if tex.format() == wgpu::TextureFormat::Rgba16Float {
        values.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect::<Vec<_>>()
    } else { bytemuck::cast_slice(values).to_vec() };
    ctx.queue.write_texture(tex.as_image_copy(), &bytes, wgpu::TexelCopyBufferLayout {
        offset: 0, bytes_per_row: Some(tex.width() * if tex.format() == wgpu::TextureFormat::Rgba16Float { 8 } else { 16 }),
        rows_per_image: Some(tex.height()),
    }, tex.size());
}
pub fn read(ctx: &GpuContext, tex: &wgpu::Texture) -> Vec<f32> {
    let pixel = if tex.format() == wgpu::TextureFormat::Rgba16Float { 8 } else { 16 };
    let row = tex.width() * pixel;
    let stride = row.div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("S2 F32 readback"), size: u64::from(stride) * u64::from(tex.height()),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false,
    });
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(tex.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buffer,
        layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: None },
    }, tex.size());
    ctx.queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range();
    let bytes: Vec<u8> = mapped.chunks_exact(stride as usize).flat_map(|r| r[..row as usize].iter().copied()).collect();
    let values = if pixel == 8 {
        bytes.chunks_exact(2).map(|v| half::f16::from_le_bytes(v.try_into().unwrap()).to_f32()).collect()
    } else { bytes.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect() };
    drop(mapped); buffer.unmap(); ctx.check().unwrap(); values
}
pub fn write_f32(path: impl AsRef<Path>, values: &[f32]) { fs::write(path, bytemuck::cast_slice(values)).unwrap(); }
pub fn load_f32(path: impl AsRef<Path>) -> Vec<f32> {
    let bytes = fs::read(path).unwrap();
    assert_eq!(bytes.len() % 4, 0);
    bytes.chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap())).collect()
}
