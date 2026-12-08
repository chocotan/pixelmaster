use pm_gpu_engine::GpuContext;
pub fn texture(ctx: &GpuContext, w: u32, h: u32, layers: u32, format: wgpu::TextureFormat) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor { label: Some("native HDR QA"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: layers },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC, view_formats: &[] })
}
pub fn upload(ctx: &GpuContext, t: &wgpu::Texture, values: &[f32]) {
    let bpp = if t.format() == wgpu::TextureFormat::R32Float { 4 } else { 16 };
    assert_eq!(values.len() as u32 * 4, t.width()*t.height()*t.depth_or_array_layers()*bpp);
    ctx.queue.write_texture(wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, bytemuck::cast_slice(values),
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(t.width()*bpp), rows_per_image: Some(t.height()) }, t.size());
}
pub fn read(ctx: &GpuContext, t: &wgpu::Texture) -> Vec<f32> {
    let bpp = if t.format() == wgpu::TextureFormat::R32Float { 4 } else { 16 };
    let stride = (t.width()*bpp).div_ceil(256)*256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor { label: Some("native HDR QA readback"), size: u64::from(stride*t.height()), usage: wgpu::BufferUsages::MAP_READ|wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut e = ctx.device.create_command_encoder(&Default::default());
    e.copy_texture_to_buffer(wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, wgpu::TexelCopyBufferInfo { buffer: &buffer, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(stride), rows_per_image: Some(t.height()) } }, t.size());
    ctx.queue.submit([e.finish()]);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait); rx.recv().unwrap().unwrap();
    let data = buffer.slice(..).get_mapped_range();
    let values = data.chunks_exact(stride as usize).flat_map(|row| row[..(t.width()*bpp) as usize].chunks_exact(4).map(|v| f32::from_le_bytes(v.try_into().unwrap()))).collect();
    drop(data); buffer.unmap(); ctx.check().unwrap(); values
}
pub fn decode(v: f32) -> f32 { if v <= 0.04045 { v/12.92 } else { ((v+0.055)/1.055).powf(2.4) } }
