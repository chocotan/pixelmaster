//! Fixture IO and transfer-only assertions. No CPU beauty implementation.
use pm_gpu_engine::GpuContext;
pub fn texture(d: &wgpu::Device, w: u32, h: u32, f: wgpu::TextureFormat) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some("S3 stream test"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: f,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}
pub fn bpp(format: wgpu::TextureFormat) -> u32 {
    match format {
        wgpu::TextureFormat::Rgba16Float => 8,
        wgpu::TextureFormat::Rgba32Float => 16,
        _ => 4,
    }
}
pub fn upload(ctx: &GpuContext, t: &wgpu::Texture, b: &[u8]) {
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: t,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        b,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(t.width() * bpp(t.format())),
            rows_per_image: Some(t.height()),
        },
        t.size(),
    );
}
pub fn read(ctx: &GpuContext, mut encoder: wgpu::CommandEncoder, t: &wgpu::Texture) -> Vec<u8> {
    let row = t.width() * bpp(t.format());
    let stride = row.div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("S3 stream test readback"),
        size: u64::from(stride) * u64::from(t.height()),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: t,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: Some(t.height()),
            },
        },
        t.size(),
    );
    ctx.queue.submit(Some(encoder.finish()));
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    ctx.device.poll(wgpu::Maintain::Wait);
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range();
    let out = mapped
        .chunks_exact(stride as usize)
        .flat_map(|r| r[..row as usize].iter().copied())
        .collect();
    drop(mapped);
    buffer.unmap();
    out
}
pub fn rgba(bytes: &[u8], format: wgpu::TextureFormat) -> Vec<[f32; 4]> {
    bytes
        .chunks_exact(bpp(format) as usize)
        .map(|p| {
            std::array::from_fn(|c| {
                if format == wgpu::TextureFormat::Rgba32Float {
                    f32::from_le_bytes(p[c * 4..c * 4 + 4].try_into().unwrap())
                } else {
                    half::f16::from_bits(u16::from_le_bytes(
                        p[c * 2..c * 2 + 2].try_into().unwrap(),
                    ))
                    .to_f32()
                }
            })
        })
        .collect()
}
