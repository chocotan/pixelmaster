//! Shared GPU fixture IO, independent of the portrait algorithms.
use pm_gpu_engine::GpuContext;
use std::{fs, path::Path};
pub(super) fn texture(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("portrait S3 parity"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    })
}
pub(super) fn upload(ctx: &GpuContext, t: &wgpu::Texture, bytes: &[u8], bpp: u32) {
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: t,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(t.width() * bpp),
            rows_per_image: Some(t.height()),
        },
        t.size(),
    );
}
pub(super) fn read(
    ctx: &GpuContext,
    mut encoder: wgpu::CommandEncoder,
    t: &wgpu::Texture,
) -> Vec<u8> {
    let bpp = if t.format() == wgpu::TextureFormat::Rgba16Float {
        8
    } else {
        4
    };
    let stride = (t.width() * bpp).div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("portrait readback"),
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
        .flat_map(|row| row[..t.width() as usize * bpp as usize].iter().copied())
        .collect();
    drop(mapped);
    buffer.unmap();
    out
}
pub(super) fn encoded_rgb(bytes: &[u8]) -> Vec<u8> {
    bytes
        .chunks_exact(8)
        .flat_map(|pixel| {
            (0..3).map(move |c| {
                let x = half::f16::from_bits(u16::from_le_bytes(
                    pixel[c * 2..c * 2 + 2].try_into().unwrap(),
                ))
                .to_f32()
                .max(0.);
                let encoded = if x <= 0.0031308 {
                    x * 12.92
                } else {
                    1.055 * x.powf(1. / 2.4) - 0.055
                };
                (encoded.clamp(0., 1.) * 255. + 0.5).floor() as u8
            })
        })
        .collect()
}
pub(super) fn sha(path: &Path) -> String {
    let out = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .unwrap();
    assert!(out.status.success());
    String::from_utf8(out.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .into()
}
pub(super) fn ppm(path: &Path, rgb: &[u8], w: u32, h: u32) {
    let mut bytes = format!("P6\n{w} {h}\n255\n").into_bytes();
    bytes.extend_from_slice(rgb);
    fs::write(path, bytes).unwrap();
}
