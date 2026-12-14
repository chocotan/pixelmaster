//! Fixture IO and transfer-only assertions. No CPU beauty implementation.
use pm_gpu_engine::GpuContext;
use std::{fs, path::Path};
pub fn texture(d: &wgpu::Device, w: u32, h: u32, f: wgpu::TextureFormat) -> wgpu::Texture {
    d.create_texture(&wgpu::TextureDescriptor {
        label: Some("S3 unification test"),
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
        label: Some("unification test readback"),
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
pub fn encoded(rgba: &[[f32; 4]]) -> Vec<u8> {
    rgba.iter()
        .flat_map(|p| {
            p[..3].iter().map(|v| {
                let v = v.max(0.);
                let e = if v <= 0.0031308 {
                    v * 12.92
                } else {
                    1.055 * v.powf(1. / 2.4) - 0.055
                };
                (e.clamp(0., 1.) * 255. + 0.5).floor() as u8
            })
        })
        .collect()
}
pub fn decode(v: u8) -> f32 {
    let v = v as f32 / 255.;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}
pub fn sha(path: &Path) -> String {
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
pub fn ppm(path: &Path, rgb: &[u8], w: u32, h: u32) {
    let mut b = format!("P6\n{w} {h}\n255\n").into_bytes();
    b.extend(rgb);
    fs::write(path, b).unwrap();
}
pub fn metric(a: &[u8], b: &[u8]) -> (u8, f64) {
    assert_eq!(a.len(), b.len());
    let mut max = 0;
    let mut sum = 0u64;
    for (a, b) in a.iter().zip(b) {
        let d = a.abs_diff(*b);
        max = max.max(d);
        sum += u64::from(d) * u64::from(d);
    }
    (
        max,
        if sum == 0 {
            f64::INFINITY
        } else {
            10. * (255f64.powi(2) / (sum as f64 / a.len() as f64)).log10()
        },
    )
}
