use pm_gpu_engine::GpuContext;
use std::{fs, path::Path};
pub fn texture(
    device: &wgpu::Device,
    w: u32,
    h: u32,
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("correction QA"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_SRC
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}
pub fn upload(ctx: &GpuContext, t: &wgpu::Texture, bytes: &[u8], bpp: u32) {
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
pub fn read(ctx: &GpuContext, mut encoder: wgpu::CommandEncoder, t: &wgpu::Texture) -> Vec<u8> {
    let bpp = match t.format() {
        wgpu::TextureFormat::Rgba32Float => 16,
        wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rg32Float => 8,
        _ => 4,
    };
    let stride = (t.width() * bpp).div_ceil(256) * 256;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("correction staging"),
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
    let data = slice.get_mapped_range();
    let bytes = data
        .chunks_exact(stride as usize)
        .flat_map(|row| row[..(t.width() * bpp) as usize].iter().copied())
        .collect();
    drop(data);
    buffer.unmap();
    bytes
}
pub fn floats(data: &[u8], format: wgpu::TextureFormat) -> Vec<f32> {
    if format == wgpu::TextureFormat::Rgba32Float {
        data.chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    } else {
        data.chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes(b.try_into().unwrap())).to_f32())
            .collect()
    }
}
pub fn encode(v: f32) -> u8 {
    let x = v.max(0.);
    let e = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    };
    (e.clamp(0., 1.) * 255.).round_ties_even() as u8
}
pub fn decode(v: u8) -> f32 {
    let x = f32::from(v) / 255.;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
pub fn encoded(data: &[u8], format: wgpu::TextureFormat) -> Vec<u8> {
    floats(data, format)
        .chunks_exact(4)
        .flat_map(|p| p[..3].iter().map(|v| encode(*v)))
        .collect()
}
pub fn rgb(data: &[u8]) -> Vec<u8> {
    data.chunks_exact(4)
        .flat_map(|p| p[..3].iter().copied())
        .collect()
}
pub fn rgba(data: &[u8]) -> Vec<u8> {
    data.chunks_exact(3)
        .flat_map(|p| [p[0], p[1], p[2], 0])
        .collect()
}
pub fn metrics(actual: &[u8], expected: &[u8]) -> (u8, f64) {
    assert_eq!(actual.len(), expected.len());
    let mut max = 0;
    let mut square = 0u64;
    for (a, b) in actual.iter().zip(expected) {
        let d = a.abs_diff(*b);
        max = max.max(d);
        square += u64::from(d) * u64::from(d);
    }
    (
        max,
        if square == 0 {
            f64::INFINITY
        } else {
            10. * (255f64.powi(2) / (square as f64 / actual.len() as f64)).log10()
        },
    )
}
pub fn sha(path: &Path) -> String {
    let r = std::process::Command::new("sha256sum")
        .arg(path)
        .output()
        .unwrap();
    assert!(r.status.success());
    String::from_utf8(r.stdout)
        .unwrap()
        .split_whitespace()
        .next()
        .unwrap()
        .into()
}
pub fn checked(dir: &Path, name: &str, manifest: &str) -> Vec<u8> {
    let p = dir.join(name);
    assert!(
        manifest.contains(&sha(&p)),
        "fixture/provider hash mismatch: {}",
        p.display()
    );
    fs::read(p).unwrap()
}
pub fn ppm(path: &Path, rgb: &[u8], w: u32, h: u32) {
    let mut bytes = format!("P6\n{w} {h}\n255\n").into_bytes();
    bytes.extend(rgb);
    fs::write(path, bytes).unwrap();
}
