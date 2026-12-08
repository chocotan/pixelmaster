use super::*;
use crate::{texture_pool::{TextureKey, TexturePool, DEFAULT_TEXTURE_BUDGET}, GpuContext};
use std::{fs, io::Write};
use wgpu::TextureFormat as F;

#[test]
fn native_layouts_cover_four_eight_and_sixteen_byte_pixels() {
    for (format, bpp) in [(F::Rgba8Unorm, 4), (F::Rgba8Uint, 4), (F::R32Float, 4),
        (F::Rg32Float, 8), (F::Rgba16Float, 8), (F::Rgba32Float, 16)] {
        for (width, height) in [(1, 1), (3, 7), (17, 3), (33, 5), (64, 2), (65, 3), (257, 11)] {
            let layout = Layout::new(width, height, format).unwrap();
            assert_eq!(layout.row, (width * bpp) as usize);
            assert_eq!(layout.padded, (width * bpp).div_ceil(256) * 256);
            assert_eq!(layout.size, u64::from(layout.padded) * u64::from(height));
            assert_eq!(layout.output, (width * height * bpp) as usize);
            assert_eq!(bytes_for_extent_for_format(width, height, format).unwrap(), layout.size);
            assert_eq!(StagingRing::default().projected_bytes_for_format(width, height, format).unwrap(), layout.size);
            if bpp == 4 {
                assert_eq!(padded_bytes_per_row(width).unwrap(), layout.padded);
                assert_eq!(bytes_for_extent(width, height).unwrap(), layout.size);
                assert_eq!(StagingRing::default().projected_bytes(width, height).unwrap(), layout.size);
            }
        }
    }
    for format in [F::Rgba8UnormSrgb, F::Bgra8Unorm, F::Bgra8UnormSrgb] {
        assert_eq!(Layout::new(65, 3, format).unwrap().size, 1536);
    }
}

#[test]
fn malformed_formats_extents_and_host_overflows_are_rejected() {
    for format in [F::Rgba8Unorm, F::Rgba16Float, F::Rgba32Float] {
        for (width, height) in [(0, 1), (1, 0), (u32::MAX, 1)] {
            assert!(bytes_for_extent_for_format(width, height, format).is_err());
            assert!(StagingRing::default().projected_bytes_for_format(width, height, format).is_err());
        }
        let bpp = pixel_bytes(format).unwrap();
        // The raw row fits u32, but its 256-byte alignment does not.
        assert!(padded_bytes_per_row_for_format(u32::MAX / bpp, format).is_err());
    }
    assert!(Layout::new(268_435_440, u32::MAX, F::Rgba32Float).is_err());
    for format in [F::R8Unorm, F::Rgba16Unorm, F::Depth32Float, F::Depth24Plus,
        F::Stencil8, F::NV12, F::Bc1RgbaUnorm, F::Etc2Rgb8Unorm] {
        assert!(pixel_bytes(format).is_err(), "{format:?}");
        assert!(bytes_for_extent_for_format(1, 1, format).is_err());
    }
}

#[test]
fn full_last_row_and_one_byte_budget_shortfall_are_counted_before_allocation() {
    for format in [F::Rgba8Unorm, F::R32Float, F::Rgba16Float, F::Rgba32Float] {
        let ring = StagingRing::default();
        let required = ring.projected_bytes_for_format(17, 3, format).unwrap();
        let mut short = TexturePool::new(required - 1);
        assert!(short.reserve_staging(required).is_err());
        assert_eq!(short.allocated_bytes(), 0);
        assert_eq!(ring.allocated_bytes(), 0);
        let mut exact = TexturePool::new(required);
        exact.reserve_staging(required).unwrap();
        assert_eq!(exact.allocated_bytes(), required);
        exact.reserve_staging(0).unwrap();
        assert_eq!(exact.allocated_bytes(), 0);
    }
}

fn known_input(width: u32, height: u32, format: F) -> Vec<u8> {
    (0..width * height).flat_map(|i| {
        match format {
            F::Rgba8Unorm | F::Rgba8Uint => vec![i as u8, (i * 37 + 9) as u8, 253, (i * 17) as u8],
            F::Rgba16Float => [0x4401u16, 0x3c01, 0x8000, 0x3555]
                .into_iter().flat_map(u16::to_le_bytes).collect(),
            _ => {
                let channels = if format == F::R32Float { 1 } else if format == F::Rg32Float { 2 } else { 4 };
                [4.000_123f32 + (i % 17) as f32 / 1024.0, 1.234_567, -0.125, 0.123_456_79]
                    [..channels].iter().flat_map(|v| v.to_le_bytes()).collect()
            }
        }
    }).collect()
}

fn upload(ctx: &GpuContext, texture: &wgpu::Texture, input: &[u8]) {
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        input,
        wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(texture.width() * pixel_bytes(texture.format()).unwrap()), rows_per_image: Some(texture.height()) },
        texture.size(),
    );
}

fn record(name: &str, texture: &wgpu::Texture, input: &[u8], actual: &[u8], total: u64) {
    let Ok(dir) = std::env::var("PM_HDR_READBACK_OUTPUT") else { return; };
    let dir = std::path::Path::new(&dir);
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join(format!("{name}.input.bin")), input).unwrap();
    fs::write(dir.join(format!("{name}.gpu.bin")), actual).unwrap();
    let l = Layout::new(texture.width(), texture.height(), texture.format()).unwrap();
    let mut rows = fs::OpenOptions::new().append(true).create(true).open(dir.join("cases.tsv")).unwrap();
    writeln!(rows, "{name}\t{:?}\t{}\t{}\t{}\t{}\t{}\t{}\t{total}", texture.format(), texture.width(), texture.height(), l.row, l.padded, l.size, actual.len()).unwrap();
}

fn read(ctx: &GpuContext, ring: &mut StagingRing, pool: &mut TexturePool, texture: &wgpu::Texture, legacy: bool) -> Vec<u8> {
    let projected = if legacy { ring.projected_bytes(texture.width(), texture.height()) } else {
        ring.projected_bytes_for_format(texture.width(), texture.height(), texture.format())
    }.unwrap();
    pool.reserve_staging(projected).unwrap();
    let encoder = ctx.device.create_command_encoder(&Default::default());
    let actual = if legacy {
        ring.read_rgba(&ctx.device, &ctx.queue, encoder, texture, texture.width(), texture.height())
    } else {
        ring.read_texture(&ctx.device, &ctx.queue, encoder, texture, texture.width(), texture.height())
    }.unwrap();
    assert_eq!(ring.allocated_bytes(), projected);
    pool.reserve_staging(ring.allocated_bytes()).unwrap();
    ctx.check().unwrap();
    actual
}

#[test]
#[ignore = "requires explicitly selected GPU; uploads small known native texels without rendering"]
fn gpu_native_bytes_are_exact_for_hdr_alpha_odd_rows_and_format_switches() {
    let ctx = GpuContext::new().unwrap();
    eprintln!("HDR readback GPU: {:?}", ctx.identity);
    if let Ok(dir) = std::env::var("PM_HDR_READBACK_OUTPUT") {
        fs::create_dir_all(&dir).unwrap();
        fs::write(std::path::Path::new(&dir).join("gpu-identity.txt"), format!("{:?}", ctx.identity)).unwrap();
    }
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let mut ring = StagingRing::default();
    for (width, height) in [(1, 1), (1, 7), (3, 5), (17, 3), (33, 5), (65, 3), (257, 2)] {
        for format in [F::Rgba8Unorm, F::Rgba32Float, F::R32Float, F::Rgba16Float, F::Rg32Float, F::Rgba8Uint] {
            let texture = pool.acquire(&ctx.device, TextureKey { width, height, format }).unwrap();
            let input = known_input(width, height, format);
            upload(&ctx, &texture.texture, &input);
            let actual = read(&ctx, &mut ring, &mut pool, &texture.texture, false);
            assert_eq!(actual, input, "{format:?} {width}x{height}");
            assert_eq!(pool.allocated_bytes(), ring.allocated_bytes() + input.len() as u64);
            if format == F::Rgba32Float {
                let first: Vec<_> = actual[..16].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                assert!(first[0] > 1.0 && first[1] > 1.0);
                assert_ne!(half::f16::from_f32(first[3]).to_f32(), first[3]);
            }
            record(&format!("{format:?}-{width}x{height}"), &texture.texture, &input, &actual, pool.allocated_bytes());
            pool.discard(texture);
        }
    }
    ring.trim();
    pool.reserve_staging(0).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
    ctx.check().unwrap();
}

#[test]
#[ignore = "requires explicitly selected GPU; checks both physical slots and exact owner budgets"]
fn gpu_ring_reuse_growth_and_four_byte_calls_keep_the_original_contract() {
    let ctx = GpuContext::new().unwrap();
    let mut ring = StagingRing::default();
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    for (index, format) in [F::Rgba8Unorm, F::Rgba8Uint, F::Rgba8Unorm, F::Rgba32Float,
        F::Rgba16Float, F::R32Float, F::Rgba8Unorm].into_iter().enumerate() {
        let texture = pool.acquire(&ctx.device, TextureKey { width: 65, height: 3, format }).unwrap();
        let input = known_input(65, 3, format);
        upload(&ctx, &texture.texture, &input);
        let legacy = pixel_bytes(format).unwrap() == 4;
        let target = ring.next;
        let old_capacity = ring.slots[target].as_ref().map_or(0, |s| s.capacity);
        let required = bytes_for_extent_for_format(65, 3, format).unwrap();
        // Holding a handle is safe on reuse: it does not retain an extra replaced buffer.
        let old_buffer = ring.slots[target].as_ref().filter(|s| s.capacity >= required).map(|s| s.buffer.clone());
        let actual = read(&ctx, &mut ring, &mut pool, &texture.texture, legacy);
        assert_eq!(actual, input);
        assert_eq!(ring.next, (target + 1) % 2);
        assert_eq!(ring.slots[target].as_ref().unwrap().capacity, old_capacity.max(required));
        assert_eq!(ring.slots[target].as_ref().unwrap().buffer.size(), old_capacity.max(required));
        if let Some(previous) = old_buffer { assert_eq!(previous, ring.slots[target].as_ref().unwrap().buffer); }
        let expected = match index { 0 => 1536, 1 | 2 => 3072, 3 => 5376, _ => 6144 };
        assert_eq!(ring.allocated_bytes(), expected, "sequence {index}");
        record(&format!("ring-{index}-{format:?}"), &texture.texture, &input, &actual, pool.allocated_bytes());
        pool.discard(texture);
    }
    ring.trim();
    pool.reserve_staging(0).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);

    for format in [F::Rgba8Unorm, F::R32Float, F::Rgba16Float, F::Rgba32Float] {
        let bytes = 17 * 3 * u64::from(pixel_bytes(format).unwrap());
        let required = bytes_for_extent_for_format(17, 3, format).unwrap();
        let mut short = TexturePool::new(bytes + required - 1);
        let texture = short.acquire(&ctx.device, TextureKey { width: 17, height: 3, format }).unwrap();
        assert!(short.reserve_staging(ring.projected_bytes_for_format(17, 3, format).unwrap()).is_err());
        assert_eq!(ring.allocated_bytes(), 0);
        assert_eq!(short.allocated_bytes(), bytes);
        short.discard(texture);
        assert_eq!(short.allocated_bytes(), 0);
        let mut exact = TexturePool::new(bytes + required);
        let texture = exact.acquire(&ctx.device, TextureKey { width: 17, height: 3, format }).unwrap();
        let input = known_input(17, 3, format);
        upload(&ctx, &texture.texture, &input);
        assert_eq!(read(&ctx, &mut ring, &mut exact, &texture.texture, false), input);
        assert_eq!(exact.allocated_bytes(), bytes + required);
        exact.discard(texture);
        ring.trim();
        exact.reserve_staging(0).unwrap();
        assert_eq!(exact.allocated_bytes(), 0);
    }
    ctx.check().unwrap();
}

#[test]
#[ignore = "requires explicitly selected GPU; malformed reads must not submit or allocate"]
fn gpu_malformed_reads_do_not_change_slots_or_poison_the_context() {
    let ctx = GpuContext::new().unwrap();
    let mut pool = TexturePool::new(DEFAULT_TEXTURE_BUDGET);
    let mut ring = StagingRing::default();
    for format in [F::Rgba8Unorm, F::Rgba16Float, F::Rgba32Float] {
        let texture = pool.acquire(&ctx.device, TextureKey { width: 3, height: 2, format }).unwrap();
        for (width, height) in [(0, 1), (1, 0), (4, 2), (3, 3), (u32::MAX, 1)] {
            let encoder = ctx.device.create_command_encoder(&Default::default());
            assert!(ring.read_texture(&ctx.device, &ctx.queue, encoder, &texture.texture, width, height).is_err());
            assert_eq!((ring.next, ring.allocated_bytes()), (0, 0));
            ctx.check().unwrap();
        }
        if pixel_bytes(format).unwrap() != 4 {
            let encoder = ctx.device.create_command_encoder(&Default::default());
            assert!(ring.read_rgba(&ctx.device, &ctx.queue, encoder, &texture.texture, 3, 2).is_err());
            assert_eq!((ring.next, ring.allocated_bytes()), (0, 0));
        }
        pool.discard(texture);
    }
    for (format, usage, dimension, samples) in [
        (F::Rgba8Unorm, wgpu::TextureUsages::COPY_DST, wgpu::TextureDimension::D2, 1),
        (F::Rgba8Unorm, wgpu::TextureUsages::RENDER_ATTACHMENT, wgpu::TextureDimension::D2, 4),
        (F::R32Float, wgpu::TextureUsages::COPY_SRC, wgpu::TextureDimension::D1, 1),
        (F::Depth32Float, wgpu::TextureUsages::COPY_SRC, wgpu::TextureDimension::D2, 1),
    ] {
        let owner = pool.reserve_external(4 * samples as u64).unwrap();
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("accounted malformed readback probe"), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: samples, dimension, format, usage, view_formats: &[],
        });
        let encoder = ctx.device.create_command_encoder(&Default::default());
        assert!(ring.read_texture(&ctx.device, &ctx.queue, encoder, &texture, 1, 1).is_err());
        assert_eq!((ring.next, ring.allocated_bytes()), (0, 0));
        texture.destroy();
        drop(texture);
        drop(owner);
        ctx.check().unwrap();
    }
    assert_eq!(pool.allocated_bytes(), 0);
}
