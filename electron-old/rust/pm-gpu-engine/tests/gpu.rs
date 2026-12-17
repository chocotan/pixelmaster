use half::f16;
use pm_gpu_engine::{
    texture_pool::{TextureKey, TexturePool},
    GpuContext, SourceEncoding, WgpuRenderEngine,
};

fn fixture(width: u32, height: u32) -> Vec<u8> {
    (0..width * height)
        .flat_map(|i| {
            let value = ((i * 37 + i / width * 11) % 1024) as f32 / 1023.0;
            [
                value,
                value * 0.5,
                if i % 13 == 0 { 4.0 } else { 1.0 - value },
                (i % 5) as f32 / 4.0,
            ]
            .into_iter()
            .flat_map(|v| f16::from_f32(v).to_le_bytes())
        })
        .collect()
}

fn linear(v: f32) -> f32 {
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

fn reference(
    bytes: &[u8],
    mut w: u32,
    mut h: u32,
    ow: u32,
    oh: u32,
    encoding: SourceEncoding,
) -> (Vec<u8>, u32) {
    let mut pixels: Vec<[f32; 4]> = bytes
        .chunks_exact(8)
        .map(|pixel| {
            std::array::from_fn(|c| {
                let value = f16::from_le_bytes([pixel[c * 2], pixel[c * 2 + 1]]).to_f32();
                let value = if value.is_finite() { value } else { 0.0 };
                if c == 3 {
                    value.clamp(0.0, 1.0)
                } else if encoding == SourceEncoding::GammaSrgb {
                    linear(value.max(0.0))
                } else {
                    value.max(0.0)
                }
            })
        })
        .collect();
    let mut mip = 0;
    while w > ow * 2 || h > oh * 2 {
        let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
        let get = |x: u32, y: u32, c: usize| pixels[(y.min(h - 1) * w + x.min(w - 1)) as usize][c];
        let mut reduced = Vec::new();
        for y in 0..nh {
            for x in 0..nw {
                reduced.push(std::array::from_fn(|c| {
                    (get(x * 2, y * 2, c)
                        + get(x * 2 + 1, y * 2, c)
                        + get(x * 2, y * 2 + 1, c)
                        + get(x * 2 + 1, y * 2 + 1, c))
                        * 0.25
                }));
            }
        }
        pixels = reduced;
        w = nw;
        h = nh;
        mip += 1;
    }
    let get = |x: i32, y: i32, c: usize| {
        pixels[(y.clamp(0, h as i32 - 1) as u32 * w + x.clamp(0, w as i32 - 1) as u32) as usize][c]
    };
    let mut output = Vec::new();
    for y in 0..oh {
        for x in 0..ow {
            let fx = (x as f32 + 0.5) * w as f32 / ow as f32 - 0.5;
            let fy = (y as f32 + 0.5) * h as f32 / oh as f32 - 0.5;
            let (ix, iy) = (fx.floor() as i32, fy.floor() as i32);
            let (tx, ty) = (fx - fx.floor(), fy - fy.floor());
            for c in 0..3 {
                let top = get(ix, iy, c) * (1.0 - tx) + get(ix + 1, iy, c) * tx;
                let bottom = get(ix, iy + 1, c) * (1.0 - tx) + get(ix + 1, iy + 1, c) * tx;
                let value = top * (1.0 - ty) + bottom * ty;
                let value = if value.is_finite() && value <= 65504.0 {
                    value.max(0.0)
                } else {
                    0.0
                };
                let gamma = if value <= 0.0031308 {
                    value * 12.92
                } else {
                    1.055 * value.powf(1.0 / 2.4) - 0.055
                };
                output.push((gamma.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
            output.push(255);
        }
    }
    (output, mip)
}

#[test]
#[ignore = "requires an explicitly selected GPU; run with PM_GPU_INDEX=N --ignored"]
fn gpu_matches_cpu_for_gamma_linear_mips_odd_widths_and_edges() {
    let engine = WgpuRenderEngine::new().unwrap();
    eprintln!("GPU: {:?}", engine.backend_identity());
    assert!(engine.render_preview_rgba(1, 1).is_err());
    assert!(engine.render_preview_rgba(0, 1).is_err());
    assert!(engine.render_preview_rgba(4097, 1).is_err());
    for encoding in [SourceEncoding::GammaSrgb, SourceEncoding::LinearSrgb] {
        for (w, h) in [
            (1, 1),
            (1, 7),
            (63, 5),
            (64, 6),
            (65, 7),
            (131, 7),
            (257, 11),
        ] {
            let bytes = fixture(w, h);
            engine.load_source(w, h, &bytes, encoding).unwrap();
            assert_eq!(engine.source_size(), Some((w, h)));
            let identity = engine.source_identity();
            assert!(engine.load_source(1, 1, &[0; 7], encoding).is_err());
            assert_eq!(engine.source_identity(), identity);
            for (ow, oh) in [(w, h), (w * 2 + 1, h + 2), ((w / 3).max(1), (h / 2).max(1))] {
                let frame = engine.render_preview_rgba(ow, oh).unwrap();
                let (expected, mip) = reference(&bytes, w, h, ow, oh, encoding);
                assert_eq!(frame.mip, mip);
                assert_eq!(frame.rgba.len(), expected.len());
                let max = frame
                    .rgba
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| a.abs_diff(*b))
                    .max()
                    .unwrap();
                let mse = frame
                    .rgba
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
                    .sum::<f64>()
                    / expected.len() as f64;
                let psnr = if mse == 0.0 {
                    f64::INFINITY
                } else {
                    10.0 * (255.0f64.powi(2) / mse).log10()
                };
                assert!(
                    max <= 1 && psnr >= 65.0,
                    "{encoding:?} {w}x{h}->{ow}x{oh}, mip {mip}, max {max}, PSNR {psnr}"
                );
            }
            engine.trim_vram(true).unwrap();
            let frame = engine.render_preview_rgba(w, h).unwrap();
            assert_eq!(frame.rgba.len(), w as usize * h as usize * 4);
        }
    }
    let exceptional: Vec<u8> = [f32::NAN, f32::INFINITY, -1.0, 0.0, 65504.0, 0.5, 1.0, 2.0]
        .iter()
        .flat_map(|v| f16::from_f32(*v).to_le_bytes())
        .collect();
    engine
        .load_source(2, 1, &exceptional, SourceEncoding::GammaSrgb)
        .unwrap();
    let frame = engine.render_preview_rgba(2, 1).unwrap();
    // Bare Halide SourcePreview rounds the gamma 0.5 round trip down to 127.
    assert_eq!(frame.rgba, vec![0, 0, 0, 255, 0, 127, 255, 255]);
}

#[test]
#[ignore = "requires a GPU; verifies texture-array budget and reuse isolation"]
fn gpu_texture_arrays_account_every_layer_and_never_reuse_a_different_shape() {
    let context = GpuContext::new().unwrap();
    let mut pool = TexturePool::new(512);
    let key = TextureKey {
        width: 4,
        height: 4,
        format: wgpu::TextureFormat::Rgba16Float,
    };
    let array = pool.acquire_array(&context.device, key, 3).unwrap();
    assert_eq!(array.texture.depth_or_array_layers(), 3);
    assert_eq!(pool.allocated_bytes(), 384);
    pool.recycle(array);
    let flat = pool.acquire(&context.device, key).unwrap();
    assert_eq!(flat.texture.depth_or_array_layers(), 1);
    assert_eq!(pool.allocation_count(), 2);
    assert_eq!(pool.allocated_bytes(), 512);
    assert!(pool.acquire_array(&context.device, key, 4).is_err());
    assert_eq!(pool.allocated_bytes(), 128);
    assert!(pool.acquire_array(&context.device, key, 0).is_err());
    pool.discard(flat);
    assert_eq!(pool.allocated_bytes(), 0);
}

#[test]
#[ignore = "requires a GPU; allocations are limited to 512 bytes"]
fn gpu_pool_reuses_trims_and_rejects_over_budget_without_leaking() {
    let context = GpuContext::new().unwrap();
    let mut pool = TexturePool::new(256);
    let key = TextureKey {
        width: 4,
        height: 4,
        format: wgpu::TextureFormat::Rgba16Float,
    };
    let first = pool.acquire(&context.device, key).unwrap();
    pool.recycle(first);
    let reused = pool.acquire(&context.device, key).unwrap();
    assert_eq!(pool.allocation_count(), 1);
    assert_eq!(pool.reuse_count(), 1);
    assert!(pool
        .acquire(
            &context.device,
            TextureKey {
                width: 8,
                height: 8,
                ..key
            }
        )
        .is_err());
    assert_eq!(pool.allocated_bytes(), 128);
    pool.reserve_staging(128).unwrap();
    assert!(pool.reserve_staging(129).is_err());
    assert_eq!(pool.allocated_bytes(), 256);
    pool.recycle(reused);
    pool.trim(true);
    assert_eq!(pool.allocated_bytes(), 128);
    pool.reserve_staging(0).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
    assert!(pool
        .acquire(
            &context.device,
            TextureKey {
                width: u32::MAX,
                height: u32::MAX,
                ..key
            }
        )
        .is_err());
    assert_eq!(pool.allocated_bytes(), 0);
}
