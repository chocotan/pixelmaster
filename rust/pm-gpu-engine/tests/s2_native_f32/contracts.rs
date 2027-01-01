use super::*;
use pm_gpu_engine::{texture_pool::{TextureKey, TexturePool}, uniforms::denoise::DenoiseParams};
use wgpu::TextureFormat::{Rgba16Float as F16, Rgba32Float as F32};
pub fn run(ctx: &GpuContext) {
    assert_eq!(std::mem::size_of::<DenoiseParams>(), 48);
    let input32 = io::texture(ctx, 9, 9, 1, F32);
    let input16 = io::texture(ctx, 9, 9, 1, F16);
    let guide = io::texture(ctx, 1, 1, 1, F32);
    let fields = io::texture(ctx, 1, 1, 1, F32);
    let out32 = io::texture(ctx, 1, 1, 1, F32);
    let out16 = io::texture(ctx, 1, 1, 1, F16);
    let local = io::texture(ctx, 1, 1, pm_gpu_engine::aux::local_controls::LOCAL_CONTROL_LAYERS, F32);
    let values = [2.0003, 0.25, 0.75, 0.12345679];
    let pixels = values.repeat(81);
    io::upload(ctx, &input32, &pixels); io::upload(ctx, &input16, &pixels);
    io::upload(ctx, &guide, &[0.25, 1., 0., 0.]);
    io::upload(ctx, &fields, &[0.5, 0.5, 0., 0.]);
    io::upload(ctx, &local, &[0.; 16]);
    let p = DenoiseParams { input_origin: [4, 4], ..Default::default() };
    let f32 = DenoiseDehazePass::new_f32(&ctx.device);
    let f16 = DenoiseDehazePass::new(&ctx.device);
    for input in [&input32, &input16] {
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        f32.encode_with_local(&ctx.device, &mut encoder, input, &guide, &fields, &out32, &p, Some(&local)).unwrap();
        f16.encode(&ctx.device, &mut encoder, input, &guide, &fields, &out16, &p).unwrap();
        ctx.queue.submit([encoder.finish()]);
        let a = io::read(ctx, &out32); let b = io::read(ctx, &out16);
        assert_eq!(a[3].to_bits(), if input.format() == F32 { values[3] } else { half::f16::from_f32(values[3]).to_f32() }.to_bits());
        assert!(a[0] > 1.0);
        for (x, y) in a.iter().zip(b) { assert_eq!(half::f16::from_f32(*x).to_f32(), y); }
        if input.format() == F32 { assert_ne!(a[0], half::f16::from_f32(a[0]).to_f32()); }
    }
    // Alpha bypasses RGB arithmetic, so half-way ties verify explicit round-to-nearest-even exactly.
    for alpha in [1.00048828125_f32, 1.00146484375_f32] {
        let mut ties = pixels.clone();
        for p in ties.chunks_exact_mut(4) { p[3] = alpha; }
        io::upload(ctx, &input32, &ties);
        let mut e = ctx.device.create_command_encoder(&Default::default());
        f32.encode(&ctx.device, &mut e, &input32, &guide, &fields, &out32, &p).unwrap();
        f16.encode(&ctx.device, &mut e, &input32, &guide, &fields, &out16, &p).unwrap();
        ctx.queue.submit([e.finish()]);
        assert_eq!(io::read(ctx, &out32)[3].to_bits(), alpha.to_bits());
        assert_eq!(io::read(ctx, &out16)[3], half::f16::from_f32(alpha).to_f32());
    }
    let mut e = ctx.device.create_command_encoder(&Default::default());
    assert!(f32.encode(&ctx.device, &mut e, &input32, &guide, &fields, &out16, &p).is_err());
    assert!(f16.encode(&ctx.device, &mut e, &input32, &guide, &fields, &out32, &p).is_err());
    for alias in [&guide, &fields] {
        assert!(f32.encode(&ctx.device, &mut e, &input32, &guide, &fields, alias, &p).unwrap_err().to_string().contains("alias"));
    }
    let alias_fields = io::texture(ctx, 9, 9, 1, F32);
    assert!(f32.encode(&ctx.device, &mut e, &input32, &guide, &alias_fields, &input32, &p).unwrap_err().to_string().contains("alias"));
    let bad = DenoiseParams { input_origin: [3, 4], ..p };
    assert!(f32.encode(&ctx.device, &mut e, &input32, &guide, &fields, &out32, &bad).is_err());
    let wrong_fields = io::texture(ctx, 1, 1, 1, F16);
    let wrong_input = io::texture(ctx, 9, 9, 1, wgpu::TextureFormat::Rgba8Unorm);
    assert!(f32.encode(&ctx.device, &mut e, &wrong_input, &guide, &fields, &out32, &p).is_err());
    assert!(f32.encode(&ctx.device, &mut e, &input32, &guide, &wrong_fields, &out32, &p).is_err());
    assert!(f32.encode(&ctx.device, &mut e, &input32, &wrong_fields, &fields, &out32, &p).is_err());
    let too_wide_local = io::texture(ctx, 513, 1, 3, F32);
    assert!(f32.encode_with_local(&ctx.device, &mut e, &input32, &guide, &fields, &out32, &p, Some(&too_wide_local)).is_err());
    let bad_local = io::texture(ctx, 1, 1, 2, F32);
    assert!(f32.encode_with_local(&ctx.device, &mut e, &input32, &guide, &fields, &out32, &p, Some(&bad_local)).is_err());
    let bad = DenoiseParams { dehaze: f32::NAN, ..p };
    assert!(f32.encode(&ctx.device, &mut e, &input32, &guide, &fields, &out32, &bad).is_err());
    let short_input = io::texture(ctx, 8, 9, 1, F32);
    assert!(f32.encode(&ctx.device, &mut e, &short_input, &guide, &fields, &out32, &p).is_err());
    let scratch = pm_gpu_engine::passes::s2_denoise_dehaze::guide_scratch_extents(1, 1).unwrap()
        .map(|(w, h)| io::texture(ctx, w, h, 1, F32));
    let aliased = pm_gpu_engine::passes::s2_denoise_dehaze::GuideScratch {
        horizontal_stats: &guide, coefficients: &scratch[1], horizontal_coefficients: &scratch[2],
    };
    assert!(f32.encode_guide(&ctx.device, &mut e, &guide, &out32, &aliased).unwrap_err().to_string().contains("alias"));
    ctx.queue.submit([e.finish()]); ctx.check().unwrap();
    // Caller must request 16 B/px; the existing pool rejects F32 at an F16-sized budget.
    let key = TextureKey { width: 17, height: 11, format: F32 };
    let bytes = 17 * 11 * 16;
    let mut pool = TexturePool::new(bytes - 1);
    assert!(pool.acquire(&ctx.device, key).is_err());
    let mut pool = TexturePool::new(bytes);
    let output = pool.acquire(&ctx.device, key).unwrap();
    assert_eq!(output.texture.format(), F32);
    assert_eq!(pool.allocated_bytes(), bytes);
}
