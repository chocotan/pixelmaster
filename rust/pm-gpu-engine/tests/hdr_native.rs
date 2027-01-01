use pm_gpu_engine::{passes::{s5_tone_local::{hdr, TonePass, ToneAux}, s7_color_finish::{self, ColorPass}}, uniforms::{tone::ToneParams, color::{ColorParams, ColorSidecars}}, GpuContext};
#[path = "hdr_native/support.rs"] mod support;
#[path = "hdr_native/wb.rs"] mod wb;
use support::*;
fn validate(source: &str) {
    let module = naga::front::wgsl::parse_str(source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(&module).unwrap();
}
#[test]
fn actual_native_shader_compositions_validate() {
    // Measure the HDR additions separately. Both compositions reuse the
    // full SDR pipeline, including every local grading and lens operation.
    for (base, source) in [
        (include_str!("../src/shaders/s5_tone_local.wgsl"), hdr::native_hdr_shader_source()),
        (include_str!("../src/shaders/s7_color_finish.wgsl"), s7_color_finish::hdr::native_hdr_shader_source())
    ] {
        let shared: std::collections::HashSet<_> = base.lines().collect();
        let added = source.lines().filter(|line| !shared.contains(line)).count();
        assert!((1..350).contains(&added), "unexpected HDR-only source size: {added}");
        assert_eq!(source.matches("fn main(").count(), 1);
        assert!(source.contains("headroom_image"));
        validate(&source);
    }
    validate(include_str!("../src/shaders/s5_hdr_display.wgsl"));
    validate(include_str!("../src/shaders/s7_hdr_finish.wgsl"));
    validate(include_str!("../src/shaders/s5_tone_local.wgsl"));
    validate(include_str!("../src/shaders/s7_color_finish.wgsl"));
}
#[test]
#[ignore = "requires selected GPU"]
fn hdr_domain_headroom_alpha_and_factory_boundaries() {
    let ctx = GpuContext::new().unwrap();
    let tone = TonePass::new_native_hdr(&ctx.device);
    let color = ColorPass::new_native_hdr(&ctx.device).unwrap();
    let input = texture(&ctx, 8, 1, 1, wgpu::TextureFormat::Rgba32Float);
    let original = texture(&ctx, 8, 1, 1, wgpu::TextureFormat::Rgba32Float);
    let display = texture(&ctx, 8, 1, 1, wgpu::TextureFormat::Rgba32Float);
    let scale = texture(&ctx, 8, 1, 1, wgpu::TextureFormat::R32Float);
    let output = texture(&ctx, 8, 1, 1, wgpu::TextureFormat::Rgba32Float);
    let src: Vec<f32> = [0., 0.0031308, 0.18, 0.9, 1.01, 3., 12., 64.].into_iter().flat_map(|v| [v, v * 0.3, v * 0.6, 0.7]).collect();
    let alpha: Vec<f32> = [-1., 0., 1e-6, 0.2, 0.5, 0.9, 1., 2.].into_iter().flat_map(|a| [0., 0., 0., a]).collect();
    upload(&ctx, &input, &src);
    upload(&ctx, &original, &alpha);
    let hdr = hdr::NativeHdrParams::new(true, 3., true, [0.; 6]).unwrap();
    let target = hdr::NativeToneOutput { display_srgb: &display, headroom: &scale };
    let mut e = ctx.device.create_command_encoder(&Default::default());
    assert!(tone.encode(&ctx.device, &mut e, &input, &display, &ToneParams::default()).is_err());
    let legacy = TonePass::new(&ctx.device);
    assert!(legacy.encode_native_hdr(&ctx.device, &mut e, &input, target, &ToneParams::default(), &hdr, ToneAux::default()).is_err());
    tone.encode_native_hdr(&ctx.device, &mut e, &input, target, &ToneParams::default(), &hdr, ToneAux::default()).unwrap();
    color.encode_native_hdr(&ctx.device, &mut e, s7_color_finish::hdr::NativeColorInputs { display_srgb: &display, headroom: &scale, s1_base: &original }, &input, None, &output, &ColorParams::default(), &ColorSidecars::default(), None, &hdr).unwrap();
    ctx.queue.submit([e.finish()]);
    let (d, s, out) = (read(&ctx, &display), read(&ctx, &scale), read(&ctx, &output));
    assert!(s.iter().any(|&s| s > 1.));
    assert!(s.windows(2).any(|s| s[0] != s[1]));
    for i in 0..8 {
        assert_eq!(out[i*4+3], alpha[i*4+3].clamp(0., 1.));
        for c in 0..3 {
            let expected = (decode(d[i*4+c]) * s[i]).clamp(0., hdr.peak());
            assert!((out[i*4+c]-expected).abs() < 2e-5, "unexpected duplicate gamma or scale quantization");
        }
    }
    assert!(out.chunks_exact(4).any(|p| p[0] > 1.));
    let wrong = texture(&ctx, 8, 1, 1, wgpu::TextureFormat::Rgba16Float);
    let mut e = ctx.device.create_command_encoder(&Default::default());
    assert!(tone.encode_native_hdr(&ctx.device, &mut e, &wrong, target, &ToneParams::default(), &hdr, ToneAux::default()).is_err());
    let mismatch = texture(&ctx, 7, 1, 1, wgpu::TextureFormat::R32Float);
    assert!(tone.encode_native_hdr(&ctx.device, &mut e, &input, hdr::NativeToneOutput { display_srgb: &display, headroom: &mismatch }, &ToneParams::default(), &hdr, ToneAux::default()).is_err());
    assert!(tone.encode_native_hdr(&ctx.device, &mut e, &display, target, &ToneParams::default(), &hdr, ToneAux::default()).is_err());
    let alias = s7_color_finish::hdr::NativeColorInputs { display_srgb: &output, headroom: &scale, s1_base: &original };
    assert!(color.encode_native_hdr(&ctx.device, &mut e, alias, &input, None, &output, &ColorParams::default(), &ColorSidecars::default(), None, &hdr).is_err());
    let legacy_color = ColorPass::new(&ctx.device).unwrap();
    let native_inputs = s7_color_finish::hdr::NativeColorInputs { display_srgb: &display, headroom: &scale, s1_base: &original };
    assert!(legacy_color.encode_native_hdr(&ctx.device, &mut e, native_inputs, &input, None, &output, &ColorParams::default(), &ColorSidecars::default(), None, &hdr).is_err());
    assert!(color.encode(&ctx.device, &mut e, &input, &input, &output, &ColorParams::default(), &ColorSidecars::default()).is_err());
    ctx.check().unwrap();
}
