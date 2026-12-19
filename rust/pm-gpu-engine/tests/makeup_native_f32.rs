#[path = "../../test-support/reference_fixture.rs"]
mod reference_fixture;
use pm_gpu_engine::{graph::node::RenderPassNode, passes::beauty_makeup::*};
use std::{
    path::{Path, PathBuf},
    process::Command,
};
#[path = "makeup_native_f32/cases.rs"]
mod cases;
#[path = "makeup_native_f32/contracts.rs"]
mod contracts;
#[path = "makeup/fixtures.rs"]
mod fixtures;
#[path = "makeup/gpu.rs"]
mod gpu;
#[path = "makeup/variations.rs"]
mod variations;
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}
fn floats(path: &Path) -> Vec<[f32; 4]> {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len() % 16, 0);
    bytes
        .chunks_exact(16)
        .map(|px| {
            std::array::from_fn(|c| f32::from_le_bytes(px[c * 4..c * 4 + 4].try_into().unwrap()))
        })
        .collect()
}
fn display_byte(v: f32) -> u8 {
    (v.clamp(0., 1.) * 255.).round() as u8
}
#[test]
fn actual_production_variants_validate_and_have_explicit_domains() {
    for boundary in [
        MakeupBoundary::LegacyLinearF16,
        MakeupBoundary::LegacyLinearF32,
        MakeupBoundary::NativeDisplaySrgbF32,
    ] {
        let source = production_shader_source(boundary);
        let module = naga::front::wgsl::parse_str(&source)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
        assert_eq!(
            source.contains("fn store_fp16_rne"),
            boundary.domain() == MakeupDomain::LegacyLinear
        );
        if boundary == MakeupBoundary::NativeDisplaySrgbF32 {
            assert!(source.contains("texture_storage_2d<rgba32float,write>"));
            assert!(source.contains(
                "fn input_display(v:vec3f)->vec3f {return clamp(clean(v),vec3f(0.),vec3f(1.));}"
            ));
            assert!(!source.contains("let value=linear("));
        }
    }
    let params = MakeupParams {
        eye_bright: 100.,
        ..Default::default()
    };
    let legacy = MakeupResourcePlan::new(48, 32, &params, true).unwrap();
    let native = MakeupResourcePlan::for_boundary(
        48,
        32,
        &params,
        true,
        MakeupBoundary::NativeDisplaySrgbF32,
    )
    .unwrap();
    assert_eq!(legacy.output.format, wgpu::TextureFormat::Rgba16Float);
    assert_eq!(native.output.format, wgpu::TextureFormat::Rgba32Float);
    assert_eq!(
        native.required_texture_bytes().unwrap() - legacy.required_texture_bytes().unwrap(),
        48 * 32 * 8
    );
    assert_eq!(
        MakeupResourcePlan::for_boundary(
            48,
            32,
            &params,
            false,
            MakeupBoundary::NativeDisplaySrgbF32
        )
        .unwrap()
        .required_texture_bytes()
        .unwrap(),
        0
    );
    assert!(MakeupBoundary::NativeDisplaySrgbF32
        .output_key([u32::MAX; 2])
        .is_err());
    assert!(MakeupBoundary::NativeDisplaySrgbF32
        .output_key([0, 1])
        .is_err());
    assert!(std::mem::size_of::<pm_gpu_engine::uniforms::makeup::MakeupUniform>() <= 3792);
}
#[test]
#[ignore = "original production S6 StrictFloat JIT + Vulkan"]
fn original_native_display_f32_parity() {
    use pm_gpu_engine::{lut_registry::LutRegistry, texture_pool::TexturePool, GpuContext};
    let dir = root().join("ml/qa/wgpu-phase3/s6-native-f32");
    std::fs::create_dir_all(&dir).unwrap();
    let report = dir.join("report.json");
    if report.exists() {
        std::fs::remove_file(&report).unwrap();
    }
    let cases = cases::cases();
    for (i, c) in cases.iter().enumerate() {
        c.write(&dir, i);
    }
    assert!(Command::new("python3")
        .arg(root().join(&reference_fixture::name("local-provider/verify_s6_native_f32_reference")))
        .arg(&dir)
        .arg(cases.len().to_string())
        .arg("--gpu-test-binary")
        .arg(std::env::current_exe().unwrap())
        .status()
        .unwrap()
        .success());
    let ctx = GpuContext::new().unwrap();
    let pass = MakeupPass::new_native_display_srgb_f32(&ctx).unwrap();
    let mut pool = TexturePool::new(32 * 1024 * 1024);
    let mut registry = LutRegistry::default();
    let mut records = Vec::new();
    let mut failures = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        let actual = gpu::render_boundary(
            &ctx,
            &pass,
            &mut pool,
            &mut registry,
            c,
            MakeupBoundary::NativeDisplaySrgbF32,
        );
        for (name, checkpoint) in [("before-red", &actual.before), ("after-red", &actual.red)] {
            if let Some(pixels) = checkpoint {
                std::fs::write(
                    dir.join(format!("case-{i}-gpu-{name}.f32")),
                    bytemuck::cast_slice(pixels),
                )
                .unwrap();
            }
        }
        let expected = floats(&dir.join(reference_fixture::name(&format!("case-{i}-reference.f32"))));
        assert_eq!(expected.len(), actual.pixels.len());
        std::fs::write(
            dir.join(format!("case-{i}-wgpu.f32")),
            bytemuck::cast_slice(&actual.pixels),
        )
        .unwrap();
        let mut max_delta = 0u8;
        let mut max_abs = 0f32;
        let mut max_ulp = 0u32;
        let mut squares = 0f64;
        for ((a, b), original) in actual.pixels.iter().zip(&expected).zip(&c.pixels) {
            assert_eq!(a[3].to_bits(), original[3].to_bits(), "{} alpha", c.name);
            assert_eq!(a[3].to_bits(), b[3].to_bits(), "{} native alpha", c.name);
            for ch in 0..3 {
                assert!(a[ch].is_finite() && (0. ..=1.).contains(&a[ch]));
                let d = display_byte(a[ch]).abs_diff(display_byte(b[ch]));
                max_delta = max_delta.max(d);
                squares += f64::from(d).powi(2);
                max_abs = max_abs.max((a[ch] - b[ch]).abs());
                max_ulp = max_ulp.max(a[ch].to_bits().abs_diff(b[ch].to_bits()));
            }
        }
        let mse = squares / (actual.pixels.len() * 3) as f64;
        let psnr = (mse > 0.).then(|| 10. * (255f64.powi(2) / mse).log10());
        let neutral = c.params.is_identity() || !c.covered;
        let quantized = c.params.eye_red > 0.;
        let passed = max_delta <= 1
            && psnr.is_none_or(|p| p >= if neutral { 65. } else { 52. })
            && (c.params.eye_red > 0. || max_abs <= 5e-5);
        println!(
            "{}: max={max_delta} PSNR={psnr:?} F32 abs={max_abs} ULP={max_ulp} passed={passed}",
            c.name
        );
        records.push(format!("{{\"name\":\"{}\",\"index\":{i},\"max_delta\":{max_delta},\"psnr\":{},\"max_abs_f32\":{max_abs},\"max_ulp_f32\":{max_ulp},\"quantized\":{quantized},\"neutral\":{neutral},\"passed\":{passed}}}",
            c.name, psnr.map_or("null".into(), |v| v.to_string())));
        if !passed {
            failures.push(c.name.clone());
        }
    }
    registry.clear(&mut pool).unwrap();
    assert_eq!(pool.allocated_bytes(), 0);
    std::fs::write(report, format!("{{\"adapter\":\"{}\",\"provider\":\"original native S6 StrictFloat JIT; no injected boundary\",\"domain\":\"bounded native display-sRGB F32\",\"gate\":\"MaxDelta<=1; portrait PSNR>=52; neutral>=65; non-eye-red abs<=5e-5; alpha bits exact\",\"registry_limit_bytes\":8388608,\"all_active_bank_bytes\":7864320,\"cases\":[{}]}}\n",
        ctx.identity.name.replace('"', "'"), records.join(","))).unwrap();
    assert!(failures.is_empty(), "native S6 F32 failures: {failures:?}");
}
