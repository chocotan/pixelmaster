//! Independent S2 F32 factory contracts and real production-expression Halide JIT parity.
use pm_gpu_engine::{passes::s2_denoise_dehaze::DenoiseDehazePass, GpuContext};
#[path = "s2_native_f32/io.rs"]
mod io;
#[path = "s2_native_f32/contracts.rs"]
mod contracts;
#[path = "s2_native_f32/native.rs"]
mod native;

#[test]
fn factories_validate_and_keep_legacy_rne() {
    let base = include_str!("../src/shaders/s2_denoise_dehaze.wgsl");
    for format in [wgpu::TextureFormat::Rgba16Float, wgpu::TextureFormat::Rgba32Float] {
        let source = DenoiseDehazePass::shader_source_for_format(format).unwrap();
        assert_eq!(source, DenoiseDehazePass::shader_source_from_components(base, format).unwrap());
        let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::empty())
            .validate(&module).unwrap();
        assert_eq!(module.entry_points.len(), 1);
        if format == wgpu::TextureFormat::Rgba32Float {
            assert_eq!(source, base.replace("texture_storage_2d<rgba16float, write>", "texture_storage_2d<rgba32float, write>"));
            assert!(!source.contains("pack2x16float"));
        } else {
            let rounded = base.replace("textureStore(output,", "store_fp16_rne(");
            assert!(source.starts_with(&rounded));
            assert_eq!(source.matches("pack2x16float(value.").count(), 2);
        }
    }
    for format in [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Rg32Float] {
        assert!(DenoiseDehazePass::shader_source_for_format(format).unwrap_err().to_string().contains("S2 output"));
        assert!(DenoiseDehazePass::shader_source_from_components(base, format).is_err());
    }
}

#[test]
#[ignore = "requires selected GPU"]
fn gpu_factory_precision_formats_alias_halo_and_budget() {
    let ctx = GpuContext::new().unwrap();
    eprintln!("S2 F32 adapter: {:?}", ctx.identity);
    contracts::run(&ctx);
}

#[test]
#[ignore = "requires exact production Halide JIT fixtures and selected GPU"]
fn gpu_matches_real_native_s2_float_and_original_mapped_gates() {
    let ctx = GpuContext::new().unwrap();
    native::run(&ctx);
}
