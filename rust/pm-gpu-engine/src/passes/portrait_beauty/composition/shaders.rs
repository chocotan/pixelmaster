//! Complete shader variants assembled from the existing production leaf math.
use super::super::arithmetic::{self, NativeArithmetic};
use anyhow::{ensure, Result};
pub const SHADER_COMPONENTS: [&str; 7] = [
    "s3_correction.wgsl",
    "s3_surface.wgsl",
    "s3_glow.wgsl",
    "s3_skin_texture.wgsl",
    "s3_hlfreq.wgsl",
    "s3_hlfreq_sse41.wgsl",
    "s3_composition_io.wgsl",
];
pub fn shader_sources(format: wgpu::TextureFormat) -> Result<Vec<(&'static str, String)>> {
    shader_sources_with_arithmetic(format, NativeArithmetic::HostFma)
}
pub fn shader_sources_with_arithmetic(
    format: wgpu::TextureFormat,
    arithmetic: NativeArithmetic,
) -> Result<Vec<(&'static str, String)>> {
    shader_sources_from_components(
        format,
        arithmetic,
        include_str!("../../../shaders/s3_correction.wgsl"),
        include_str!("../../../shaders/s3_surface.wgsl"),
    )
}
/// Pure hook for the two arithmetic-sensitive disk components; all other leaf math is unchanged.
pub fn shader_sources_from_components(
    format: wgpu::TextureFormat,
    arithmetic: NativeArithmetic,
    correction: &str,
    surface: &str,
) -> Result<Vec<(&'static str, String)>> {
    shader_sources_from_all_components(
        format,
        arithmetic,
        [
            correction,
            surface,
            include_str!("../../../shaders/s3_glow.wgsl"),
            include_str!("../../../shaders/s3_skin_texture.wgsl"),
            include_str!("../../../shaders/s3_hlfreq.wgsl"),
            include_str!("../../../shaders/s3_hlfreq_sse41.wgsl"),
            include_str!("../../../shaders/s3_composition_io.wgsl"),
        ],
    )
}
pub fn shader_sources_from_all_components(
    format: wgpu::TextureFormat,
    arithmetic: NativeArithmetic,
    components: [&str; 7],
) -> Result<Vec<(&'static str, String)>> {
    let [correction, surface, glow, skin_texture, hlf, hlf_sse41, exit] =
        components;
    ensure!(
        matches!(
            format,
            wgpu::TextureFormat::Rgba32Float | wgpu::TextureFormat::Rgba16Float
        ),
        "S3 composition output must be F32 or explicit F16"
    );
    let surface = arithmetic::surface_shader_from_components(surface, arithmetic)?;
    let correction = arithmetic::correction_shader_from_components(correction, arithmetic)?;
    let glow = arithmetic::glow_shader_from_components(glow, arithmetic)?;
    let mut exit = exit.to_owned();
    if format == wgpu::TextureFormat::Rgba16Float {
        exit = crate::passes::precision::nearest_even_fp16(
            &crate::passes::precision::storage_format(&exit, &["output_image"], format),
            "output_image",
        );
    }
    Ok(vec![
        ("prepare", correction),
        ("surface", surface),
        ("glow", glow),
        ("skin_texture", skin_texture.into()),
        (
            "frequency",
            arithmetic::hlf_shader_from_components(hlf, hlf_sse41, arithmetic)?,
        ),
        ("exit", exit),
    ])
}
