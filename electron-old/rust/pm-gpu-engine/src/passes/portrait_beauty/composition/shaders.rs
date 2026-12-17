//! Complete shader variants assembled from the existing production leaf math.
use super::super::arithmetic::{self, NativeArithmetic};
use anyhow::{ensure, Result};
pub const SHADER_COMPONENTS: [&str; 9] = [
    "s3_correction.wgsl",
    "s3_surface.wgsl",
    "s3_glow.wgsl",
    "s3_texture.wgsl",
    "s3_hlfreq.wgsl",
    "s3_hlfreq_sse41.wgsl",
    "s3_clarity.wgsl",
    "s3_runtime_clarity.wgsl",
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
            include_str!("../../../shaders/s3_texture.wgsl"),
            include_str!("../../../shaders/s3_hlfreq.wgsl"),
            include_str!("../../../shaders/s3_hlfreq_sse41.wgsl"),
            include_str!("../../../shaders/s3_clarity.wgsl"),
            include_str!("../../../shaders/s3_runtime_clarity.wgsl"),
            include_str!("../../../shaders/s3_composition_io.wgsl"),
        ],
    )
}
pub fn shader_sources_from_all_components(
    format: wgpu::TextureFormat,
    arithmetic: NativeArithmetic,
    components: [&str; 9],
) -> Result<Vec<(&'static str, String)>> {
    let [correction, surface, glow, texture, hlf, hlf_sse41, clarity, runtime_clarity, exit] =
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
    let mut glow = arithmetic::glow_shader_from_components(glow, arithmetic)?;
    glow.push_str("\n@group(0) @binding(14) var water_out:texture_storage_2d<rgba8uint,write>;\n@compute @workgroup_size(8,8) fn water_byte(@builtin(global_invocation_id) id:vec3u) {if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);let m=textureLoad(masks,xy,0).rg;let cur=vec3f(textureLoad(current_rgb,xy,0).rgb)*(1./255.);textureStore(water_out,xy,vec4u(vec3u(round(water(xy,cur,m)*255.)),0u));}\n");
    let texture=texture
        .replace("fn finish(","fn finish_byte(")
        .replace("let original_value=textureLoad(original,xy,0);","")
        .replace("textureStore(linear_out,xy,original_value);","textureStore(byte_out,xy,vec4u(textureLoad(source_byte,xy,0).rgb,0u));")
        .replace("textureStore(linear_out,xy,vec4f(decode(quant(result))+max(original_value.rgb-1.,vec3f(0.)),original_value.a));","textureStore(byte_out,xy,vec4u(vec3u(round(quant(result)*255.)),0u));");
    let clarity=clarity
        .replace("fn finish(","fn finish_byte(")
        .replace("let original_value=textureLoad(original,xy,0);","")
        .replace("textureStore(linear_out,xy,original_value);","textureStore(byte_out,xy,vec4u(textureLoad(source_byte,xy,0).rgb,0u));")
        .replace("textureStore(linear_out,xy,vec4f(decode(result)+max(original_value.rgb-1.,vec3f(0.)),original_value.a));","textureStore(byte_out,xy,vec4u(vec3u(round(result*255.)),0u));")
        +"\n@group(0) @binding(10) var byte_out:texture_storage_2d<rgba8uint,write>;\n";
    let mut exit = exit.to_owned();
    if format == wgpu::TextureFormat::Rgba16Float {
        exit = crate::passes::precision::nearest_even_fp16(
            &exit.replace("rgba32float", "rgba16float"),
            "output_image",
        );
    }
    Ok(vec![
        ("prepare", correction),
        ("surface", surface),
        ("glow", glow),
        ("texture", texture),
        (
            "frequency",
            arithmetic::hlf_shader_from_components(hlf, hlf_sse41, arithmetic)?,
        ),
        ("clarity", clarity),
        ("runtime_clarity", runtime_clarity.into()),
        ("exit", exit),
    ])
}
