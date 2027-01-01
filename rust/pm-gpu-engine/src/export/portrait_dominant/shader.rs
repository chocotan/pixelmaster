//! Two complete, publicly enumerable sources lowered from the actual public Glow leaf.
use crate::passes::portrait_beauty::{arithmetic, NativeArithmetic};
use crate::passes::shader_source::{function_range, slot};
use anyhow::{ensure, Context, Result};
pub fn actual_shader_sources() -> Result<[String; 2]> {
    actual_shader_sources_with_arithmetic(NativeArithmetic::HostFma)
}
pub fn actual_shader_sources_with_arithmetic(arithmetic: NativeArithmetic) -> Result<[String; 2]> {
    let sources = crate::passes::portrait_beauty::composition::shader_sources_with_arithmetic(
        wgpu::TextureFormat::Rgba32Float,
        arithmetic,
    )?;
    shader_sources_from_components(
        &sources
            .into_iter()
            .find(|(n, _)| *n == "glow")
            .context("public Glow source missing")?
            .1,
    )
}
fn declaration(base: &str, prefix: &str) -> Result<String> {
    Ok(base
        .lines()
        .find(|s| s.starts_with(prefix))
        .context("Glow declaration changed")?
        .into())
}
/// `base` is the on-disk production s3_glow.wgsl. Assert both complete results
/// equal actual_shader_sources and validate BOTH with Naga in the parent registry.
pub fn shader_sources_from_components_with_arithmetic(
    base: &str,
    arithmetic: NativeArithmetic,
) -> Result<[String; 2]> {
    shader_sources_from_components(&arithmetic::glow_shader_from_components(base, arithmetic)?)
}

pub fn shader_sources_from_components(base: &str) -> Result<[String; 2]> {
    let mut common = declaration(base, "struct U ")?;
    common.push('\n');
    common.push_str(&declaration(base, "@group(0) @binding(12) ")?);
    for name in ["edge", "divide", "divide3"] {
        common.push('\n');
        common.push_str(&base[function_range(base, name)?]);
    }
    let coordinates = slot(base, "dominant-coordinates")?.body;
    ensure!(
        coordinates.contains("let q=edge(vec2i(sx,sy));") && !coordinates.contains("textureLoad"),
        "Glow coordinate lowering changed"
    );
    let mut points = common.clone();
    points.push_str("\n@group(0) @binding(0) var<storage,read_write> points:array<vec2u,144>;\nfn sample_coordinate(gx:u32,gy:u32)->vec2i {");
    points.push_str(coordinates);
    points.push_str("return q;}\n@compute @workgroup_size(1,1) fn coordinate_points(@builtin(global_invocation_id) id:vec3u) {if any(id.xy>=vec2u(12u)) {return;}points[id.y*12u+id.x]=vec2u(sample_coordinate(id.x,id.y));}\n");
    let start = function_range(base, "dominant_sample")?.start;
    let finish = function_range(base, "dominant_finish")?.end;
    ensure!(start < finish, "Glow dominant boundary changed");
    let body =
        slot(&base[start..finish], "dominant-coordinates")?.bind("let q=vec2i(vec2u(gx,gy));");
    let mut reduction = common;
    for binding in [1, 2, 5, 9, 10] {
        reduction.push('\n');
        reduction.push_str(&declaration(
            base,
            &format!("@group(0) @binding({binding}) "),
        )?);
    }
    reduction.push('\n');
    reduction.push_str(&body);
    Ok([points, reduction])
}
