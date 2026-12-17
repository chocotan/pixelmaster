//! Two complete, publicly enumerable sources lowered from the actual public Glow leaf.
use anyhow::{ensure, Context, Result};
use crate::passes::portrait_beauty::{arithmetic, NativeArithmetic};
pub fn actual_shader_sources() -> Result<[String; 2]> {
    actual_shader_sources_with_arithmetic(NativeArithmetic::HostFma)
}
pub fn actual_shader_sources_with_arithmetic(arithmetic: NativeArithmetic) -> Result<[String; 2]> {
    let sources = crate::passes::portrait_beauty::composition::shader_sources_with_arithmetic(
        wgpu::TextureFormat::Rgba32Float, arithmetic,
    )?;
    shader_sources_from_components(
        &sources
            .into_iter()
            .find(|(n, _)| *n == "glow")
            .context("public Glow source missing")?
            .1,
    )
}
fn function(base: &str, name: &str) -> Result<String> {
    let start = base
        .find(&format!("fn {name}("))
        .with_context(|| format!("Glow {name} missing"))?;
    let open = base[start..]
        .find('{')
        .context("Glow function opening missing")?
        + start;
    let mut depth = 0;
    for (offset, ch) in base[open..].char_indices() {
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth == 0 {
                return Ok(base[start..open + offset + 1].into());
            }
        }
    }
    anyhow::bail!("Glow function closing missing")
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
pub fn shader_sources_from_components_with_arithmetic(base: &str, arithmetic: NativeArithmetic) -> Result<[String; 2]> {
    shader_sources_from_components(&arithmetic::glow_shader_from_components(base, arithmetic)?)
}

pub fn shader_sources_from_components(base: &str) -> Result<[String; 2]> {
    let mut common = declaration(base, "struct U ")?;
    common.push('\n');
    common.push_str(&declaration(base, "@group(0) @binding(12) ")?);
    for name in ["edge", "divide", "divide3"] {
        common.push('\n');
        common.push_str(&function(base, name)?);
    }
    let sample = function(base, "dominant_sample")?;
    let begin = sample.find('{').unwrap() + 1;
    let end = sample
        .find("    let rgb=")
        .context("Glow sampling coordinate boundary changed")?;
    let coordinates = &sample[begin..end];
    ensure!(
        coordinates.contains("let q=edge(vec2i(sx,sy));") && !coordinates.contains("textureLoad"),
        "Glow coordinate lowering changed"
    );
    let mut points = common.clone();
    points.push_str("\n@group(0) @binding(0) var<storage,read_write> points:array<vec2u,144>;\nfn sample_coordinate(gx:u32,gy:u32)->vec2i {");
    points.push_str(coordinates);
    points.push_str("return q;}\n@compute @workgroup_size(1,1) fn coordinate_points(@builtin(global_invocation_id) id:vec3u) {if any(id.xy>=vec2u(12u)) {return;}points[id.y*12u+id.x]=vec2u(sample_coordinate(id.x,id.y));}\n");
    let start = base.find("fn dominant_sample(").unwrap();
    let finish = base
        .find("fn horizontal_pair(")
        .context("Glow dominant boundary changed")?;
    let mut body = base[start..finish].to_owned();
    ensure!(
        body.matches(coordinates).count() == 1,
        "Glow sample lowering is ambiguous"
    );
    body = body.replacen(coordinates, "\n    let q=vec2i(vec2u(gx,gy));\n", 1);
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
