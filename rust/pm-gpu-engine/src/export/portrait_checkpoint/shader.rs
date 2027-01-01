//! Sampling-only lowering of the public production leaf; no copied pixel math.
use crate::passes::shader_source::{calls, function_range, slot, tile_entries};
use anyhow::{ensure, Context, Result};

pub fn actual_shader_source() -> Result<String> {
    let sources = crate::passes::portrait_beauty::composition::shader_sources(
        wgpu::TextureFormat::Rgba32Float,
    )?;
    shader_from_components(
        &sources
            .into_iter()
            .find(|(name, _)| *name == "surface")
            .context("production surface leaf missing")?
            .1,
    )
}

/// The checkpoint reads a single padded source window and writes the core.
/// Keep the canonical leaf's workgroups, clamp, integer math and tap order.
pub fn shader_from_components(base: &str) -> Result<String> {
    let params = base
        .lines()
        .find(|l| l.starts_with("struct Params "))
        .context("surface params")?;
    let mut header = slot(params, "checkpoint-fields")?.bind(", window:vec4u, tile:vec4u");
    for binding in [3, 5, 7, 8, 10, 13] {
        let marker = format!("@group(0) @binding({binding}) ");
        let line = base
            .lines()
            .find(|line| line.starts_with(&marker))
            .context("surface binding changed")?;
        header.push('\n');
        header.push_str(line);
    }
    header.push('\n');
    header.push_str(&base[function_range(base, "edge")?]);
    header.push_str("\nfn local(q:vec2i)->vec2i {return edge(q)-vec2i(p.window.xy);}\n");

    let stages = slot(base, "checkpoint-stages")?.body;
    let mut textures = [0; 5];
    let loads = calls(stages, "textureLoad", |args| {
        let lane = match args {
            ["previous", "edge(xy+axis*k*stride)", "0"] => 0,
            ["masks", "q", "0"] => 1,
            ["masks", "xy", "0"] => 2,
            ["coarse_image", "q", "0"] => 3,
            ["reference_image", "q", "0"] => 4,
            _ => anyhow::bail!("unrecognized surface checkpoint load {args:?}"),
        };
        textures[lane] += 1;
        let q = if lane == 0 {
            "xy+axis*k*stride"
        } else {
            args[1]
        };
        Ok(format!("textureLoad({},local({q}),0)", args[0]))
    })?;
    ensure!(
        textures == [1, 2, 1, 1, 1],
        "surface checkpoint sampling changed"
    );
    let stores = calls(&loads, "textureStore", |args| {
        ensure!(
            matches!(args, ["byte_out", "xy", _]),
            "surface checkpoint output changed"
        );
        Ok(format!(
            "textureStore(byte_out,tile_local(xy,p.tile),{})",
            args[2]
        ))
    })?;
    header.push_str(&tile_entries(&stores, "p.tile")?);
    Ok(header)
}
