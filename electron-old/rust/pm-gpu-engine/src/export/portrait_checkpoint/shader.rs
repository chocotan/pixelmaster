//! Sampling-only lowering of the public production leaf; no copied pixel math.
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
fn replace(source: &mut String, from: &str, to: &str, count: usize) -> Result<()> {
    ensure!(
        source.matches(from).count() == count,
        "surface window lowering drift: {from}"
    );
    *source = source.replace(from, to);
    Ok(())
}
/// Pure source hook for the parent's Naga registry. Base must be the current
/// unchanged public composition surface leaf, loaded from disk by that registry.
pub fn shader_from_components(base: &str) -> Result<String> {
    let start = base
        .find("@compute @workgroup_size(8,8)\nfn triangular(")
        .context("surface triangular entry missing")?;
    let end = base
        .find("fn skin_smooth(")
        .context("surface reference boundary missing")?;
    ensure!(start < end, "surface reference source order changed");
    let mut body = base[start..end].to_owned();
    replace(
        &mut body,
        "if any(id.xy>=p.size.xy) {return;}let xy=vec2i(id.xy);",
        "if any(id.xy>=p.tile.zw) {return;}let xy=vec2i(id.xy+p.tile.xy);",
        3,
    )?;
    replace(
        &mut body,
        "textureLoad(previous,edge(xy+axis*k*stride),0)",
        "load_previous(xy+axis*k*stride)",
        1,
    )?;
    replace(&mut body, "textureLoad(masks,q,0)", "load_masks(q)", 2)?;
    replace(&mut body, "textureLoad(masks,xy,0)", "load_masks(xy)", 1)?;
    replace(
        &mut body,
        "textureLoad(coarse_image,q,0)",
        "load_coarse(q)",
        1,
    )?;
    replace(
        &mut body,
        "textureLoad(reference_image,q,0)",
        "load_reference(q)",
        1,
    )?;
    replace(
        &mut body,
        "textureStore(byte_out,xy,",
        "textureStore(byte_out,xy-vec2i(p.tile.xy),",
        3,
    )?;
    let params = "struct Params { size:vec4u, effects:vec4f, blur:vec4u, mixing:vec4f }";
    ensure!(base.matches(params).count() == 1, "surface params changed");
    let mut header = params.replace("mixing:vec4f }", "mixing:vec4f, window:vec4u, tile:vec4u }");
    for binding in [3, 5, 7, 8, 10, 13] {
        let marker = format!("@group(0) @binding({binding}) ");
        let line = base
            .lines()
            .find(|line| line.starts_with(&marker))
            .context("surface binding changed")?;
        header.push('\n');
        header.push_str(line);
    }
    let edge = base
        .lines()
        .find(|line| line.starts_with("fn edge("))
        .context("surface full-canvas edge function missing")?;
    header.push('\n');
    header.push_str(edge);
    header.push_str("\nfn local(q:vec2i)->vec2i {return edge(q)-vec2i(p.window.xy);}\nfn load_previous(q:vec2i)->vec4u {return textureLoad(previous,local(q),0);}\nfn load_masks(q:vec2i)->vec4u {return textureLoad(masks,local(q),0);}\nfn load_coarse(q:vec2i)->vec4u {return textureLoad(coarse_image,local(q),0);}\nfn load_reference(q:vec2i)->vec4u {return textureLoad(reference_image,local(q),0);}\n");
    header.push_str(&body);
    Ok(header)
}
