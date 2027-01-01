use anyhow::{ensure, Result};

/// The actual shader used by the executor; pure and safe for parent Naga QA.
pub fn actual_shader_source() -> Result<String> {
    shader_source_from_components(
        &crate::passes::portrait_beauty::moisture::byte_shader_sources()[0],
    )
}
/// Component is the public production BYTE pyramid source, not another integer implementation.
/// Only IO addressing changes. pack/unpack/round_q/down/linear_at arithmetic is untouched.
pub fn shader_source_from_components(byte_pyramid: &str) -> Result<String> {
    ensure!(
        byte_pyramid.contains("var original:texture_2d<u32>"),
        "pyramid requires production byte source"
    );
    use crate::passes::shader_source::{slot, tile_entries};
    const WINDOW: &str = r#"
fn original_xy(q:vec2u)->vec2i {return vec2i(q-u.window.xy);}
fn out_index(q:vec2u)->u32 {return tile_index(q,u.tile)*2u;}
fn read_index(q:vec2i)->u32 {
    let wi=select(tile_index(vec2u(q),u.window)*2u,u.strip.x+(u32(q.y)-u.strip.y)*2u,u32(q.x)<u.window.x);
    return select(wi,u.strip.z,all(vec2u(q)==u.ab.xy-vec2u(1u)));
}
"#;
    let source = slot(byte_pyramid, "window-fields")?.bind(",window:vec4u,tile:vec4u,strip:vec4u");
    let source = slot(&source, "pyramid-io")?.bind(WINDOW);
    tile_entries(&source, "u.tile")
}
