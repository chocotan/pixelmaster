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
    let replacements = [
        ("controls:vec4f}", "controls:vec4f,window:vec4u,tile:vec4u,strip:vec4u}"),
        ("let i=(q.y*u.size.x+q.x)*2u;", "let local=q-u.tile.xy;let i=(local.y*u.tile.z+local.x)*2u;"),
        ("let i=(u32(q.y)*u.ab.x+u32(q.x))*2u;", "let local=vec2u(q)-u.window.xy;let wi=select((local.y*u.window.z+local.x)*2u,u.strip.x+(u32(q.y)-u.strip.y)*2u,u32(q.x)<u.window.x);let i=select(wi,u.strip.z,all(vec2u(q)==u.ab.xy-vec2u(1u)));"),
        ("textureLoad(original,vec2i(q),0)", "textureLoad(original,vec2i(q-u.window.xy),0)"),
        ("fn build(@builtin(global_invocation_id) id:vec3u) {", "fn build(@builtin(global_invocation_id) local:vec3u) {\n    if any(local.xy>=u.tile.zw) {return;}let id=vec3u(local.xy+u.tile.xy,0u);"),
        ("fn down(@builtin(global_invocation_id) id:vec3u) {", "fn down(@builtin(global_invocation_id) local:vec3u) {\n    if any(local.xy>=u.tile.zw) {return;}let id=vec3u(local.xy+u.tile.xy,0u);"),
    ];
    let mut source = byte_pyramid.to_owned();
    for (old, new) in replacements {
        ensure!(
            source.matches(old).count() == 1,
            "production pyramid IO hook drift: {old}"
        );
        source = source.replace(old, new);
    }
    Ok(source)
}
