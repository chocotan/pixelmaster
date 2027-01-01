use crate::passes::shader_source::{function_range, slot, tile_entries};
use anyhow::{ensure, Context, Result};

const WINDOW_FIELDS: &str = ",windows:array<vec4u,6>,tile:vec4u,guide:vec4u,mask:vec4u";
const IO: &str = r#"
fn read_index(which:u32,q:vec2u,width:u32,words:u32)->u32 {
    let r=u.windows[which];
    if all(q>=r.xy)&&all(q<r.xy+r.zw) {return tile_index(q,r)*words;}
    return (r.z*r.w+tile_index(q,u.guide))*words;
}
fn out_index(q:vec2u)->u32 {return tile_index(q,u.tile);}
"#;

const PROJECTION_IO: &str = r#"
fn image_xy(xy:vec2i)->vec2i {return tile_local(xy,u.tile);}
fn mask_size()->vec2u {return u.mask.xy;}
"#;
// The bounded reader already caps the four gathered texels against the guard.
// This shader therefore needs no resident full-size guard binding.
const GATHERED_TAPS: &str = r#"
fn guarded_mask(q:vec2i,xy:vec2i,tap:u32)->vec4f {
    return textureLoad(face_mask,tile_bilinear_tap(xy,u.tile,tap),0);
}
"#;

/// Actual production component sources with addressing-only hooks.
/// Return order: masks, filter, byte up/finish, GPU mask-gather coordinate pass.
pub fn actual_shader_sources() -> Result<[String; 4]> {
    shader_sources_from_components(
        include_str!("../../shaders/s3_moisture_masks.wgsl"),
        include_str!("../../shaders/s3_moisture_filter.wgsl"),
        &crate::passes::portrait_beauty::moisture::byte_shader_sources()[1],
    )
}

fn windowed(source: &str) -> Result<String> {
    let source = slot(source, "window-fields")?.bind(WINDOW_FIELDS);
    let source = slot(&source, "window-io")?.bind(IO);
    tile_entries(&source, "u.tile")
}

pub fn shader_sources_from_components(
    masks: &str,
    filter: &str,
    finish: &str,
) -> Result<[String; 4]> {
    ensure!(
        finish.contains("var original:texture_2d<u32>") && finish.contains("rgba8uint,write"),
        "consumer requires production byte finish"
    );
    let finish = windowed(finish)?;
    let up = slot(&finish, "mask-io")?.bind(&[PROJECTION_IO, GATHERED_TAPS].concat());
    // Copy the production coordinate arithmetic into the IO-only GPU prepass.
    // The CPU gathers the four original texels at the resulting coordinates.
    let uniform = up
        .lines()
        .find(|line| line.starts_with("struct U "))
        .context("S3 moisture uniform")?;
    let divide = &up[function_range(&up, "native_divide")?];
    let position = slot(&up, "mask-position")?.body;
    let gather = format!(
        r#"{uniform}
@group(0) @binding(6) var<storage,read_write> coords:array<vec4u>;
@group(0) @binding(7) var<uniform> u:U;
@group(0) @binding(10) var source_fields:texture_2d<f32>;
{PROJECTION_IO}
{divide}
@compute @workgroup_size(8,8)
fn mask_gather(@builtin(global_invocation_id) id:vec3u) {{
    let xy=vec2i(id.xy);
    {position}
    coords[tile_index(id.xy,u.tile)]=vec4u(vec2u(base),vec2u(next));
}}
"#
    );
    Ok([windowed(masks)?, windowed(filter)?, up, tile_entries(&gather, "u.tile")?])
}
