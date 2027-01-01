use anyhow::{ensure, Result};
const IO: &str = r#"
fn read_index(which:u32,q:vec2u,words:u32)->u32 {
    let r=u.windows[which];
    if all(q>=r.xy)&&all(q<r.xy+r.zw) {let p=q-r.xy;return (p.y*r.z+p.x)*words;}
    let g=u.guide;return (r.z*r.w+(q.y-g.y)*g.z+q.x-g.x)*words;
}
fn out_index(q:vec2u)->u32 {let p=q-u.tile.xy;return p.y*u.tile.z+p.x;}
"#;
/// Actual production component sources with checked, addressing-only hooks.
/// Return order: masks, filter, byte up/finish, GPU mask-gather coordinate pass.
pub fn actual_shader_sources() -> Result<[String; 4]> {
    shader_sources_from_components(
        include_str!("../../shaders/s3_moisture_masks.wgsl"),
        include_str!("../../shaders/s3_moisture_filter.wgsl"),
        &crate::passes::portrait_beauty::moisture::byte_shader_sources()[1],
    )
}
fn replace(source: &mut String, old: &str, new: &str, count: usize) -> Result<()> {
    ensure!(
        source.matches(old).count() == count,
        "production consumer IO hook drift: {old}"
    );
    *source = source.replace(old, new);
    Ok(())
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
    let mut sources = [masks.to_owned(), filter.to_owned(), finish.to_owned()];
    for (module, s) in sources.iter_mut().enumerate() {
        replace(
            s,
            "controls:vec4f}",
            "controls:vec4f,windows:array<vec4u,6>,tile:vec4u,guide:vec4u,mask:vec4u}",
            1,
        )?;
        s.push_str(IO);
        let names: &[&str] = match module {
            0 => &["init", "refine", "clean"],
            1 => &["top", "direction", "majority", "directed"],
            _ => &["up", "finish"],
        };
        for name in names {
            replace(s,&format!("fn {name}(@builtin(global_invocation_id) id:vec3u) {{"),
                &format!("fn {name}(@builtin(global_invocation_id) local:vec3u) {{\nif any(local.xy>=u.tile.zw) {{return;}}let id=vec3u(local.xy+u.tile.xy,0u);"),1)?;
        }
        if module < 2 {
            for (binding, dim) in [(0, "u.ab.x"), (1, "u.ab.z"), (2, "u.cd.x")] {
                let old = format!("let i=(u32(q.y)*{dim}+u32(q.x))*2u;");
                if s.contains(&old) {
                    replace(
                        s,
                        &old,
                        &format!("let i=read_index({binding}u,vec2u(q),2u);"),
                        1,
                    )?;
                }
            }
            if module == 0 {
                replace(
                    s,
                    "a[u32(q.y)*u.ab.x+u32(q.x)]",
                    "a[read_index(0u,vec2u(q),1u)]",
                    1,
                )?;
                replace(
                    s,
                    "output_data[q.y*u.size.x+q.x]",
                    "output_data[out_index(q)]",
                    1,
                )?;
            } else {
                replace(
                    s,
                    "masks[u32(q.y)*u.size.x+u32(q.x)]",
                    "masks[read_index(4u,vec2u(q),1u)]",
                    1,
                )?;
                replace(
                    s,
                    "a[u32(q.y)*u.ab.x+u32(q.x)]",
                    "a[read_index(0u,vec2u(q),1u)]",
                    1,
                )?;
                replace(
                    s,
                    "let i=(q.y*u.size.x+q.x)*2u;",
                    "let i=out_index(q)*2u;",
                    1,
                )?;
                replace(
                    s,
                    "output_data[id.y*u.size.x+id.x]",
                    "output_data[out_index(id.xy)]",
                    2,
                )?;
                replace(
                    s,
                    "directions[id.y*u.size.x+id.x]",
                    "directions[read_index(5u,id.xy,1u)]",
                    1,
                )?;
            }
        } else {
            replace(
                s,
                "let i=(u32(q.y)*size.x+u32(q.x))*2u;",
                "let i=read_index(which,vec2u(q),2u);",
                1,
            )?;
            replace(
                s,
                "masks[id.y*u.size.x+id.x]",
                "masks[read_index(4u,id.xy,1u)]",
                1,
            )?;
            replace(
                s,
                "let index=(id.y*u.size.x+id.x)*2u;",
                "let index=out_index(id.xy)*2u;",
                1,
            )?;
            replace(s, "textureDimensions(face_mask)", "u.mask.xy", 2)?;
            replace(
                s,
                "textureLoad(source_fields,xy,0)",
                "textureLoad(source_fields,xy-vec2i(u.tile.xy),0)",
                1,
            )?;
            replace(
                s,
                "textureLoad(original,xy,0)",
                "textureLoad(original,xy-vec2i(u.tile.xy),0)",
                1,
            )?;
            replace(
                s,
                "textureStore(linear_out,xy,",
                "textureStore(linear_out,xy-vec2i(u.tile.xy),",
                2,
            )?;
        }
    }
    // The bounded reader applies the face-atlas cap to each fetched source texel.
    // It needs no resident full-size guard binding.
    let guard = sources[2].find("fn guarded_mask(")
        .ok_or_else(|| anyhow::anyhow!("missing moisture protection sampler"))?;
    let sample = sources[2].find("fn mask_at(")
        .ok_or_else(|| anyhow::anyhow!("missing moisture coverage"))?;
    ensure!(guard < sample, "invalid moisture sampler order");
    sources[2].replace_range(guard..sample, "");
    // Copy the production coordinate arithmetic verbatim into an IO-only GPU
    // prepass. CPU merely follows these indices to gather four original texels.
    let up = &sources[2];
    let start = up
        .find("fn native_divide(")
        .ok_or_else(|| anyhow::anyhow!("missing native divide"))?;
    let divide_end = up[start..].find('\n').unwrap() + start;
    let position_start = up
        .find("    var position=")
        .ok_or_else(|| anyhow::anyhow!("missing mask projection"))?;
    let position_end = up
        .find("    let p00=")
        .ok_or_else(|| anyhow::anyhow!("missing mask texels"))?;
    let uniform = up.lines().next().unwrap();
    let prep=format!("{uniform}\n@group(0) @binding(6) var<storage,read_write> coords:array<vec4u>;\n@group(0) @binding(7) var<uniform> u:U;\n@group(0) @binding(10) var source_fields:texture_2d<f32>;\n{}\n@compute @workgroup_size(8,8)\nfn mask_gather(@builtin(global_invocation_id) local:vec3u) {{\nif any(local.xy>=u.tile.zw) {{return;}}let xy=vec2i(local.xy+u.tile.xy);\n{}\ncoords[local.y*u.tile.z+local.x]=vec4u(vec2u(base),vec2u(next));\n}}\n",&up[start..divide_end],&up[position_start..position_end]);
    for (old, tap) in [
        ("base", 0),
        ("vec2i(next.x,base.y)", 1),
        ("vec2i(base.x,next.y)", 2),
        ("next", 3),
    ] {
        replace(
            &mut sources[2],
            &format!("guarded_mask({old})"),
            &format!(
                "textureLoad(face_mask,vec2i((xy.x-i32(u.tile.x))*4+{tap},xy.y-i32(u.tile.y)),0)"
            ),
            1,
        )?;
    }
    let [m, f, u] = sources;
    Ok([m, f, u, prep])
}
