//! Address-only lowering of the canonical production WGSL. No image arithmetic is reimplemented.
use crate::passes::portrait_beauty::{composition, unification, NativeArithmetic};
use anyhow::{ensure, Context, Result};

const HEADER: &str = "\nstruct StreamAddress {tile:vec4u, windows:array<vec4i,16>}\n@group(0) @binding(16) var<uniform> stream:StreamAddress;\n";
const REQUESTS: &str = "\n@group(0) @binding(17) var<storage,read_write> stream_requests:array<vec2u>;\nfn stream_record(q:vec2i,xy:vec2i,tap:u32)->vec4f {let local=vec2u(xy)-stream.tile.xy;stream_requests[(local.y*stream.tile.z+local.x)*5u+tap]=vec2u(q);return vec4f(0.);}\n";

pub fn actual_shader_sources() -> Result<Vec<(&'static str, String)>> {
    let sources = composition::shader_sources_with_arithmetic(
        wgpu::TextureFormat::Rgba32Float,
        NativeArithmetic::CanonicalSse41,
    )?;
    shader_sources_from_components(
        &sources,
        &unification::shader_source_with_arithmetic(wgpu::TextureFormat::Rgba32Float, NativeArithmetic::CanonicalSse41)?,
    )
}

/// `components` is the actual canonical CompositionPass source list, not raw approximations.
/// The second component is the actual production unification module.
pub fn shader_sources_from_components(
    components: &[(&str, String)],
    unify: &str,
) -> Result<Vec<(&'static str, String)>> {
    let mut out = Vec::new();
    let guarded = unification::with_face_guard_entries(unify);
    for (name, entries) in MODULES {
        let base = if *name == "copy" {
            COPY
        } else if *name == "unification" {
            guarded.as_str()
        } else {
            components
                .iter()
                .find(|(n, _)| n == name)
                .context("missing production stream shader component")?
                .1
                .as_str()
        };
        for entry in *entries {
            ensure!(
                base.contains(&format!("fn {entry}(")),
                "production shader entry drift: {name}/{entry}"
            );
        }
        // SkinWindow already addresses both checkpoint inputs independently.
        if *name == "skin_texture" {
            out.push((*name, base.to_owned()));
            continue;
        }
        let sidecar = match *name {
            "prepare" | "exit" => Some("sample_mask"),
            "unification" | "surface" => Some("semantic"),
            _ => None,
        };
        if let Some(function) = sidecar {
            let gather = sparse(base, function, true, *name == "prepare")?;
            out.push((
                match *name {
                    "prepare" => "prepare_gather",
                    "exit" => "exit_gather",
                    "surface" => "surface_semantic_gather",
                    _ => "semantic_gather",
                },
                address(&gather)?,
            ));
        }
        out.push((
            *name,
            address(&if let Some(f) = sidecar {
                sparse(base, f, false, *name == "prepare")?
            } else if *name == "frequency" {
                histogram_window(base)?
            } else {
                base.to_owned()
            })?,
        ));
    }
    Ok(out)
}

/// Reinitialize the same integer histogram at the first global output x.
/// Every bin, weight and floating accumulation stays the production expression.
fn histogram_window(base: &str) -> Result<String> {
    let range=function_range(base,"surface")?;
    let mut source=base[range.clone()].to_owned();
    for (old,new) in [
        ("let segments=(p.size.x+31u)/32u;", "let segments=(stream.tile.z+31u)/32u;"),
        ("let y=i32(id.x/segments);if u32(y)>=p.size.y {return;}", "let y=i32(stream.tile.y+id.x/segments);if u32(y)>=stream.tile.y+stream.tile.w {return;}"),
        ("let first=i32((id.x%segments)*32u);let last=min(first+32,i32(p.size.x));", "let first=i32(stream.tile.x+(id.x%segments)*32u);let last=min(first+32,i32(stream.tile.x+stream.tile.z));"),
    ] {
        ensure!(source.matches(old).count()==1,"HLF histogram production loop drift: {old}");
        source=source.replace(old,new);
    }
    let mut module=base.to_owned();module.replace_range(range,&source);Ok(module)
}

const COPY:&str="@group(0) @binding(0) var original:texture_2d<f32>;\n@group(0) @binding(1) var<uniform> p:vec4u;\n@group(0) @binding(2) var output_image:texture_storage_2d<rgba32float,write>;\n@compute @workgroup_size(8,8) fn copy(@builtin(global_invocation_id) id:vec3u) {if any(id.xy>=p.xy) {return;}textureStore(output_image,vec2i(id.xy),textureLoad(original,vec2i(id.xy),0));}";
pub const MODULES: &[(&str, &[&str])] = &[
    ("copy", &["copy"]),
    (
        "prepare",
        &["prepare", "hessian", "blemish", "pouch_box", "pouch"],
    ),
    ("surface", &["finish_byte"]),
    ("unification", &["unify", "unify_face", "unify_guarded", "unify_face_guarded"]),
    (
        "frequency",
        &[
            "resize_byte",
            "triangular",
            "surface",
            "mean_rows",
            "mean_finish",
            "reconstruct_byte",
            "combine_byte",
            "extract_face_roi",
            "surface_joint_rgb_1d",
            "reconstruct_face_roi",
            "composite_face_roi",
            "combine_face_and_body",
        ],
    ),
    ("skin_texture", &[
        "gather_area", "simple_gauss", "skin_sharp", "gray_curve", "project_overlay",
        "gather_face", "surface_axis", "gauss9_axis", "normal_face",
    ]),
    ("exit", &["finish"]),
];

/// Balanced calls rather than regex: sample coordinate expressions contain nested calls/commas.
fn calls(
    source: &str,
    function: &str,
    mut transform: impl FnMut(&[&str]) -> Result<String>,
) -> Result<String> {
    let needle = format!("{function}(");
    let mut out = String::new();
    let mut cursor = 0;
    while let Some(relative) = source[cursor..].find(&needle) {
        let start = cursor + relative;
        out.push_str(&source[cursor..start]);
        let body = start + needle.len();
        let mut depth = 0i32;
        let mut split = body;
        let mut args = Vec::new();
        let mut end = None;
        for (i, ch) in source[body..].char_indices() {
            match ch {
                '(' | '[' => depth += 1,
                ')' if depth == 0 => {
                    args.push(source[split..body + i].trim());
                    end = Some(body + i + 1);
                    break;
                }
                ')' | ']' => depth -= 1,
                ',' if depth == 0 => {
                    args.push(source[split..body + i].trim());
                    split = body + i + 1;
                }
                _ => (),
            }
        }
        cursor = end.context("unbalanced production WGSL call")?;
        out.push_str(&transform(&args)?);
    }
    out.push_str(&source[cursor..]);
    Ok(out)
}

fn function_range(source: &str, name: &str) -> Result<std::ops::Range<usize>> {
    let start = source
        .find(&format!("fn {name}("))
        .context("production sample function missing")?;
    let brace = start
        + source[start..]
            .find('{')
            .context("WGSL function body missing")?;
    let mut depth = 0;
    for (i, c) in source[brace..].char_indices() {
        if c == '{' {
            depth += 1;
        } else if c == '}' {
            depth -= 1;
            if depth == 0 {
                return Ok(start..brace + i + 1);
            }
        }
    }
    anyhow::bail!("unclosed production sample function")
}

fn sparse(base: &str, name: &str, gather: bool, occupancy: bool) -> Result<String> {
    let range = function_range(base, name)?;
    let mut tap = 0u32;
    let snippet = &base[range.clone()];
    let rewritten = if name == "semantic" {
        calls(snippet, "bank_byte", |a| {
            ensure!(a.len() == 2, "semantic sample signature drift");
            let index = tap;
            tap += 1;
            Ok(if gather {
                format!(
                    "stream_record(clamp({},vec2i(0),vec2i(p.bank.xy)-1),xy,{index}u).x",
                    a[0]
                )
            } else {
                format!("stream_bank({},xy,{index}u)", a[1])
            })
        })?
    } else {
        calls(snippet, "textureLoad", |a| {
            ensure!(a.len() == 3, "sample load signature drift");
            if a[0] != "face_mask" {
                return Ok(format!("textureLoad({})", a.join(",")));
            }
            let index = tap;
            tap += 1;
            Ok(if gather {
                format!("stream_record({},xy,{index}u)", a[1])
            } else {
                format!("textureLoad(face_mask,vec2i((xy.x-i32(stream.tile.x))*4+{index},xy.y-i32(stream.tile.y)),0)")
            })
        })?
    };
    ensure!(tap == 4, "expected four real production sample taps");
    let mut source = base.to_owned();
    source.replace_range(range, &rewritten);
    if gather {
        source.push_str(REQUESTS);
        let parameter = if name == "semantic" { "xy,0u" } else { "xy" };
        let occ = if occupancy {
            let start = base
                .find("let dims=vec2i(textureDimensions(inpaint_occupancy))")
                .context("occupancy dimensions drift")?;
            let end = start
                + base[start..]
                    .find("prepare_pixel(xy,covered);")
                    .context("occupancy consumer drift")?;
            calls(&base[start..end], "textureLoad", |a| {
                Ok(if a[0] == "inpaint_occupancy" {
                    format!("vec4u(stream_record({},xy,4u))", a[1])
                } else {
                    format!("textureLoad({})", a.join(","))
                })
            })?
        } else {
            String::new()
        };
        source.push_str(&format!("\n@compute @workgroup_size(8,8) fn gather(@builtin(global_invocation_id) id:vec3u) {{let xy=vec2i(id.xy);let ignored={name}({parameter});{occ}}}\n"));
    } else if name == "semantic" {
        source.push_str(r#"
fn stream_bank(channel:u32,xy:vec2i,tap:u32)->f32 {
    let q=vec2u(xy)-stream.tile.xy;
    let sem=channel%17u;
    let lane=(channel/17u)*3u+select(sem-3u,2u,sem==13u);
    let index=((q.y*stream.tile.z+q.x)*4u+tap)*150u+lane;
    return f32((semantic_bank[index/4u]>>((index%4u)*8u))&255u);
}
"#);
    }
    if occupancy && !gather {
        let range = function_range(&source, "prepare")?;
        let snippet = calls(&source[range.clone()], "textureLoad", |a| {
            Ok(if a[0] == "inpaint_occupancy" {
                "textureLoad(inpaint_occupancy,xy-vec2i(stream.tile.xy),0)".into()
            } else {
                format!("textureLoad({})", a.join(","))
            })
        })?;
        source.replace_range(range, &snippet);
    }
    Ok(source)
}

fn address(base: &str) -> Result<String> {
    let mut bindings = std::collections::HashMap::new();
    for line in base.lines() {
        if !line.contains(" var ") || !line.contains(":texture") {
            continue;
        }
        let marker = line.find("@binding(").context("texture binding missing")? + 9;
        let end = marker + line[marker..].find(')').context("texture binding end")?;
        let binding: u32 = line[marker..end].parse()?;
        let start = line.find(" var ").unwrap() + 5;
        let name = &line[start..start + line[start..].find(':').unwrap()];
        ensure!(binding < 16, "production binding exceeds address uniform");
        bindings.insert(name.to_owned(), binding);
    }
    let loads = calls(base, "textureLoad", |a| {
        ensure!(a.len() == 3, "unsupported production textureLoad");
        // HLF rows/means are complete global tables, always uploaded at origin zero.
        if a[0]=="statistics" {return Ok(format!("textureLoad({})",a.join(",")));}
        let b = bindings
            .get(a[0])
            .context("load texture declaration missing")?;
        Ok(format!(
            "textureLoad({},({})-stream.windows[{b}].xy,{})",
            a[0], a[1], a[2]
        ))
    })?;
    let stores = calls(&loads, "textureStore", |a| {
        ensure!(a.len() == 3, "unsupported production textureStore");
        Ok(format!(
            "textureStore({},({})-vec2i(stream.tile.xy),{})",
            a[0], a[1], a[2]
        ))
    })?;
    let dimensions = calls(&stores, "textureDimensions", |a| {
        ensure!(a.len() == 1, "unsupported mip dimensions");
        let b = bindings
            .get(a[0])
            .context("dimension texture declaration missing")?;
        Ok(format!("vec2u(stream.windows[{b}].zw)"))
    })?;
    let surface_signature="fn surface(@builtin(global_invocation_id) id:vec3u) {";
    let dimensions=dimensions.replace(surface_signature,"fn surface(@builtin(global_invocation_id) stream_id:vec3u) {let id=stream_id;");
    let signature = "@builtin(global_invocation_id) id:vec3u) {";
    ensure!(
        dimensions.contains(signature),
        "production entry signature drift"
    );
    Ok(format!("{HEADER}{}",dimensions.replace(signature,"@builtin(global_invocation_id) stream_id:vec3u) {if any(stream_id.xy>=stream.tile.zw) {return;}let id=vec3u(stream_id.xy+stream.tile.xy,stream_id.z);")))
}

#[cfg(test)]
mod tests {
    #[test]
    fn all_actual_sources_validate_and_keep_canonical_reduction() {
        for (name, source) in super::actual_shader_sources().unwrap() {
            let module = naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
            if name == "frequency" {
                assert!(source.contains("fn mean64("));
                assert!(source.contains("return fma(a,b,p.controls.w);"));
                assert!(source.contains("let segments=(stream.tile.z+31u)/32u;"));
                assert!(source.contains("textureLoad(statistics,vec2i(1,y),0)"));
                assert!(!source.contains("textureLoad(statistics,("));
                assert!(!source.contains("hlf_sse41_accum"));
            }
        }
    }
}
