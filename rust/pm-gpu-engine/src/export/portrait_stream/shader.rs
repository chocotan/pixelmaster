//! Address-only lowering of the canonical production WGSL. No image arithmetic is reimplemented.
use super::{
    gpu::{ADDRESS_BINDING, REQUEST_BINDING, REQUEST_TAPS, WINDOW_COUNT},
    input::{TAP_BYTES, TAP_CHANNELS},
};
use crate::passes::portrait_beauty::{composition, unification, NativeArithmetic};
use crate::passes::shader_source::{calls, function_range, slot, tile_entries};
use anyhow::{ensure, Context, Result};
use pm_render_contract::semantics::SEMANTICS_PER_SLOT;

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
    const SEGMENTS: &str = r#"
    let segments=(stream.tile.z+31u)/32u;
    let y=i32(stream.tile.y+id.x/segments);if u32(y)>=stream.tile.y+stream.tile.w {return;}
    let first=i32(stream.tile.x+(id.x%segments)*32u);
    let last=min(first+32,i32(stream.tile.x+stream.tile.z));"#;
    Ok(slot(base, "histogram-window")?.bind(SEGMENTS))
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
                format!("textureLoad(face_mask,tile_bilinear_tap(xy,stream.tile,{index}u),0)")
            })
        })?
    };
    ensure!(tap == 4, "expected four real production sample taps");
    let mut source = [&base[..range.start], &rewritten, &base[range.end..]].concat();
    if gather {
        source.push_str(&format!(r#"
@group(0) @binding({REQUEST_BINDING}) var<storage,read_write> stream_requests:array<vec2u>;
fn stream_record(q:vec2i,xy:vec2i,tap:u32)->vec4f {{
    stream_requests[tile_index(vec2u(xy),stream.tile)*{REQUEST_TAPS}u+tap]=vec2u(q);
    return vec4f(0.);
}}
"#));
        let parameter = if name == "semantic" { "xy,0u" } else { "xy" };
        let occ = if occupancy {
            calls(slot(base, "occupancy-sample")?.body, "textureLoad", |a| {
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
        // Keep this projected three-channel layout in lockstep with input::pack_taps.
        let [face, body, neck] = TAP_CHANNELS;
        let lanes = TAP_CHANNELS.len();
        source.push_str(&format!(r#"
fn stream_bank(channel:u32,xy:vec2i,tap:u32)->f32 {{
    let sem=channel%{SEMANTICS_PER_SLOT}u;
    if sem!={face}u && sem!={body}u && sem!={neck}u {{return 0.;}}
    let lane=(channel/{SEMANTICS_PER_SLOT}u)*{lanes}u+select(select(0u,1u,sem=={body}u),2u,sem=={neck}u);
    let index=(tile_index(vec2u(xy),stream.tile)*4u+tap)*{TAP_BYTES}u+lane;
    return f32((semantic_bank[index/4u]>>((index%4u)*8u))&255u);
}}
"#));
    }
    if occupancy && !gather {
        // The prepass has already projected the occupancy coordinates.
        source = slot(&source, "occupancy-sample")?.bind(
            "let covered=textureLoad(inpaint_occupancy,tile_local(xy,stream.tile),0).r>0u;",
        );
    }
    Ok(source)
}

fn address(base: &str) -> Result<String> {
    let mut bindings = std::collections::HashMap::new();
    for line in base.lines() {
        let Some((attrs, declaration)) = line.split_once(" var ") else { continue };
        let Some((name, ty)) = declaration.split_once(':') else { continue };
        if !ty.trim_start().starts_with("texture") { continue; }
        let (_, args) = attrs.split_once("@binding(").context("texture binding missing")?;
        let (binding, _) = args.split_once(')').context("texture binding end")?;
        let binding: usize = binding.trim().parse()?;
        ensure!(binding < WINDOW_COUNT, "production binding exceeds address uniform");
        bindings.insert(name.trim(), binding);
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
            "textureStore({},tile_local({},stream.tile),{})",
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
    let body = tile_entries(&dimensions, "stream.tile")?;
    Ok(format!(r#"
struct StreamAddress {{tile:vec4u, windows:array<vec4i,{WINDOW_COUNT}>}}
@group(0) @binding({ADDRESS_BINDING}) var<uniform> stream:StreamAddress;
{body}"#))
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
