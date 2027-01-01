use super::super::{production_shader_from_components, shader_source, MakeupBoundary};

// Match MakeupTilePlan::words. Clamp in global coordinates before subtracting
// the gathered source origin; output stores always use the local dispatch ID.
const TILE_ADDRESSING: &str = r#"struct TileWindow {
    canvas:vec4i,source:vec4i,detect:vec4i,horizontal:vec4i,core:vec4i,render:vec4i,mip:vec4i
}
@group(0) @binding(22) var<uniform> tile:TileWindow;
fn canvas_size()->vec2u {return vec2u(tile.canvas.xy);}
fn canvas_xy(id:vec2u)->vec2i {return vec2i(id)+tile.core.xy;}
fn source_xy(xy:vec2i)->vec2i {return clamp(xy,vec2i(0),tile.canvas.xy-1)-tile.source.xy;}"#;

/// Actual complete source submitted by MakeupTileFactory (all three entry points).
pub fn tile_shader_source(boundary: MakeupBoundary) -> String {
    tile_shader_from_components(boundary, shader_source())
}
/// Disk-loaded components use the same production builder; only addressing and
/// full-canvas dimensions change. No second copy of any image arithmetic exists.
pub fn tile_shader_from_components(boundary: MakeupBoundary, components: &str) -> String {
    let source = crate::passes::shader_source::slot(components, "s6-addressing")
        .expect("S6 tile addressing")
        .bind(TILE_ADDRESSING);
    // Fit the generated window variant in the S6 source budget. Keep function
    // boundaries visible in driver diagnostics and leave the component files readable.
    let shader = production_shader_from_components(boundary, &source);
    let mut compact = String::with_capacity(shader.len());
    let mut width = 0;
    for line in shader.lines() {
        let code = line.split("//").next().unwrap().trim();
        if code.is_empty() { continue; }
        if width > 0 && (width + code.len() > 160 || code.starts_with("fn ")) {
            compact.push('\n');
            width = 0;
        }
        compact.push_str(code);
        compact.push(' ');
        width += code.len() + 1;
    }
    compact
}
