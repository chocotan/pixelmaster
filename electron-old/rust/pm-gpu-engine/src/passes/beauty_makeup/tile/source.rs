use super::super::{production_shader_from_components, shader_source, MakeupBoundary};
/// Actual complete source submitted by MakeupTileFactory (all five entry points).
pub fn tile_shader_source(boundary: MakeupBoundary) -> String {
    tile_shader_from_components(boundary, shader_source())
}
/// Disk-loaded components use the same production builder; only addressing and
/// full-canvas dimensions change. No second copy of any image arithmetic exists.
pub fn tile_shader_from_components(boundary: MakeupBoundary, components: &str) -> String {
    let mut source = components.to_owned();
    for (from, to) in [
        ("textureDimensions(source)", "vec2u(tile.canvas.xy)"),
        (
            "textureLoad(source,clamp(xy,vec2i(0),vec2i(vec2u(tile.canvas.xy))-1),0)",
            "textureLoad(source,tile_source_xy(xy),0)",
        ),
        (
            "textureLoad(source,xy,0)",
            "textureLoad(source,tile_source_xy(xy),0)",
        ),
        (
            "textureLoad(geometry,clamp(xy,vec2i(0),vec2i(vec2u(tile.canvas.xy))-1),0)",
            "textureLoad(geometry,tile_source_xy(xy),0)",
        ),
        (
            "textureLoad(geometry,xy,0)",
            "textureLoad(geometry,tile_source_xy(xy),0)",
        ),
        (
            "catchlight_raw(vec2i(id.xy))",
            "catchlight_raw(vec2i(id.xy)+tile.detect.xy)",
        ),
        (
            "f32(min(size.x,size.y))/1024.",
            "f32(min(tile.canvas.x,tile.canvas.y))/1024.",
        ),
        (
            "clamp(vec2i(id.xy)+vec2i(d*step,0),vec2i(0),vec2i(size)-1)",
            "tile_raw_xy(vec2i(id.xy)+tile.horizontal.xy+vec2i(d*step,0))",
        ),
        (
            "clamp(xy+vec2i(0,d*step),vec2i(0),vec2i(size)-1)",
            "tile_horizontal_xy(xy+vec2i(0,d*step))",
        ),
        ("let xy=vec2i(id.xy)", "let xy=vec2i(id.xy)+tile.core.xy"),
        (
            "textureStore(output,xy,",
            "textureStore(output,vec2i(id.xy),",
        ),
        (
            "textureStore(checkpoint,xy,",
            "textureStore(checkpoint,vec2i(id.xy),",
        ),
    ] {
        assert!(
            source.contains(from),
            "S6 production addressing changed: {from}"
        );
        source = source.replace(from, to);
    }
    // Function-local variables avoid dynamic indexing of by-value array temporaries
    // in NVIDIA's backend; values and iteration order remain production-exact.
    for name in ["offsets", "cardinal", "diagonal"] {
        source = source.replace(&format!("let {name}=array"), &format!("var {name}=array"));
    }
    source.push_str("\nstruct TileWindow {canvas:vec4i,source:vec4i,detect:vec4i,horizontal:vec4i,core:vec4i,render:vec4i,mip:vec4i}\n\
        @group(0) @binding(22) var<uniform> tile:TileWindow;\n\
        fn tile_global_xy(xy:vec2i)->vec2i {return clamp(xy,vec2i(0),tile.canvas.xy-1);}\n\
        fn tile_source_xy(xy:vec2i)->vec2i {return tile_global_xy(xy)-tile.source.xy;}\n\
        fn tile_raw_xy(xy:vec2i)->vec2i {return tile_global_xy(xy)-tile.detect.xy;}\n\
        fn tile_horizontal_xy(xy:vec2i)->vec2i {return tile_global_xy(xy)-tile.horizontal.xy;}\n");
    production_shader_from_components(boundary, &source)
}
