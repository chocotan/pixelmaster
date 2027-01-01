// Standalone defaults preserve the public source-only shader interface.
// WarpBuild specializes every value from pm_render_contract::gpu_abi.
override ROWS_PER_FACE: u32 = 64u;
override HEADER_ROWS: u32 = 4u;
override ROWS_PER_OP: u32 = 2u;
override MAX_OPS: u32 = 28u;
override SENTINEL_THRESHOLD: f32 = -5.0;
override OP_SCALE: f32 = 1.0;
override OP_PUSH: f32 = 2.0;
override SCALE_CLAMP: f32 = 0.25;
override PUSH_UV_CLAMP: f32 = 0.40;
override PROTECT_ELLIPSES: u32 = 7u;
override PROTECT_SOFT: u32 = 8u;
override SOFT_STRENGTH: f32 = 0.65;

struct Params {
    source: vec2<u32>, size: vec2<u32>, grid: vec2<u32>, origin: vec2<u32>,
    count: u32, row_pairs: u32, pad: vec2<u32>,
}
// FaceInfo uses eight scalar words. A vec3 pad would force a 48-byte stride.
struct FaceInfo { bounds: vec4<f32>, count: u32, a: u32, b: u32, c: u32 }
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> anchors: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> faces: array<FaceInfo>;
@group(0) @binding(3) var<storage, read_write> field: array<vec2<f32>>;
fn finite(v: f32) -> f32 { return select(0.0, v, v == v && abs(v) <= 65504.0); }
fn anchor(row: u32) -> vec4<f32> {
    let v = anchors[min(row, max(p.count, 1u) - 1u)];
    return vec4<f32>(finite(v.x), finite(v.y), finite(v.z), finite(v.w));
}
fn div_exact(a: f32, b: f32) -> f32 {
    let q = a/b;
    return q + fma(-q,b,a)/b;
}
fn div2(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(div_exact(a.x,b.x),div_exact(a.y,b.y));
}
fn smooth01(v: f32) -> f32 { let t = clamp(v, 0.0, 1.0); return t*t*(3.0-2.0*t); }
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.size) { return; }
    let g = div2((vec2<f32>(id.xy + p.origin) + vec2<f32>(0.5)) * vec2<f32>(p.source), vec2<f32>(p.grid));
    var displacement = vec2<f32>(0.0);
    let table_count = (p.count + ROWS_PER_FACE - 1u) / ROWS_PER_FACE;
    for (var f = 0u; f < table_count; f++) {
        if faces[f].count >= 3u { displacement += mode_a(f, g); }
    }
    var state = g;
    for (var f = 0u; f < table_count; f++) { state = mode_b(f, state); }
    let sw = vec2<f32>(p.source);
    let minimum = min(sw.x, sw.y);
    let border = min(min(g.x, sw.x-1.0-g.x), min(g.y, sw.y-1.0-g.y));
    let edge = smooth01(div_exact(border,max(min(16.0, minimum*0.015), 1.0)));
    let raw = vec2<f32>(finite(state.x-g.x), finite(state.y-g.y))*edge;
    let scale = min(1.0, div_exact(max(minimum*0.12, 2.0),max(length(raw), 0.0001)));
    field[id.y*p.row_pairs + id.x] = displacement + raw*scale;
}
