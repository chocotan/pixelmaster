// The consumer is substituted into production S1; all coordinates and tap calls are shared.
struct TapBounds {
    min_x: atomic<i32>, min_y: atomic<i32>, max_x: atomic<i32>, max_y: atomic<i32>,
    taps: atomic<u32>, escaped: atomic<u32>, pad0: u32, pad1: u32,
}
@group(0) @binding(6) var<storage, read_write> tap_bounds: TapBounds;
var<private> tap_min: vec2<i32>;
var<private> tap_max: vec2<i32>;
var<private> tap_count: u32;
var<private> escaped_count: u32;
fn source_at(p: vec2<i32>) -> vec4<f32> {
    let whole = clamp(p, vec2<i32>(0), vec2<i32>(params.mip_window.xy) - 1);
    tap_min = min(tap_min, whole);
    tap_max = max(tap_max, whole);
    tap_count += 1u;
    let local = whole - vec2<i32>(params.mip_window.zw);
    if any(local < vec2<i32>(0)) || any(local >= vec2<i32>(params.render_window.zw)) {
        escaped_count += 1u;
    }
    return vec4<f32>(0.0);
}
@compute @workgroup_size(8, 8)
fn bounds_main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    if any(invocation.xy >= vec2<u32>(params.render_window.xy)) { return; }
    tap_min = vec2<i32>(2147483647); tap_max = vec2<i32>(-1);
    tap_count = 0u; escaped_count = 0u;
    _ = sample_geometry(coordinates(invocation.xy));
    atomicMin(&tap_bounds.min_x, tap_min.x); atomicMin(&tap_bounds.min_y, tap_min.y);
    atomicMax(&tap_bounds.max_x, tap_max.x); atomicMax(&tap_bounds.max_y, tap_max.y);
    atomicAdd(&tap_bounds.taps, tap_count); atomicAdd(&tap_bounds.escaped, escaped_count);
}
