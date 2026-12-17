// Exact DetailGuide graph in source_cache.cpp. Intermediate domains include
// the halo: only source reads repeat edges, never intermediate statistics.
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var previous: texture_2d<f32>;
@group(0) @binding(2) var output: texture_storage_2d<rgba32float, write>;

fn finite(v: f32) -> f32 {
    return select(0.0, v, abs(v) <= 65504.0);
}
fn rgb(p: vec2<i32>) -> vec3<f32> {
    return textureLoad(source, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(source)) - 1), 0).rgb;
}
fn luma(v: vec3<f32>) -> f32 {
    return v.r * 0.2126 + v.g * 0.7152 + v.b * 0.0722;
}
fn fields(p: vec2<i32>) -> vec4<f32> {
    var dark = 1.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let v = rgb(p + vec2<i32>(dx, dy));
            dark = min(dark, clamp(finite(min(v.r, min(v.g, v.b))), 0.0, 1.0));
        }
    }
    let y = clamp(finite(luma(rgb(p))), 0.0, 1.0);
    return vec4<f32>(dark, y, y * y, y * dark);
}

@compute @workgroup_size(8, 8)
fn box_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) { return; }
    let p = vec2<i32>(id.xy) - vec2<i32>(4, 8);
    var sum = vec4<f32>(0.0);
    for (var dx = -4; dx <= 4; dx++) {
        sum += fields(p + vec2<i32>(dx, 0));
    }
    textureStore(output, vec2<i32>(id.xy), sum * (1.0 / 9.0));
}

@compute @workgroup_size(8, 8)
fn coefficients(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) { return; }
    var sum = vec4<f32>(0.0);
    for (var dy = -4; dy <= 4; dy++) {
        sum += textureLoad(previous, vec2<i32>(id.xy) + vec2<i32>(0, dy + 4), 0);
    }
    let m = sum * (1.0 / 9.0);
    let variance = max(m.z - m.y * m.y, 0.0);
    let covariance = m.w - m.y * m.x;
    let a = covariance / (variance + 0.015);
    let b = m.x - a * m.y;
    textureStore(output, vec2<i32>(id.xy), vec4<f32>(a, b, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn coefficients_h(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) { return; }
    var sum = vec2<f32>(0.0);
    for (var dx = -4; dx <= 4; dx++) {
        sum += textureLoad(previous, vec2<i32>(id.xy) + vec2<i32>(dx + 4, 0), 0).rg;
    }
    textureStore(output, vec2<i32>(id.xy), vec4<f32>(sum * (1.0 / 9.0), 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn guide(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) { return; }
    var sum = vec2<f32>(0.0);
    for (var dy = -4; dy <= 4; dy++) {
        sum += textureLoad(previous, vec2<i32>(id.xy) + vec2<i32>(0, dy + 4), 0).rg;
    }
    let ab = sum * (1.0 / 9.0);
    let y = finite(luma(rgb(vec2<i32>(id.xy))));
    let dark = clamp(ab.x * clamp(y, 0.0, 1.0) + ab.y, 0.0, 1.0);
    textureStore(output, vec2<i32>(id.xy), vec4<f32>(dark, max(y, 0.0), 0.0, 0.0));
}
