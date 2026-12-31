// Halide tone_color.cpp: sampled_luma/fine_luma/guide_luma/guide_base_luma.
struct Params { input_origin: vec2<u32>, has_repair: u32, emit_support: u32 }
@group(0) @binding(0) var sampled_halo: texture_2d<f32>;
@group(0) @binding(1) var geometry_core: texture_2d<f32>;
@group(0) @binding(2) var source_guide: texture_2d<f32>;
@group(0) @binding(3) var repair_coverage: texture_2d<f32>;
@group(0) @binding(4) var detail: texture_storage_2d<rgba32float, write>;
@group(0) @binding(5) var support: texture_storage_2d<rgba32float, write>;
@group(0) @binding(6) var<uniform> params: Params;

fn finite(v: f32) -> f32 { return select(0.0, v, abs(v) <= 65504.0); }
fn sampled_luma(p: vec2<i32>) -> f32 {
    let v = textureLoad(sampled_halo, p, 0).rgb;
    return v.r * 0.2126 + v.g * 0.7152 + v.b * 0.0722;
}
fn guide_load(p: vec2<i32>) -> f32 {
    let limit = vec2<i32>(textureDimensions(source_guide)) - vec2<i32>(1);
    return textureLoad(source_guide, clamp(p, vec2<i32>(0), limit), 0).g;
}
fn guide_sample(position: vec2<f32>, offset: vec2<i32>) -> f32 {
    // Offsets are source-guide texels, never output pixels or normalized UVs.
    let p = position + vec2<f32>(offset);
    let base = vec2<i32>(floor(p));
    let fraction = p - floor(p);
    let top = mix(guide_load(base), guide_load(base + vec2<i32>(1, 0)), fraction.x);
    let bottom = mix(guide_load(base + vec2<i32>(0, 1)), guide_load(base + vec2<i32>(1, 1)), fraction.x);
    return finite(mix(top, bottom, fraction.y));
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(detail)) { return; }
    let p = vec2<i32>(id.xy + params.input_origin);
    let center = sampled_luma(p);
    let left = sampled_luma(p + vec2<i32>(-1, 0));
    let right = sampled_luma(p + vec2<i32>(1, 0));
    let up = sampled_luma(p + vec2<i32>(0, -1));
    let down = sampled_luma(p + vec2<i32>(0, 1));
    let fine = ((((center * 4.0 + left) + right) + up) + down) / 8.0;
    let uv = textureLoad(geometry_core, vec2<i32>(id.xy), 0).rg;
    let guide_position = uv * vec2<f32>(textureDimensions(source_guide)) - 0.5;
    let guide_luma = guide_sample(guide_position, vec2<i32>(0));
    let lc = log2(max(guide_luma, 1e-4));
    var base = guide_luma * 4.0;
    var weight_sum = 4.0;
    let offsets = array<vec2<i32>, 8>(
        vec2<i32>(-3, 0), vec2<i32>(3, 0), vec2<i32>(0, -3), vec2<i32>(0, 3),
        vec2<i32>(-6, 0), vec2<i32>(6, 0), vec2<i32>(0, -6), vec2<i32>(0, 6),
    );
    for (var i = 0u; i < 8u; i = i + 1u) {
        let s = guide_sample(guide_position, offsets[i]);
        let ln = log2(max(s, 1e-4));
        let w = pow(1.0 - smoothstep(2.0, 3.5, abs(lc - ln)), 8.0);
        base += s * w;
        weight_sum += w;
    }
    textureStore(detail, vec2<i32>(id.xy), vec4<f32>(center, fine, guide_luma, base / max(weight_sum, 1e-4)));
    if params.emit_support != 0u {
        let gradient = abs(right - left) + abs(down - up);
        var repair = 0.0;
        if params.has_repair != 0u {
            repair = finite(textureLoad(repair_coverage, vec2<i32>(id.xy), 0).r);
        }
        textureStore(support, vec2<i32>(id.xy), vec4<f32>(gradient, repair, 0.0, 0.0));
    }
}
