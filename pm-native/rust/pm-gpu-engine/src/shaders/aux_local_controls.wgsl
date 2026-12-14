// Exact coverage/normalization graph from runtime/local_controls.h.
struct Params { ai: vec4<u32>, custom: vec4<u32>, output: vec4<u32> }
struct Record { mask: u32, semantic: u32, values: array<f32, 12> }
@group(0) @binding(0) var<storage, read> ai_bytes: array<u32>;
@group(0) @binding(1) var<storage, read> custom_bytes: array<u32>;
@group(0) @binding(2) var<storage, read> records: array<Record>;
@group(0) @binding(3) var<uniform> p: Params;
@group(0) @binding(4) var controls: texture_storage_2d_array<rgba32float, write>;
@group(0) @binding(5) var weight_image: texture_storage_2d<rgba32float, write>;

fn byte_at(index: u32, custom: bool) -> f32 {
    var word = 0u;
    if custom { word = custom_bytes[index / 4u]; }
    else { word = ai_bytes[index / 4u]; }
    return f32((word >> ((index % 4u) * 8u)) & 255u) / 255.0;
}
fn position(pixel: vec2<u32>, size: vec2<u32>) -> vec2<f32> {
    // Residual correction avoids approximate GPU division shifting pixel centers.
    let numerator = (vec2<f32>(pixel) + 0.5) * vec2<f32>(size);
    let divisor = vec2<f32>(p.output.xy);
    let q = numerator / divisor;
    let quotient = q + fma(-q, divisor, numerator) / divisor;
    return clamp(quotient - 0.5, vec2<f32>(0.0), vec2<f32>(size) - 1.0);
}
fn sample_channel(pixel: vec2<u32>, channel: u32, custom: bool) -> f32 {
    var size = p.ai.xyz;
    if custom { size = p.custom.xyz; }
    if channel >= size.z { return 0.0; }
    let xy = position(pixel, size.xy);
    let lo = vec2<u32>(floor(xy));
    let hi = min(lo + vec2<u32>(1u), size.xy - vec2<u32>(1u));
    let t = xy - floor(xy);
    let a = byte_at((lo.y * size.x + lo.x) * size.z + channel, custom);
    let b = byte_at((lo.y * size.x + hi.x) * size.z + channel, custom);
    let c = byte_at((hi.y * size.x + lo.x) * size.z + channel, custom);
    let d = byte_at((hi.y * size.x + hi.x) * size.z + channel, custom);
    let top = a * (1.0 - t.x) + b * t.x;
    let bottom = c * (1.0 - t.x) + d * t.x;
    return top * (1.0 - t.y) + bottom * t.y;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= p.output.xy) { return; }
    var values: array<f32, 12>;
    var weight = 0.0;
    for (var i = 0u; i < p.output.z; i++) {
        let record = records[i];
        // The host also sends records used only by the local curve/HSL pass.
        var has_control = false;
        for (var c = 0u; c < 12u; c++) {
            has_control = has_control || abs(record.values[c]) > 1.1920929e-7;
        }
        if !has_control { continue; }
        var coverage = 0.0;
        if record.mask == 1u && record.semantic < p.ai.w {
            for (var person = 0u; person < 4u; person++) {
                coverage = max(coverage, sample_channel(id.xy, person * p.ai.w + record.semantic, false));
            }
        } else if record.mask == 2u && record.semantic == 0u && p.ai.z == 68u {
            coverage = sample_channel(id.xy, 11u, false);
        } else if record.mask >= 3u && record.mask <= 6u && record.semantic < p.ai.w {
            coverage = sample_channel(id.xy, (record.mask - 3u) * p.ai.w + record.semantic, false);
        } else if record.mask >= 7u && record.mask <= 14u && record.semantic == 0u && p.custom.w != 0u {
            coverage = sample_channel(id.xy, record.mask - 7u, true);
        }
        coverage = clamp(coverage, 0.0, 1.0);
        weight += coverage;
        for (var c = 0u; c < 12u; c++) { values[c] += record.values[c] * coverage; }
    }
    let denominator = max(1.0, weight);
    for (var layer = 0u; layer < 3u; layer++) {
        let c = layer * 4u;
        textureStore(controls, vec2<i32>(id.xy), i32(layer),
            vec4<f32>(values[c], values[c+1u], values[c+2u], values[c+3u]) / denominator);
    }
    textureStore(weight_image, vec2<i32>(id.xy), vec4<f32>(min(weight, 1.0), 0.0, 0.0, 0.0));
}
