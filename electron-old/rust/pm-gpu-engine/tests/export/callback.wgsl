// Test renderer only: affine source-window gather plus native SDR pack / Float final tail.
struct Params {
    full_canvas: vec4<f32>,
    origin_window: vec4<i32>,
    affine_x: vec4<f32>,
    affine_y: vec4<f32>,
    headroom: vec4<f32>,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<OUTPUT_FORMAT, write>;
@group(0) @binding(2) var<uniform> p: Params;
fn at(q: vec2<i32>) -> vec4<f32> {
    let full = clamp(q, vec2<i32>(0), vec2<i32>(p.full_canvas.xy) - 1);
    return textureLoad(source, full - p.origin_window.zw, 0);
}
fn product(a: f32, b: f32) -> f32 { return fma(a, b, 0.0); }
fn interpolate(a: vec4<f32>, b: vec4<f32>, t: f32) -> vec4<f32> {
    return fma(a, vec4<f32>(1.0 - t), vec4<f32>(0.0)) + fma(b, vec4<f32>(t), vec4<f32>(0.0));
}
fn divide(n: f32, d: f32) -> f32 {
    let q = n / d;
    return q + fma(-q, d, n) / d;
}
fn encode(v: f32) -> f32 {
    let t = max(v, 0.0);
    if t <= 0.0031308 { return t * 12.92; }
    return 1.055 * pow(t, 1.0 / 2.4) - 0.055;
}
fn decode(v: f32) -> f32 {
    let t = clamp(v, 0.0, 1.0);
    if t <= 0.04045 { return t / 12.92; }
    return pow(max((t + 0.055) / 1.055, 0.0), 2.4);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) { return; }
    let global = vec2<f32>(vec2<i32>(id.xy) + p.origin_window.xy) + 0.5;
    let uv = vec2<f32>(divide(global.x, p.full_canvas.z), divide(global.y, p.full_canvas.w));
    let raw = vec2<f32>(product(p.affine_x.x, uv.x) + product(p.affine_x.y, uv.y) + p.affine_x.z,
        product(p.affine_y.x, uv.x) + product(p.affine_y.y, uv.y) + p.affine_y.z) - 0.5;
    let q = vec2<f32>(divide(product(raw.x + 0.5, p.full_canvas.x), p.full_canvas.x),
        divide(product(raw.y + 0.5, p.full_canvas.y), p.full_canvas.y)) - 0.5;
    let base = vec2<i32>(floor(q));
    let t = q - floor(q);
    let v = interpolate(interpolate(at(base), at(base + vec2<i32>(1, 0)), t.x),
        interpolate(at(base + vec2<i32>(0, 1)), at(base + vec2<i32>(1, 1)), t.x), t.y);
    var result: vec4<f32>;
    if p.headroom.y > 0.5 {
        let scale = max(1.0, max(v.r, max(v.g, v.b)));
        let bounded = v.rgb / scale;
        let encoded = vec3<f32>(encode(bounded.r), encode(bounded.g), encode(bounded.b));
        result = vec4<f32>(clamp(vec3<f32>(decode(encoded.r), decode(encoded.g), decode(encoded.b)) * scale,
            vec3<f32>(0.0), vec3<f32>(p.headroom.x)), clamp(v.a, 0.0, 1.0));
    } else {
        result = floor(clamp(vec4<f32>(encode(v.r), encode(v.g), encode(v.b), v.a),
            vec4<f32>(0.0), vec4<f32>(1.0)) * 255.0 + 0.5) / 255.0;
    }
    textureStore(output, vec2<i32>(id.xy), result);
}
