// graph/detail.h denoised_channel/dehazed_luma/native_dehaze_channel.
struct Params {
    luminance_amount: f32,
    chroma_amount: f32,
    luminance_detail: f32,
    luminance_contrast: f32,
    color_detail: f32,
    color_smoothness: f32,
    dehaze: f32,
    tone_high_ev: f32,
    input_origin: vec2<u32>,
    padding: vec2<u32>,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var detail_guide: texture_2d<f32>;
// RG = (full_x + .5, full_y + .5) / full_size; B = local_value(9).
@group(0) @binding(2) var source_fields: texture_2d<f32>;
@group(0) @binding(3) var output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<uniform> params: Params;
@group(0) @binding(5) var local_grid: texture_2d_array<f32>;

fn finite(v: vec3<f32>) -> vec3<f32> {
    return select(vec3<f32>(0.0), v, abs(v) <= vec3<f32>(65504.0));
}
fn unit(v: f32) -> f32 {
    let t = clamp(v, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
fn unit3(v: vec3<f32>) -> vec3<f32> {
    let t = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
    return t * t * (3.0 - 2.0 * t);
}
fn luma(v: vec3<f32>) -> f32 {
    return v.r * 0.2126 + v.g * 0.7152 + v.b * 0.0722;
}
fn product(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return fma(a, b, vec3<f32>(0.0));
}
// Same positive-f32 Halide log/exp lowering used by S1, preserving polynomial order.
fn halide_pow(value: vec3<f32>, power: f32) -> vec3<f32> {
    let bits = bitcast<vec3<i32>>(select(value, vec3<f32>(1.0), value == vec3<f32>(0.0)));
    let mantissa = bits & vec3<i32>(0x007fffff);
    let bias = vec3<i32>(127) - (mantissa >> vec3<u32>(22u));
    let exponent = (bits >> vec3<u32>(23u)) - bias;
    let reduced = bitcast<vec3<f32>>(mantissa | (bias << vec3<u32>(23u))) - 1.0;
    let r2 = product(reduced, reduced);
    var even = vec3<f32>(0.05111976432738144643);
    var odd = vec3<f32>(-0.11793923497136414580);
    even = product(even, r2) + 0.14971993724699017569;
    odd = product(odd, r2) - 0.16862004708254804686;
    even = product(even, r2) + 0.19980668101718729313;
    odd = product(odd, r2) - 0.24991211576292837737;
    even = product(even, r2) + 0.33333435275479328386;
    odd = product(odd, r2) - 0.50000106292873236491;
    even = product(even, r2) + 1.0;
    odd = product(odd, r2);
    let logarithm = (odd + product(vec3<f32>(exponent), vec3<f32>(0.6931471805599453))) + product(even, reduced);
    let full = product(logarithm, vec3<f32>(power));
    let k = floor(product(logarithm, vec3<f32>(power * 1.4426950408889634)));
    let x = full - product(k, vec3<f32>(0.6931471805599453));
    let x2 = product(x, x);
    even = vec3<f32>(0.00031965933071842413);
    odd = vec3<f32>(0.00119156835564003744);
    even = product(even, x2) + 0.00848988645943932717;
    odd = product(odd, x2) + 0.04160188091348320655;
    even = product(even, x2) + 0.16667983794100929562;
    odd = product(odd, x2) + 0.49999899033463041098;
    even = product(even, x2) + 1.0;
    odd = product(odd, x2) + 1.0;
    let scale = bitcast<vec3<f32>>((vec3<i32>(k) + vec3<i32>(127)) << vec3<u32>(23u));
    return select(product(product(even, x) + odd, scale), vec3<f32>(0.0), value == vec3<f32>(0.0));
}
fn linear_to_srgb(v: vec3<f32>) -> vec3<f32> {
    let value = max(v, vec3<f32>(0.0));
    return select(1.055 * halide_pow(value, 1.0 / 2.4) - 0.055, value * 12.92,
        value <= vec3<f32>(0.0031308));
}
fn srgb_to_linear(v: vec3<f32>) -> vec3<f32> {
    let value = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(halide_pow((value + 0.055) / 1.055, 2.4), value / 12.92,
        value <= vec3<f32>(0.04045));
}
fn sample_rgb(p: vec2<i32>) -> vec3<f32> {
    // Caller supplies the full S1 neighborhood, including crop/warp evaluation.
    return textureLoad(source, p, 0).rgb;
}
fn neighbors(p: vec2<i32>, radius: i32) -> vec3<f32> {
    return ((sample_rgb(p - vec2<i32>(radius, 0)) + sample_rgb(p + vec2<i32>(radius, 0)))
        + sample_rgb(p - vec2<i32>(0, radius))) + sample_rgb(p + vec2<i32>(0, radius));
}
fn neighbor_luma(p: vec2<i32>, radius: i32) -> f32 {
    return ((luma(sample_rgb(p - vec2<i32>(radius, 0))) + luma(sample_rgb(p + vec2<i32>(radius, 0))))
        + luma(sample_rgb(p - vec2<i32>(0, radius)))) + luma(sample_rgb(p + vec2<i32>(0, radius)));
}
fn guide_load(p: vec2<i32>) -> f32 {
    return textureLoad(detail_guide, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(detail_guide)) - 1), 0).r;
}
fn guide_dark(uv: vec2<f32>) -> f32 {
    let p = uv * vec2<f32>(textureDimensions(detail_guide)) - 0.5;
    let base = vec2<i32>(floor(p));
    let f = p - floor(p);
    let top = mix(guide_load(base), guide_load(base + vec2<i32>(1, 0)), f.x);
    let bottom = mix(guide_load(base + vec2<i32>(0, 1)), guide_load(base + vec2<i32>(1, 1)), f.x);
    return clamp(finite(vec3<f32>(mix(top, bottom, f.y))).x, 0.0, 1.0);
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) { return; }
    let p = vec2<i32>(id.xy + params.input_origin);
    let center = textureLoad(source, p, 0);
    let y = luma(center.rgb);
    // Preserve Halide's cross_blur_luma addition order (center first).
    let fine = ((((y * 4.0 + luma(sample_rgb(p - vec2<i32>(1, 0))))
        + luma(sample_rgb(p + vec2<i32>(1, 0))))
        + luma(sample_rgb(p - vec2<i32>(0, 1))))
        + luma(sample_rgb(p + vec2<i32>(0, 1)))) * 0.125;
    let edge = abs(y - fine);
    let gate = 1.0 - unit((edge - 0.012) / (0.080 * (1.5 - clamp(params.luminance_detail / 100.0, 0.0, 1.0))));
    let y_mix = clamp(params.luminance_amount / 100.0, 0.0, 1.0) * 0.85 * gate
        * (1.0 - clamp(params.luminance_contrast / 100.0, 0.0, 1.0) * unit(edge / 0.080));
    let filtered_y = mix(y, fine, y_mix);
    let spread = clamp((params.color_smoothness - 50.0) / 50.0, 0.0, 1.0);
    let reference = mix(neighbors(p, 1) * 0.25, neighbors(p, 4) * 0.25, spread);
    let reference_y = mix(neighbor_luma(p, 1) * 0.25, neighbor_luma(p, 4) * 0.25, spread);
    let chroma = center.rgb - y;
    let reference_chroma = reference - reference_y;
    let base_mix = clamp(params.chroma_amount / 100.0, 0.0, 1.0) * 0.90
        * (0.5 + min(params.color_smoothness / 100.0, 0.5));
    let c_mix = clamp(base_mix * (1.0 + (0.5 - params.color_detail / 100.0)
        * unit3(abs(chroma - reference_chroma) / 0.10)), vec3<f32>(0.0), vec3<f32>(1.0));
    let denoised = max(finite(filtered_y + mix(chroma, reference_chroma, c_mix)), vec3<f32>(0.0));
    let fields = textureLoad(source_fields, vec2<i32>(id.xy), 0).rgb;
    var local = finite(vec3<f32>(fields.b)).x;
    if any(fields.rg < vec2f(0.0)) || any(fields.rg > vec2f(1.0)) {
        local = 0.0;
    } else if params.padding.x != 0u {
        let size = vec2i(textureDimensions(local_grid));
        let pos = clamp(fields.rg * vec2f(size) - 0.5, vec2f(0.0), vec2f(size - 1));
        let lo = vec2i(floor(pos));
        let hi = min(lo + 1, size - 1);
        let t = fract(pos);
        let top = mix(textureLoad(local_grid, lo, 2, 0).g, textureLoad(local_grid, vec2i(hi.x, lo.y), 2, 0).g, t.x);
        let bottom = mix(textureLoad(local_grid, vec2i(lo.x, hi.y), 2, 0).g, textureLoad(local_grid, hi, 2, 0).g, t.x);
        local = finite(vec3f(mix(top, bottom, t.y))).x;
    }
    let amount = clamp(params.dehaze + local, -100.0, 100.0);
    let w = clamp(amount / 100.0, -1.0, 1.0);
    var result = denoised;
    if abs(w) > 0.00001 {
        let dark = linear_to_srgb(vec3<f32>(guide_dark(fields.rg))).x;
        let positive_t = max(0.25, 1.0 - 0.72 * w * dark);
        let haze_alpha = clamp((-w) * 0.55 * (0.35 + 0.65 * dark), 0.0, 0.75);
        let negative_denom = 1.0 / max(1.0 - haze_alpha, 0.25);
        let denom = select(negative_denom, positive_t, w > 0.0);
        let high = halide_pow(vec3<f32>(2.0), clamp(params.tone_high_ev, -8.0, 4.0));
        let air = clamp(linear_to_srgb(high), vec3<f32>(0.72), vec3<f32>(0.96));
        let v = max(finite(denoised), vec3<f32>(0.0));
        let encoded = linear_to_srgb(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)));
        let recovered = clamp((encoded - air) / max(denom, 0.25) + air, vec3<f32>(0.0), vec3<f32>(1.0));
        result = max(finite(select(srgb_to_linear(recovered), v, v > vec3<f32>(1.0))), vec3<f32>(0.0));
    }
    textureStore(output, vec2<i32>(id.xy), vec4<f32>(result, center.a));
}
