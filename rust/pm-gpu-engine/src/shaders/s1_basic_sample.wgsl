struct Params {
    gamma_encoded: u32,
    scale_x: f32,
    scale_y: f32,
    pad2: u32,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> params: Params;

fn product(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    return fma(a, b, vec3<f32>(0.0));
}

// Positive-f32 power via range-reduced log and exp polynomials.
// Match its split even/odd polynomial evaluation rather than device-specific pow.
fn positive_pow_approx(value: vec3<f32>, power: f32) -> vec3<f32> {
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
    // Add the exponent to the odd terms first to preserve f32 rounding.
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

fn gamma_to_linear(value: vec3<f32>) -> vec3<f32> {
    return select(positive_pow_approx((value + 0.055) / 1.055, 2.4), value / 12.92,
        value <= vec3<f32>(0.04045));
}

fn linear_to_gamma(value: vec3<f32>) -> vec3<f32> {
    return select(1.055 * positive_pow_approx(value, 1.0 / 2.4) - 0.055, value * 12.92,
        value <= vec3<f32>(0.0031308));
}

fn load_linear(point: vec2<i32>) -> vec3<f32> {
    let size = vec2<i32>(textureDimensions(source));
    var value = textureLoad(source, clamp(point, vec2<i32>(0), size - vec2<i32>(1)), 0).rgb;
    if params.gamma_encoded != 0u { value = gamma_to_linear(value); }
    return value;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let size = textureDimensions(output);
    if invocation.x >= size.x || invocation.y >= size.y { return; }
    // Host-computed f32 ratios avoid approximate device division moving pixel centers.
    let xy = (vec2<f32>(invocation.xy) + 0.5) * vec2<f32>(params.scale_x, params.scale_y) - 0.5;
    let origin = vec2<i32>(floor(xy));
    let fraction = xy - floor(xy);
    let top = mix(load_linear(origin), load_linear(origin + vec2<i32>(1, 0)), fraction.x);
    let bottom = mix(load_linear(origin + vec2<i32>(0, 1)), load_linear(origin + vec2<i32>(1, 1)), fraction.x);
    var linear = mix(top, bottom, fraction.y);
    // Discard nonfinite inputs and finite values outside the f16 range.
    linear = select(linear, vec3<f32>(0.0), abs(linear) > vec3<f32>(65504.0));
    let gamma = linear_to_gamma(max(linear, vec3<f32>(0.0)));
    let integer = floor(clamp(gamma, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5);
    textureStore(output, vec2<i32>(invocation.xy), vec4<f32>(integer / 255.0, 1.0));
}
