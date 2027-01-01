// Denoise each channel and apply luminance-guided dehazing.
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
// Match the S1 positive-f32 log and exp polynomials and their evaluation order.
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
    return select(1.055 * positive_pow_approx(value, 1.0 / 2.4) - 0.055, value * 12.92,
        value <= vec3<f32>(0.0031308));
}
fn srgb_to_linear(v: vec3<f32>) -> vec3<f32> {
    let value = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(positive_pow_approx((value + 0.055) / 1.055, 2.4), value / 12.92,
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
fn green_laplacian_at(p: vec2<i32>) -> f32 {
    let g0 = sample_rgb(p).g;
    let sum = sample_rgb(p - vec2<i32>(1, 0)).g
        + sample_rgb(p + vec2<i32>(1, 0)).g
        + sample_rgb(p - vec2<i32>(0, 1)).g
        + sample_rgb(p + vec2<i32>(0, 1)).g;
    return sum - 4.0 * g0;
}
fn defringe_gauss_weight(offset: i32) -> f32 {
    let a = abs(offset);
    if a == 0 {
        return 1.0;
    }
    if a == 1 {
        return 0.85;
    }
    return 0.52;
}
fn apply_longitudinal_defringe(p: vec2<i32>, center_rgb: vec3<f32>, amount_raw: u32) -> vec3<f32> {
    let amount = clamp(f32(amount_raw) / 10000.0, 0.0, 1.0);
    if amount <= 1e-4 {
        return center_rgb;
    }
    let center_lap = green_laplacian_at(p);
    var weight_sum = 0.0;
    var weight_sq_sum = 0.0;
    var first = vec4<f32>(0.0);
    var gg_ll_gl = vec3<f32>(0.0);
    var red_sums = vec3<f32>(0.0);
    var blue_sums = vec3<f32>(0.0);
    // 5x5 Gaussian window (max sample offset +/-3 <= DENOISE_HALO = 4).
    for (var dy = -2; dy <= 2; dy++) {
        let wy = defringe_gauss_weight(dy);
        for (var dx = -2; dx <= 2; dx++) {
            let w = defringe_gauss_weight(dx) * wy;
            let q = p + vec2<i32>(dx, dy);
            let s = sample_rgb(q);
            let lap = green_laplacian_at(q);
            let d = vec4<f32>(s.g, lap, s.r, s.b)
                - vec4<f32>(center_rgb.g, center_lap, center_rgb.r, center_rgb.b);
            weight_sum += w;
            weight_sq_sum += w * w;
            first += w * d;
            gg_ll_gl += w * vec3<f32>(d.x * d.x, d.y * d.y, d.x * d.y);
            red_sums += w * vec3<f32>(d.x * d.z, d.y * d.z, d.z * d.z);
            blue_sums += w * vec3<f32>(d.x * d.w, d.y * d.w, d.w * d.w);
        }
    }
    let inv_w = 1.0 / max(weight_sum, 1e-12);
    let mean_g = first.x * inv_w;
    let mean_l = first.y * inv_w;
    let green_level = center_rgb.g + mean_g;
    let floor_v = 0.02 * (max(green_level, 0.0) + 0.002);
    let eps = floor_v * floor_v;
    let a11 = max(gg_ll_gl.x * inv_w - mean_g * mean_g, 0.0) + eps;
    let a22 = max(gg_ll_gl.y * inv_w - mean_l * mean_l, 0.0) + 1e-4 * eps;
    let cov_gl = gg_ll_gl.z * inv_w - mean_g * mean_l;
    let det = max(a11 * a22 - cov_gl * cov_gl, 1e-30);
    let samples = (weight_sum * weight_sum) / max(weight_sq_sum, 1e-12);

    // Fit R and B against (G, laplacian(G)): c measures chromatic defocus vs green.
    let cov_gr = red_sums.x * inv_w - mean_g * (first.z * inv_w);
    let cov_lr = red_sums.y * inv_w - mean_l * (first.z * inv_w);
    let var_rr = max(red_sums.z * inv_w - (first.z * inv_w) * (first.z * inv_w), 0.0);
    let a_r = (cov_gr * a22 - cov_lr * cov_gl) / det;
    let c_r = (a11 * cov_lr - cov_gl * cov_gr) / det;
    let b_r = (first.z * inv_w) - a_r * mean_g - c_r * mean_l;
    let res_r = max(var_rr - a_r * cov_gr - c_r * cov_lr, 1e-20);
    let se_r = sqrt(res_r * (a11 / det) / max(samples, 1.0));
    let sig_r = unit((abs(c_r) / max(se_r, 1e-20) - 3.0) / 3.0);

    let cov_gb = blue_sums.x * inv_w - mean_g * (first.w * inv_w);
    let cov_lb = blue_sums.y * inv_w - mean_l * (first.w * inv_w);
    let var_bb = max(blue_sums.z * inv_w - (first.w * inv_w) * (first.w * inv_w), 0.0);
    let a_b = (cov_gb * a22 - cov_lb * cov_gl) / det;
    let c_b = (a11 * cov_lb - cov_gl * cov_gb) / det;
    let b_b = (first.w * inv_w) - a_b * mean_g - c_b * mean_l;
    let res_b = max(var_bb - a_b * cov_gb - c_b * cov_lb, 1e-20);
    let se_b = sqrt(res_b * (a11 / det) / max(samples, 1.0));
    let sig_b = unit((abs(c_b) / max(se_b, 1e-20) - 3.0) / 3.0);

    let red_no_c = center_rgb.r + b_r - c_r * center_lap;
    let blue_no_c = center_rgb.b + b_b - c_b * center_lap;
    let g_pos = max(center_rgb.g, 0.0) + 0.002;
    let obs = vec2<f32>(
        log2((max(center_rgb.r, 0.0) + 0.002) / g_pos),
        log2((max(center_rgb.b, 0.0) + 0.002) / g_pos),
    );
    let fitted = vec2<f32>(
        log2((max(red_no_c, 0.0) + 0.002) / g_pos),
        log2((max(blue_no_c, 0.0) + 0.002) / g_pos),
    );
    let kept = clamp(dot(obs, fitted) / max(dot(obs, obs), 1e-12), 0.0, 1.0);
    // Protect warm/skin/light hues in [-105 deg, +15 deg] with a 20 deg smoothstep ramp.
    let hue_deg = atan2(obs.y, obs.x) * 57.2957795;
    let warm = unit((hue_deg - (-105.0 - 20.0)) / 20.0) * (1.0 - unit((hue_deg - 15.0) / 20.0));
    let strength = max(sig_r, sig_b) * (1.0 - warm) * amount;
    let scale = 1.0 - strength * (1.0 - kept);
    var out = center_rgb;
    if scale < 1.0 {
        let chroma = obs * scale;
        out.r = g_pos * exp2(chroma.x) - 0.002;
        out.b = g_pos * exp2(chroma.y) - 0.002;
    }
    return out;
}
@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if any(id.xy >= textureDimensions(output)) { return; }
    let p = vec2<i32>(id.xy + params.input_origin);
    var center = textureLoad(source, p, 0);
    if params.padding.y != 0u {
        center = vec4<f32>(apply_longitudinal_defringe(p, center.rgb, params.padding.y), center.a);
    }
    let y = luma(center.rgb);
    // Accumulate the cross-shaped luma blur from the center outward.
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
        let high = positive_pow_approx(vec3<f32>(2.0), clamp(params.tone_high_ev, -8.0, 4.0));
        let air = clamp(linear_to_srgb(high), vec3<f32>(0.72), vec3<f32>(0.96));
        let v = max(finite(denoised), vec3<f32>(0.0));
        let encoded = linear_to_srgb(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)));
        let recovered = clamp((encoded - air) / max(denom, 0.25) + air, vec3<f32>(0.0), vec3<f32>(1.0));
        result = max(finite(select(srgb_to_linear(recovered), v, v > vec3<f32>(1.0))), vec3<f32>(0.0));
    }
    textureStore(output, vec2<i32>(id.xy), vec4<f32>(result, center.a));
}
