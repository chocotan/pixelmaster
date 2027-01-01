// Port of tone_color.cpp:77-368. Input is the selected linear source mip.
struct Params {
    full_canvas: vec4<f32>,
    tile_scale: vec4<f32>,
    crop_x: vec4<f32>,
    crop_y: vec4<f32>, // w: normalized 222 field + Catmull9
    lens_leg: vec4<f32>,
    effects: vec4<f32>,
    resources: vec4<f32>,
    reserved: vec4<f32>, // x: torso background protection, zw: inverse full extent
    halo_fields: vec4<f32>,
    mip_window: vec4<f32>,
    render_window: vec4<f32>,
}
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var warp: texture_2d<f32>;
// R = person union, G = background hint, B = enclosed object.
// A is a nearest-sampled policy tag (mapped 0, receding 128, silhouette 255).
@group(0) @binding(4) var person_mask: texture_2d<f32>;
@group(0) @binding(5) var source_fields: texture_storage_2d<rgba32float, write>;
struct OpticalLut {
    flags: u32,
    auto_crop_scale: f32,
    optical_center_px: vec2<f32>,
    inv_r_dist_px: f32,
    r_max_dist: f32,
    inv_r_vig_px: f32,
    r_max_vig: f32,
    tangential: vec2<f32>,
    _pad: vec2<f32>,
    distortion_scale: array<f32, 256>,
    tca_r_scale: array<f32, 256>,
    tca_b_scale: array<f32, 256>,
    vignette_gain: array<f32, 256>,
}
@group(0) @binding(7) var<storage, read> optical_lut: OpticalLut;

fn finite4(v: vec4<f32>) -> vec4<f32> {
    return select(vec4<f32>(0.0), v, abs(v) <= vec4<f32>(65504.0));
}
fn smooth_unit(v: f32) -> f32 {
    let t = clamp(v, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}
fn native_divide(n:vec2<f32>,d:vec2<f32>)->vec2<f32> {
    let q=n/d;return q+fma(-q,d,n)/d;
}
fn cubic(v: f32) -> f32 { return (v * v - 1.0) * v; }
fn source_at(p: vec2<i32>) -> vec4<f32> {
    let whole = clamp(p, vec2<i32>(0), vec2<i32>(params.mip_window.xy) - 1);
    return textureLoad(source, whole - vec2<i32>(params.mip_window.zw), 0);
}
@group(0) @binding(8) var source_linear: sampler;
fn filtered_tap(p: vec2<f32>) -> vec4<f32> {
    let whole = clamp(p, vec2<f32>(0.0), params.mip_window.xy - 1.0);
    let local = whole - params.mip_window.zw + 0.5;
    return textureSampleLevel(source, source_linear, local / params.render_window.zw, 0.0);
}
fn bilinear(p: vec2<f32>) -> vec4<f32> {
    let i = vec2<i32>(floor(p));
    let t = p - floor(p);
    return mix(mix(source_at(i), source_at(i + vec2<i32>(1, 0)), t.x),
               mix(source_at(i + vec2<i32>(0, 1)), source_at(i + vec2<i32>(1, 1)), t.x), t.y);
}
fn weights(t: f32) -> vec4<f32> {
    return alpha_weights(t);
}
// Runtime +0 preserves Native SSE rounding when drivers fold constant-zero FMA.
fn alpha_product(a: f32, b: f32) -> f32 { return fma(a, b, params.halo_fields.w); }
fn alpha_weights(t: f32) -> vec4<f32> {
    let t2 = alpha_product(t, t);
    let half_t = alpha_product(0.5, t);
    let three_halves_t = alpha_product(1.5, t);
    return vec4<f32>(alpha_product(t, -0.5 + alpha_product(t, 1.0 - half_t)),
        1.0 + alpha_product(t2, -2.5 + three_halves_t),
        alpha_product(t, 0.5 + alpha_product(t, 2.0 - three_halves_t)),
        alpha_product(t2, -0.5 + half_t));
}
fn catmull(p: vec2<f32>) -> vec4<f32> {
    let i = vec2<i32>(floor(p));
    let wx = weights(p.x - floor(p.x));
    let wy = weights(p.y - floor(p.y));
    let ax = alpha_weights(p.x - floor(p.x));
    let ay = alpha_weights(p.y - floor(p.y));
    var result = vec4<f32>(0.0);
    var alpha = 0.0;
    for (var row = 0; row < 4; row++) {
        let y = i.y + row - 1;
        let a = source_at(vec2<i32>(i.x - 1, y));
        let b = source_at(vec2<i32>(i.x, y));
        let c = source_at(vec2<i32>(i.x + 1, y));
        let d = source_at(vec2<i32>(i.x + 2, y));
        // The pinned SSE4.1 sampler rounds each RGB product, as for alpha below.
        let r = fma(a,vec4f(wx.x),vec4f(0.)) + fma(b,vec4f(wx.y),vec4f(0.))
              + fma(c,vec4f(wx.z),vec4f(0.)) + fma(d,vec4f(wx.w),vec4f(0.));
        result += fma(r,vec4f(wy[row]),vec4f(0.));
        let ar = alpha_product(a.a, ax.x) + alpha_product(b.a, ax.y)
               + alpha_product(c.a, ax.z) + alpha_product(d.a, ax.w);
        alpha += alpha_product(ar, ay[row]);
    }
    return max(vec4<f32>(result.rgb, alpha), vec4<f32>(0.0));
}
// p is already in whole-mip texel indices (uv * N - 0.5).
fn catmull9(p: vec2<f32>) -> vec4<f32> {
    let i = floor(p);
    let wx = weights(p.x - i.x);
    let wy = weights(p.y - i.y);
    let xw = vec3<f32>(wx.x, wx.y + wx.z, wx.w);
    let yw = vec3<f32>(wy.x, wy.y + wy.z, wy.w);
    let xs = vec3<f32>(i.x - 1.0, i.x + wx.z / xw.y, i.x + 2.0);
    let ys = vec3<f32>(i.y - 1.0, i.y + wy.z / yw.y, i.y + 2.0);
    var result = vec4<f32>(0.0);
    for (var y = 0; y < 3; y++) {
        for (var x = 0; x < 3; x++) {
            let tap = vec2<f32>(xs[x], ys[y]);
            // The filterable pipeline specializes this call. Bounds always visit all four texels.
            result += bilinear(tap) * (xw[x] * yw[y]);
        }
    }
    return max(result, vec4<f32>(0.0));
}
fn warp_at(p: vec2<i32>) -> vec2<f32> {
    return textureLoad(warp, clamp(p, vec2<i32>(0), vec2<i32>(textureDimensions(warp)) - 1), 0).xy;
}
fn displacement(p: vec2<f32>) -> vec2<f32> {
    let i = vec2<i32>(floor(p));
    let t = p - floor(p);
    let v = mix(mix(warp_at(i), warp_at(i + vec2<i32>(1, 0)), t.x),
                mix(warp_at(i + vec2<i32>(0, 1)), warp_at(i + vec2<i32>(1, 1)), t.x), t.y);
    return finite4(vec4<f32>(v, 0.0, 0.0)).xy;
}
fn sample_optical_dist(r_norm: f32) -> f32 {
    let u = clamp(r_norm / max(optical_lut.r_max_dist, 1e-20), 0.0, 1.0) * 255.0;
    let i0 = min(u32(floor(u)), 255u);
    let i1 = min(i0 + 1u, 255u);
    let t = u - f32(i0);
    let a = optical_lut.distortion_scale[i0];
    return a + (optical_lut.distortion_scale[i1] - a) * t;
}
fn sample_optical_tca_r(r_norm: f32) -> f32 {
    let u = clamp(r_norm / max(optical_lut.r_max_dist, 1e-20), 0.0, 1.0) * 255.0;
    let i0 = min(u32(floor(u)), 255u);
    let i1 = min(i0 + 1u, 255u);
    let t = u - f32(i0);
    let a = optical_lut.tca_r_scale[i0];
    return a + (optical_lut.tca_r_scale[i1] - a) * t;
}
fn sample_optical_tca_b(r_norm: f32) -> f32 {
    let u = clamp(r_norm / max(optical_lut.r_max_dist, 1e-20), 0.0, 1.0) * 255.0;
    let i0 = min(u32(floor(u)), 255u);
    let i1 = min(i0 + 1u, 255u);
    let t = u - f32(i0);
    let a = optical_lut.tca_b_scale[i0];
    return a + (optical_lut.tca_b_scale[i1] - a) * t;
}
fn sample_optical_vig(r_norm: f32) -> f32 {
    let u = clamp(r_norm / max(optical_lut.r_max_vig, 1e-20), 0.0, 1.0) * 255.0;
    let i0 = min(u32(floor(u)), 255u);
    let i1 = min(i0 + 1u, 255u);
    let t = u - f32(i0);
    let a = optical_lut.vignette_gain[i0];
    return a + (optical_lut.vignette_gain[i1] - a) * t;
}
// Both addresses are after optical projection. Never interpolate the address
// across a foreground edge: that drags background lines through the subject.
struct RevealedSurface {
    origin: vec2<f32>,
    // In semantic texels. A zero vector needs no new background.
    motion: vec2<f32>,
}
struct GeometrySample {
    mapped: vec4<f32>,
    stationary: vec4<f32>,
    background: f32,
    revealed: RevealedSurface,
}
fn surface_coverage(p: vec2<f32>, carry_enclosed: bool) -> f32 {
    let cell = (p + 0.5) * params.resources.xy - 0.5;
    let lo = vec2<i32>(floor(cell));
    let f = fract(cell);
    let last = vec2<i32>(textureDimensions(person_mask)) - 1;
    var coverage = 0.0;
    for (var i = 0; i < 4; i++) {
        let corner = vec2<i32>(i & 1, i >> 1);
        let w = select(1.0 - f, f, corner > vec2<i32>(0));
        let mask = textureLoad(person_mask, clamp(lo + corner, vec2<i32>(0), last), 0);
        coverage += select(mask.r, max(mask.r, mask.b), carry_enclosed) * w.x * w.y;
    }
    return coverage;
}
fn moving_coverage(p: vec2<f32>) -> f32 {
    return surface_coverage(p, true);
}
fn reconstruction_at(p: vec2<f32>) -> f32 {
    let cell = vec2<i32>(floor((p + 0.5) * params.resources.xy));
    let last = vec2<i32>(textureDimensions(person_mask)) - 1;
    return textureLoad(person_mask, clamp(cell, vec2<i32>(0), last), 0).a;
}

// An inward edit never needs to import a distant background stripe. Keep the
// visible exterior in place, and extend just the narrow transition abutting
// the old silhouette over the newly revealed pixels.
fn receding_edge(base: vec2<f32>, moved: vec2<f32>, original: f32, source: f32) -> vec2<f32> {
    if original < 0.5 { return base; }
    if source >= 0.5 { return moved; }
    var inside = base;
    var outside = moved;
    for (var i = 0; i < 8; i++) {
        let mid = mix(inside, outside, 0.5);
        if surface_coverage(mid, false) > 0.5 {
            inside = mid;
        } else {
            outside = mid;
        }
    }
    return outside;
}

fn surface_pixel(p: vec2<f32>) -> vec4<f32> {
    return bilinear(native_divide(fma(p+0.5, params.mip_window.xy, vec2<f32>(0.0)), params.full_canvas.xy) - 0.5);
}

fn color_distance(a: vec3<f32>, b: vec3<f32>) -> f32 {
    return length(a - b) / max(0.04, length(a) + length(b));
}

// A single sample on the old contour can smear clothing or an isolated line
// across the entire reveal. Find a coherent patch on the exterior side of
// the boundary. All tap addresses depend only on geometry and coverage, so
// the source-window bounds pass visits exactly the same source pixels.
fn adjacent_background(edge: vec2<f32>, surface: RevealedSurface, fallback: vec4<f32>) -> vec4<f32> {
    let normal = normalize(surface.motion);
    let tangent = vec2<f32>(-normal.y, normal.x);
    // Estimate one stationary patch for the whole reveal. Tying its size to
    // the local displacement would move the witnesses while dragging.
    let extent = vec2f(textureDimensions(person_mask));
    let reach = max(4.0, min(extent.x, extent.y) / 32.0);
    // A single bright or dark stripe can dominate the nearest sample.
    // Estimate the local mean and variance, then reject isolated colors
    // continuously. Sample positions stay fixed between the two passes.
    var color = fallback.rgb;
    var variance = 0.0;
    var count = 0.0;
    for (var pass_index = 0u; pass_index < 2u; pass_index++) {
        var total = vec3f(0.0);
        var weight = 0.0;
        var norm2 = 0.0;
        for (var i = 0u; i < 21u; i++) {
            let outward = 0.25 + 0.6 * f32(i / 7u);
            let across = 0.5 * (f32(i % 7u) - 3.0);
            let delta = normal * outward + tangent * across;
            let p = edge + delta * reach / params.resources.xy;
            if all(p >= vec2f(0.0)) && all(p < params.full_canvas.xy) && surface_coverage(p, false) < 0.15 {
                let tap = surface_pixel(p);
                if tap.a > 0.99 {
                    var w = 1.0;
                    if pass_index != 0u {
                        let residual = tap.rgb - color;
                        let relative = dot(residual, residual) / max(0.0001, variance * 0.125);
                        let cauchy = 1.0 / (1.0 + relative);
                        w = cauchy * cauchy;
                    }
                    total += w * tap.rgb;
                    norm2 += w * dot(tap.rgb, tap.rgb);
                    weight += w;
                }
            }
        }
        if weight > 0.0 {
            color = total / weight;
            variance = max(0.0, norm2 / weight - dot(color, color));
        }
        if pass_index == 0u { count = weight; }
    }
    let prior = surface_pixel(surface.origin);
    let near = surface_pixel(edge + normal * 3.0 / params.resources.xy);
    if count == 0.0 || prior.a < 0.99 { return fallback; }
    // A soft semantic edge may include already visible texture. Preserve it
    // at its exact old address if it still agrees with the exterior material.
    let stable = min(color_distance(prior.rgb, near.rgb), color_distance(prior.rgb, color));
    if surface_coverage(surface.origin, false) < 0.99 && stable < 0.12 {
        return prior;
    }
    // The interior of the gap needs background estimation. At the moving
    // edge carry the original transition with the garment instead of covering
    // its antialiased contour with the surrounding mean.
    let travel = length(surface.motion);
    let from_edge = length((edge - surface.origin) * params.resources.xy);
    let contour = smoothstep(0.0, 1.0, from_edge / max(travel, 1e-4));
    let surface_color = mix(color, fallback.rgb, contour);
    return vec4f(mix(prior.rgb, surface_color, smoothstep(0.0, 1.0, travel)), fallback.a);
}
// A receding silhouette uncovers pixels absent from the photograph. Restrict
// their support to the immediately adjacent background instead of importing a
// distant line or leaving a copy of the original hair in the newly open space.
fn uncovered_background(base: vec2<f32>, moved: vec2<f32>) -> vec2<f32> {
    let flow = (moved - base) * params.resources.xy;
    let sideways = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), abs(flow.y) >= abs(flow.x));
    // Look along the vacated row (column for a horizontal edit) first. This
    // continues a background stripe through an object which touched it.
    let step = sideways / params.resources.xy;
    let max_span = 0.125 * dot(vec2<f32>(textureDimensions(person_mask)), sideways);
    let span = min(max_span, max(8.0, 4.0 * length(flow)));
    var radius = 2.0;
    var previous = 0.0;
    for (var i = 0; i < 10; i++) {
        let dist = min(span, radius);
        let left = base - step * dist;
        let right = base + step * dist;
        let a = all(left >= vec2<f32>(0.0)) && moving_coverage(left) < 0.04;
        let b = all(right < params.full_canvas.xy) && moving_coverage(right) < 0.04;
        if a || b {
            let dir = select(step, -step, a);
            var low = previous;
            var high = dist;
            for (var j = 0; j < 4; j++) {
                let mid = (low + high) * 0.5;
                if moving_coverage(base + dir * mid) > 0.04 { low = mid; } else { high = mid; }
            }
            let candidate = base + dir * (high + min(7.0, 1.5 + 0.25 * high));
            if all(candidate >= vec2<f32>(0.0)) && all(candidate < params.full_canvas.xy)
                && moving_coverage(candidate) < 0.04 {
                return candidate;
            }
            return base + dir * high;
        }
        if dist >= span { break; }
        previous = dist;
        radius *= 1.8;
    }
    var inside = base;
    var outside = moved;
    for (var i = 0; i < 7; i++) {
        let mid = mix(inside, outside, 0.5);
        if moving_coverage(mid) > 0.15 {
            inside = mid;
        } else {
            outside = mid;
        }
    }
    let distance = length((moved - outside) * params.resources.xy);
    let t = min(1.0, 4.0 / max(distance, 0.001));
    return mix(outside, moved, t);
}
fn coordinates(pixel: vec2<u32>) -> GeometrySample {
    let full = params.full_canvas.xy;
    let global = vec2<f32>(pixel) + params.tile_scale.xy + 0.5;
    // Undo a discrete turn/flip on the half-integer canvas centers first.
    // Reflecting rounded UVs instead can change a bilinear tap by one code.
    let swapped = params.crop_x.x == 0.0 && params.crop_y.y == 0.0;
    var base: vec2<f32>;
    if swapped || (params.crop_x.y == 0.0 && params.crop_y.x == 0.0) {
        let canvas = select(params.full_canvas.zw, params.full_canvas.wz, swapped);
        let center = select(global, global.yx, swapped);
        let span = vec2<f32>(params.crop_x.x + params.crop_x.y, params.crop_y.x + params.crop_y.y);
        let origin = vec2<f32>(params.crop_x.z, params.crop_y.z) + min(span, vec2<f32>(0.0));
        let oriented = select(center, canvas - center, span < vec2<f32>(0.0));
        base = native_divide(fma(oriented, abs(span), vec2<f32>(0.0)), canvas) + origin - 0.5;
    } else {
        let uv = native_divide(global, params.full_canvas.zw);
        base = vec2<f32>(dot(params.crop_x.xy, uv) + params.crop_x.z,
                         dot(params.crop_y.xy, uv) + params.crop_y.z) - 0.5;
    }
    let kd = clamp(params.lens_leg.x / 100.0, -1.0, 1.0);
    // Already oriented by the crop adapter, independently of the straighten angle.
    let kv = clamp(params.lens_leg.y / 100.0, -1.0, 1.0) * 0.35;
    let kh = clamp(params.lens_leg.z / 100.0, -1.0, 1.0) * 0.35;
    var bounds = 1.0;
    if abs(kd) > 1e-4 || abs(kv) > 1e-4 || abs(kh) > 1e-4 {
        let n = (base + 0.5) * params.reserved.zw * 2.0 - 1.0;
        let denom = max(1.0 - kv * n.y - kh * n.x, 0.20);
        let persp_scale = 1.0 / (1.0 + 0.35 * (abs(kv) + abs(kh)));
        let pk = (n * persp_scale) / denom;
        let aspect = full.x / full.y;
        let a = pk * vec2<f32>(max(aspect, 1.0), max(1.0 / aspect, 1.0));
        let max_r2 = 1.0 + max(aspect * aspect, 1.0 / (aspect * aspect));
        let r2 = clamp(dot(a, a) / max(max_r2 * 0.5, 1.0), 0.0, 2.0);
        // The division model keeps d(r * radius)/dr positive through signed +100.
        let radius = (1.0 + 0.35 * max(-kd, 0.0) * r2)
                   / ((1.0 + 0.35 * max(kd, 0.0) * r2) * (1.0 + 0.25 * max(-kd, 0.0)));
        let warped = (pk * radius + 1.0) * 0.5;
        base = warped * full - 0.5;
        let feather = 1.5 / full;
        bounds = smooth_unit((warped.x + feather.x) / feather.x)
               * smooth_unit((1.0 + feather.x - warped.x) / feather.x)
               * smooth_unit((warped.y + feather.y) / feather.y)
               * smooth_unit((1.0 + feather.y - warped.y) / feather.y);
    }
    let opt_has_dist = (optical_lut.flags & 1u) != 0u;
    let opt_has_geom = opt_has_dist || abs(optical_lut.auto_crop_scale - 1.0) > 1e-6;
    if opt_has_geom {
        let p = base + 0.5;
        let dp = (p - optical_lut.optical_center_px) * optical_lut.auto_crop_scale;
        var scale = 1.0;
        if opt_has_dist {
            let r_norm = length(dp) * optical_lut.inv_r_dist_px;
            scale = sample_optical_dist(r_norm);
        }
        let warped_px = optical_lut.optical_center_px + dp * scale;
        base = warped_px - 0.5;
        let warped = warped_px / full;
        let feather = 1.5 / full;
        bounds *= smooth_unit((warped.x + feather.x) / feather.x)
                * smooth_unit((1.0 + feather.x - warped.x) / feather.x)
                * smooth_unit((warped.y + feather.y) / feather.y)
                * smooth_unit((1.0 + feather.y - warped.y) / feather.y);
    }
    let leg = clamp(params.lens_leg.w / 100.0, -1.0, 1.0);
    if abs(leg) > 1e-4 {
        let v = clamp((base.y + 0.5) / full.y, 0.0, 1.0);
        let res_min = 0.48 + 0.045 * leg;
        let res_max = 0.92 - 0.030 * leg;
        let len_inv = (res_max - res_min) / (0.92 - 0.48);
        let start_inv = res_min / 0.48;
        let end_inv = (1.0 - res_max) / (1.0 - 0.92);
        let more = (end_inv - len_inv) - 0.25 * (len_inv - start_inv);
        let less = (len_inv - start_inv) - 0.25 * more;
        let ref_less = (0.65 * 0.5 * less) / 0.92;
        var mapped: f32;
        if v < 0.48 {
            let r = v / 0.48;
            mapped = r * res_min + (0.48 * 0.48 / 0.65) * cubic(r) * ref_less;
        } else if v > 0.92 {
            let pad = 1.0 - 0.92;
            let r = (v - 0.92) / pad;
            let inv = 1.0 - r;
            mapped = inv * res_max + r + (pad * pad / 0.65) * cubic(inv) * more;
        } else {
            let seg = 0.92 - 0.48;
            let r = (v - 0.48) / seg;
            let inv = 1.0 - r;
            mapped = inv * res_min + r * res_max + (seg * seg / 0.65)
                   * (cubic(inv) * ref_less + cubic(r) * more);
        }
        base.y += (clamp(mapped, 0.0, 1.0) - v) * full.y;
    }
    let warp_p = native_divide(fma(base+0.5,vec2<f32>(textureDimensions(warp)),vec2<f32>(0.0)),full) - 0.5;
    var disp = displacement(warp_p);
    if params.crop_y.w > 0.5 { disp *= full; }
    let displaced = base + disp;
    let disp_len = length(disp);
    var stationary = vec4<f32>(base, bounds, 0.0);
    var background = 0.0;
    var revealed = RevealedSurface(base, vec2f(0.0));
    if params.reserved.x > 0.5 && disp_len > 1e-4 && all(textureDimensions(person_mask) > vec2<u32>(1u)) {
        let policy = reconstruction_at(base);
        if policy > 0.25 {
            let inward = policy < 0.75;
            let source = surface_coverage(displaced, !inward);
            let original = surface_coverage(base, !inward);
            if inward {
                background = 1.0 - smoothstep(0.45, 0.98, source);
                if original > 0.3 && source < 0.98 && original > source {
                    stationary = vec4f(receding_edge(base, displaced, original, source), bounds, 0.0);
                    revealed.motion = disp * params.resources.xy;
                }
            } else {
                background = 1.0 - smoothstep(0.45, 0.98, source);
                if original > 0.035 && source < 0.15 {
                    let exterior = uncovered_background(base, displaced);
                    stationary = vec4<f32>(mix(base, exterior, smoothstep(0.035, 0.12, original)), bounds, 0.0);
                } else if original > 0.035 {
                    background *= 1.0 - smoothstep(0.035, 0.12, original);
                }
            }
        }
    }
    if disp_len > 1e-4 && (abs(kd) > 1e-4 || opt_has_geom) {
        let final_uv = (displaced + 0.5) / full;
        let feather = 1.5 / full;
        bounds = smooth_unit((final_uv.x + feather.x) / feather.x)
               * smooth_unit((1.0 + feather.x - final_uv.x) / feather.x)
               * smooth_unit((final_uv.y + feather.y) / feather.y)
               * smooth_unit((1.0 + feather.y - final_uv.y) / feather.y);
    }
    return GeometrySample(vec4<f32>(displaced, bounds, disp_len), stationary, background, revealed);
}

fn person_mask_at(p: vec2<i32>, mask_size: vec2<i32>) -> vec2<f32> {
    return textureLoad(person_mask, clamp(p, vec2<i32>(0), mask_size - 1), 0).rg;
}
fn bg_weight_at_mip(mip_p: vec2<f32>, mask_size: vec2<i32>, mip_to_mask: vec2<f32>, has_semantic: bool) -> f32 {
    if !has_semantic { return 1.0; }
    let pos = (mip_p + 0.5) * mip_to_mask - 0.5;
    let lo = vec2<i32>(floor(pos));
    let t = pos - floor(pos);
    let top = mix(person_mask_at(lo, mask_size).r, person_mask_at(lo + vec2<i32>(1, 0), mask_size).r, t.x);
    let bot = mix(person_mask_at(lo + vec2<i32>(0, 1), mask_size).r, person_mask_at(lo + vec2<i32>(1, 1), mask_size).r, t.x);
    let person_cov = clamp(mix(top, bot, t.y), 0.0, 1.0);
    return 1.0 - person_cov;
}
// 21-tap normalized-convolution optical disc: blur(bg * (1 - alpha)) / max(eps, blur(1 - alpha)).
// All taps lie strictly within radius `bokeh`, preserving S1 source-window tap bounds.
fn bokeh_normconv_rgb(eff: vec2<f32>, disp: vec3<f32>, bokeh: f32, mask_size: vec2<i32>, mip_to_mask: vec2<f32>, has_semantic: bool) -> vec3<f32> {
    let w0 = bg_weight_at_mip(eff, mask_size, mip_to_mask, has_semantic);
    var sum_rgb = disp * w0;
    var sum_w = w0;
    // Inner ring (8 taps at 0.5 * bokeh)
    let r1 = bokeh * 0.5;
    for (var i = 0u; i < 8u; i++) {
        let ang = f32(i) * 0.7853981634;
        let q = eff + vec2<f32>(cos(ang), sin(ang)) * r1;
        let w = bg_weight_at_mip(q, mask_size, mip_to_mask, has_semantic);
        sum_rgb += bilinear(q).rgb * w;
        sum_w += w;
    }
    // Outer ring (12 taps at 1.0 * bokeh, staggered by pi/12)
    for (var i = 0u; i < 12u; i++) {
        let ang = f32(i) * 0.5235987756 + 0.2617993878;
        let q = eff + vec2<f32>(cos(ang), sin(ang)) * bokeh;
        let w = bg_weight_at_mip(q, mask_size, mip_to_mask, has_semantic);
        sum_rgb += bilinear(q).rgb * w;
        sum_w += w;
    }
    return select(disp, sum_rgb / max(sum_w, 1e-4), sum_w > 1e-4);
}
fn bokeh_normconv_ch(eff: vec2<f32>, disp: f32, c: i32, bokeh: f32, mask_size: vec2<i32>, mip_to_mask: vec2<f32>, has_semantic: bool) -> f32 {
    let w0 = bg_weight_at_mip(eff, mask_size, mip_to_mask, has_semantic);
    var sum_v = disp * w0;
    var sum_w = w0;
    let r1 = bokeh * 0.5;
    for (var i = 0u; i < 8u; i++) {
        let ang = f32(i) * 0.7853981634;
        let q = eff + vec2<f32>(cos(ang), sin(ang)) * r1;
        let w = bg_weight_at_mip(q, mask_size, mip_to_mask, has_semantic);
        sum_v += bilinear(q)[c] * w;
        sum_w += w;
    }
    for (var i = 0u; i < 12u; i++) {
        let ang = f32(i) * 0.5235987756 + 0.2617993878;
        let q = eff + vec2<f32>(cos(ang), sin(ang)) * bokeh;
        let w = bg_weight_at_mip(q, mask_size, mip_to_mask, has_semantic);
        sum_v += bilinear(q)[c] * w;
        sum_w += w;
    }
    return select(disp, sum_v / max(sum_w, 1e-4), sum_w > 1e-4);
}

fn sample_projected(coord: vec4<f32>, revealed: RevealedSurface) -> vec4<f32> {
    let sample_p = native_divide(fma(coord.xy+0.5,params.mip_window.xy,vec2<f32>(0.0)),params.full_canvas.xy) - 0.5;
    let opt_has_dist = (optical_lut.flags & 1u) != 0u;
    let opt_has_tca = (optical_lut.flags & 2u) != 0u;
    let opt_has_vig = (optical_lut.flags & 4u) != 0u;
    let opt_has_geom = opt_has_dist || abs(optical_lut.auto_crop_scale - 1.0) > 1e-6;
    var base: vec4<f32>;
    if params.crop_y.w > 0.5 && coord.w >= 0.25 {
        base = catmull9(sample_p);
    } else if opt_has_dist || coord.w >= 0.25 {
        base = catmull(sample_p);
    } else {
        base = bilinear(sample_p);
        // Only apply Catmull-Rom where the dense warp actually displaces pixels; untouched regions
        // remain identical to the identity bilinear path with a smooth transition across the boundary.
        if coord.w > 1e-4 {
            let weight = smoothstep(1e-4, 0.25, coord.w);
            if params.crop_y.w > 0.5 {
                base = mix(base, catmull9(sample_p), weight);
            } else {
                base = mix(base, catmull(sample_p), weight);
            }
        }
    }
    base = finite4(base);
    if any(revealed.motion != vec2f(0.0)) {
        base = adjacent_background(coord.xy, revealed, base);
    }
    var vig_gain = 1.0;
    if opt_has_vig {
        let vig_r = length((coord.xy + 0.5) - optical_lut.optical_center_px) * optical_lut.inv_r_vig_px;
        vig_gain = sample_optical_vig(vig_r);
    }
    if all(params.effects == vec4<f32>(0.0)) && !opt_has_tca {
        return vec4<f32>(base.rgb * vig_gain * coord.z, base.a);
    }
    let src_size = params.mip_window.xy;
    let src_min = min(src_size.x, src_size.y);
    let d = (sample_p + 0.5) / src_size - 0.5;
    let pb = clamp(params.effects.x / 100.0, 0.0, 1.0);
    let cd = clamp(params.effects.y / 100.0, 0.0, 1.0);
    let ca = clamp(params.effects.z / 100.0, -1.0, 1.0);
    let rb = clamp(params.effects.w / 100.0, 0.0, 1.0);
    let mask_size = vec2<i32>(textureDimensions(person_mask));
    let mask_p = clamp(vec2<i32>(floor((coord.xy + 0.5) * params.resources.xy)),
                       vec2<i32>(0), mask_size - 1);
    let mask = textureLoad(person_mask, mask_p, 0).rg;
    let has_semantic = mask.r > 0.01 || mask.g > 0.01;
    var bg = smooth_unit((length(d) - 0.22) / 0.38);
    if has_semantic { bg = 1.0 - clamp(mask.r, 0.0, 1.0); }
    let bokeh = pb * 0.014 * src_min * bg;
    let mip_to_mask = (params.full_canvas.xy / max(src_size, vec2<f32>(1.0))) * params.resources.xy;
    let radial = d * (rb * 0.14 * max(length(d) - 0.08, 0.0) * src_min);
    var opt_tca_r = vec2<f32>(0.0);
    var opt_tca_b = vec2<f32>(0.0);
    if opt_has_tca {
        let sensor_dp = (coord.xy + 0.5) - optical_lut.optical_center_px;
        let r_tca = length(sensor_dp) * optical_lut.inv_r_dist_px;
        let mip_scale = params.mip_window.xy / params.full_canvas.xy;
        opt_tca_r = sensor_dp * (sample_optical_tca_r(r_tca) - 1.0) * mip_scale;
        opt_tca_b = sensor_dp * (sample_optical_tca_b(r_tca) - 1.0) * mip_scale;
    }
    let lens_active = abs(clamp(params.lens_leg.x / 100.0, -1.0, 1.0)) > 1e-4
        || abs(clamp(params.lens_leg.y / 100.0, -1.0, 1.0) * 0.35) > 1e-4
        || abs(clamp(params.lens_leg.z / 100.0, -1.0, 1.0) * 0.35) > 1e-4
        || opt_has_geom
        || opt_has_vig;
    let shared_bokeh_rgb = (bokeh > 0.25) && !opt_has_tca && abs(cd * 0.025 - ca * 0.008) <= 1e-6;
    var cached_bokeh = base.rgb;
    if shared_bokeh_rgb {
        cached_bokeh = bokeh_normconv_rgb(sample_p, base.rgb, bokeh, mask_size, mip_to_mask, has_semantic);
    }
    var result = base;
    for (var c = 0; c < 3; c++) {
        let shift = select(select(0.0, cd * 0.025 - ca * 0.008, c == 2), -cd * 0.025 + ca * 0.008, c == 0);
        let disp_active = abs(shift) > 1e-6;
        let opt_tca_shift = select(select(vec2<f32>(0.0), opt_tca_b, c == 2), opt_tca_r, c == 0);
        let opt_tca_channel = opt_has_tca && c != 1;
        var eff = sample_p;
        var disp = base[c];
        if disp_active { eff += d * src_min * shift; }
        if opt_tca_channel { eff += opt_tca_shift; }
        if opt_tca_channel {
            disp = catmull(eff)[c];
        } else if disp_active {
            disp = bilinear(eff)[c];
        }
        var radial_value = disp;
        if rb > 0.001 {
            radial_value = (disp + bilinear(eff - radial * 0.333333)[c]
                + bilinear(eff - radial * 0.666667)[c] + bilinear(eff - radial)[c]) * 0.25;
        }
        var portrait_value = disp;
        if bokeh > 0.25 {
            if shared_bokeh_rgb {
                portrait_value = cached_bokeh[c];
            } else {
                portrait_value = bokeh_normconv_ch(eff, disp, c, bokeh, mask_size, mip_to_mask, has_semantic);
            }
        }
        var blurred = disp;
        if rb > 0.001 && pb > 0.001 { blurred = (portrait_value * pb + radial_value * rb) / max(pb + rb, 1e-4); }
        else if rb > 0.001 { blurred = radial_value; }
        else if pb > 0.001 { blurred = portrait_value; }
        if rb > 0.001 || pb > 0.001 || disp_active || opt_tca_channel || lens_active {
            result[c] = finite4(vec4<f32>(blurred))[0] * vig_gain * coord.z;
        }
    }
    return result;
}

fn sample_geometry(point: GeometrySample) -> vec4<f32> {
    let stationary = point.background >= 1.0;
    let coord = select(point.mapped, point.stationary, stationary);
    let motion = select(vec2f(0.0), point.revealed.motion, stationary);
    let color = sample_projected(coord, RevealedSurface(point.revealed.origin, motion));
    if point.background <= 0.0 || stationary { return color; }
    return mix(color, sample_projected(point.stationary, point.revealed), point.background);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
    let size = textureDimensions(output);
    if any(invocation.xy >= size) { return; }
    let point = coordinates(invocation.xy);
    let coord = select(point.mapped, point.stationary, point.background > 0.5);
    let halo = u32(params.halo_fields.x);
    if params.halo_fields.y > 0.5 {
        let full_fields = params.halo_fields.z > 0.5;
        let core_pixel = select(invocation.xy - vec2<u32>(halo), invocation.xy, full_fields);
        if (full_fields || all(invocation.xy >= vec2<u32>(halo))) && all(core_pixel < textureDimensions(source_fields)) {
            textureStore(source_fields, vec2<i32>(core_pixel),
                vec4<f32>((coord.xy + 0.5) * params.reserved.zw, 0.0, coord.z));
        }
    }
    textureStore(output, vec2<i32>(invocation.xy), sample_geometry(point));
}
