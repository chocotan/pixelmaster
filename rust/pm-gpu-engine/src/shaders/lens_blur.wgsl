// 2.5D Depth-Aware Lens Blur (Vogel golden-angle disk bokeh with foreground occlusion & cat's-eye aperture).

struct LensBlurParams {
    // x = blur_amount (0..1), y = focus_depth (0..1), z = focus_range (0.05..0.5), w = catseye (0..1)
    controls: vec4<f32>,
    // xy = tile_origin_norm, zw = tile_span_norm (inside full image [0, 1]^2)
    region: vec4<f32>,
    // x = max_radius_px, y = full_width, z = full_height, w = 0
    scale: vec4<f32>,
}

@group(0) @binding(0) var source_tex: texture_2d<f32>;
@group(0) @binding(1) var depth_tex: texture_2d<f32>;
@group(0) @binding(2) var output_tex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var<uniform> p: LensBlurParams;

fn srgb_to_lin(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(pow((v + 0.055) / 1.055, vec3<f32>(2.4)), v / 12.92, v <= vec3<f32>(0.04045));
}

fn lin_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let v = max(c, vec3<f32>(0.0));
    return clamp(select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308)), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_depth(uv: vec2<f32>) -> f32 {
    let ddims = vec2<i32>(textureDimensions(depth_tex));
    let pos = clamp(uv * vec2<f32>(ddims) - 0.5, vec2<f32>(0.0), vec2<f32>(ddims - 1));
    let lo = vec2<i32>(floor(pos));
    let hi = min(lo + vec2<i32>(1), ddims - 1);
    let t = pos - floor(pos);
    let top = mix(textureLoad(depth_tex, lo, 0).r, textureLoad(depth_tex, vec2<i32>(hi.x, lo.y), 0).r, t.x);
    let bot = mix(textureLoad(depth_tex, vec2<i32>(lo.x, hi.y), 0).r, textureLoad(depth_tex, hi, 0).r, t.x);
    return clamp(mix(top, bot, t.y), 0.0, 1.0);
}

fn coc_radius(d: f32) -> f32 {
    let dist = abs(d - p.controls.y);
    let blur_t = smoothstep(p.controls.z * 0.45, p.controls.z + 0.28, dist);
    return p.controls.x * blur_t * p.scale.x;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = textureDimensions(output_tex);
    if any(id.xy >= dims) {
        return;
    }
    let xy = vec2<i32>(id.xy);
    let idims = vec2<i32>(dims);
    let center = textureLoad(source_tex, xy, 0);
    if p.controls.x <= 1e-4 {
        textureStore(output_tex, xy, center);
        return;
    }
    let tile_uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(dims);
    let full_uv = p.region.xy + tile_uv * p.region.zw;
    let d_center = sample_depth(full_uv);
    let r_center = coc_radius(d_center);
    if r_center <= 0.35 {
        textureStore(output_tex, xy, center);
        return;
    }

    let center_lin = srgb_to_lin(center.rgb);
    let radial_vec = full_uv - vec2<f32>(0.5);
    let radial_len = length(radial_vec);
    let radial_dir = select(vec2<f32>(0.0), radial_vec / radial_len, radial_len > 1e-4);
    let catseye_clip = p.controls.w * clamp(radial_len * 1.4142135, 0.0, 1.0);

    var acc = center_lin;
    var w_sum = 1.0;
    let max_r = max(r_center, 0.5);
    let sample_count = 24u;
    let golden = 2.39996323;

    for (var i = 0u; i < sample_count; i++) {
        let frac = sqrt((f32(i) + 0.5) / f32(sample_count));
        let angle = f32(i) * golden;
        let dir = vec2<f32>(cos(angle), sin(angle));
        // Cat's-eye optical mechanical vignetting compresses outer edge circles orthogonally to image radius.
        let proj = abs(dot(dir, radial_dir));
        let cat_weight = 1.0 - smoothstep(0.65 - 0.45 * catseye_clip, 1.05 - 0.40 * catseye_clip, frac * (0.55 + 0.45 * proj));
        if catseye_clip > 0.05 && cat_weight <= 1e-3 {
            continue;
        }
        let offset = dir * (frac * max_r);
        let q = clamp(vec2<i32>(round(vec2<f32>(xy) + offset)), vec2<i32>(0), idims - 1);
        let quv = p.region.xy + ((vec2<f32>(q) + 0.5) / vec2<f32>(dims)) * p.region.zw;
        let d_tap = sample_depth(quv);
        let r_tap = coc_radius(d_tap);
        // Depth increases toward the camera. Reject taps across the focal
        // plane, reversing the direction when the foreground is defocused.
        let away = select(d_center - d_tap, d_tap - d_center, d_center > p.controls.y);
        let allow = smoothstep(-0.08, 0.04, away + 0.06);
        let tap_coc_match = clamp(r_tap / max(max_r * 0.45, 0.5), 0.15, 1.0);
        let w = mix(tap_coc_match * allow, 1.0, select(0.0, 0.85, away > 0.04)) * mix(1.0, cat_weight, select(0.0, 1.0, catseye_clip > 0.05));
        let s_lin = srgb_to_lin(textureLoad(source_tex, q, 0).rgb);
        acc += s_lin * w;
        w_sum += w;
    }

    let out_srgb = lin_to_srgb(acc / max(w_sum, 1e-6));
    textureStore(output_tex, xy, vec4<f32>(out_srgb, center.a));
}
