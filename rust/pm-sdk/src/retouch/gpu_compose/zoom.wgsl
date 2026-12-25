struct Viewport {
    size: vec2u,
    canvas: vec2u,
    origin: vec2u,
    roi_count: u32,
    exact_coords: u32,
    flyaway_scale: f32,
}

@group(0) @binding(0) var<uniform> view: Viewport;
@group(0) @binding(1) var<storage, read> data: array<u32>;
@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var dst: texture_storage_2d<rgba8unorm, write>;

struct Position {
    lo: vec2i,
    weight: vec2f,
}

// Keep the subpixel part independent of the full-canvas coordinate, including at crop edges.
fn canonical_position(pixel: vec2u) -> Position {
    if view.exact_coords != 0u {
        let numerator = (pixel * 2u + vec2u(1u)) * view.size;
        let denominator = view.canvas * 2u;
        let whole = numerator / denominator;
        let rem = numerator - whole * denominator;
        let before = rem < view.canvas;
        let lo = vec2i(whole) - select(vec2i(0), vec2i(1), before);
        let fraction = select(rem - view.canvas, rem + view.canvas, before);
        return Position(lo, vec2f(fraction) / vec2f(denominator));
    }
    let coord = (vec2f(pixel) + 0.5) * (vec2f(view.size) / vec2f(view.canvas)) - 0.5;
    return Position(vec2i(floor(coord)), fract(coord));
}

fn taps(lo: vec2i, extent: vec2u) -> vec4u {
    let hi = vec2i(extent) - vec2i(1);
    let a = vec2u(clamp(lo, vec2i(0), hi));
    let b = vec2u(clamp(lo + vec2i(1), vec2i(0), hi));
    return vec4u(a.x, b.x, a.x, b.x) + vec4u(a.y, a.y, b.y, b.y) * extent.x;
}

fn bilinear(a: vec3f, b: vec3f, c: vec3f, d: vec3f, t: vec2f) -> vec3f {
    let top = a * (1.0 - t.x) + b * t.x;
    let bottom = c * (1.0 - t.x) + d * t.x;
    return top * (1.0 - t.y) + bottom * t.y;
}

fn rgb(i: u32) -> vec3f {
    return vec3f((vec3u(data[i]) >> vec3u(0u, 8u, 16u)) & vec3u(255u));
}

fn float_rgb(start: u32, i: u32) -> vec3f {
    let p = start + i * 3u;
    return bitcast<vec3f>(vec3u(data[p], data[p + 1u], data[p + 2u]));
}

fn sample_rgb(start: u32, i: vec4u, t: vec2f) -> vec3f {
    return bilinear(float_rgb(start, i.x), float_rgb(start, i.y),
                    float_rgb(start, i.z), float_rgb(start, i.w), t);
}

struct DetailOut {
    hf: vec3f,
    glint_gain: f32,
    quzhi_gain: f32,
}

fn detail(pos: Position, plane: u32) -> DetailOut {
    var hf = vec3f(0.0);
    var glint_gain = 0.0;
    var quzhi_gain = 0.0;
    let disp_scale = vec2f(view.canvas) / vec2f(view.size);
    for (var n = 0u; n < view.roi_count; n++) {
        let h = 3u * plane + n * 8u;
        let corner = vec2u(data[h], data[h + 1u]);
        let extent = vec2u(data[h + 2u], data[h + 3u]) - corner;
        let local = pos.lo - vec2i(corner);
        let center = vec2f(local) + (pos.weight + 0.5);
        if any(center < vec2f(0.0)) || any(center > vec2f(extent)) {
            continue;
        }
        let edge_flags = data[h + 4u];
        let edge = edge_flags & 0xffffu;
        let has_super_res = (edge_flags & 0x10000u) != 0u;
        let is_qyg_glint = (edge_flags & 0x20000u) != 0u;
        let is_quzhi_dark = (edge_flags & 0x40000u) != 0u;
        let disp_extent = vec2f(extent) * disp_scale;
        let disp_exceeds = max(disp_extent.x, disp_extent.y) > f32(edge);
        let need_glint = is_qyg_glint && disp_exceeds;
        let need_quzhi = is_quzhi_dark && disp_exceeds;
        if !has_super_res && !need_glint && !need_quzhi {
            continue;
        }
        let degree = bitcast<f32>(data[h + 5u]);
        let divisor = bitcast<f32>(data[h + 6u]);
        let start = data[h + 7u];
        let mask_start = start + 3u * edge * edge;
        let padded_start = mask_start + edge * edge;
        let coord = clamp(center / vec2f(extent) * f32(edge) - 0.5,
                          vec2f(0.0), vec2f(f32(edge - 1u)));
        let i = taps(vec2i(coord), vec2u(edge));
        let t = fract(coord);
        let m = vec4u(mask_start) + i;
        let mask = bitcast<vec4f>(vec4u(data[m.x], data[m.y], data[m.z], data[m.w]));
        let rows = mask.xz * (1.0 - t.x) + mask.yw * t.x;
        let alpha = clamp((rows.x * (1.0 - t.y) + rows.y * t.y) / divisor, 0.0, 1.0);
        let fine_unscaled = sample_rgb(start, i, t) * (alpha * 255.0);
        if has_super_res {
            // The zero-padded masked patch has the same fractional coordinates as the canonical image.
            let padded = taps(local + vec2i(1), extent + vec2u(2u));
            hf += fine_unscaled * degree - sample_rgb(padded_start, padded, pos.weight);
        }
        if need_glint {
            let delta_y = dot(fine_unscaled, vec3f(0.299, 0.587, 0.114));
            if delta_y < -2.0 {
                let s = clamp((-delta_y - 2.0) / 16.0, 0.0, 1.0);
                let act = s * s * (3.0 - 2.0 * s);
                glint_gain = max(glint_gain, 0.45 * act * degree);
            }
        }
        if need_quzhi {
            let delta_y = dot(fine_unscaled, vec3f(0.299, 0.587, 0.114));
            if delta_y > 4.0 {
                let s = clamp((delta_y - 4.0) / 12.0, 0.0, 1.0);
                let act = s * s * (3.0 - 2.0 * s);
                quzhi_gain = max(quzhi_gain, 0.80 * act * degree);
            }
        }
    }
    return DetailOut(hf, glint_gain, quzhi_gain);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= textureDimensions(dst)) {
        return;
    }
    let pos = canonical_position(id.xy + view.origin);
    let plane = view.size.x * view.size.y;
    let i = taps(pos.lo, view.size);
    let a = rgb(i.x);
    let b = rgb(i.y);
    let c = rgb(i.z);
    let d = rgb(i.w);
    let canon_delta = bilinear(rgb(i.x + plane) - a, rgb(i.y + plane) - b,
                               rgb(i.z + plane) - c, rgb(i.w + plane) - d, pos.weight);
    var delta = canon_delta;
    let det = detail(pos, plane);
    let hf = det.hf;
    let glint_gain = det.glint_gain;
    let quzhi_gain = det.quzhi_gain;
    let has_hf = any(hf != vec3f(0.0));
    var reference = vec3f(0.0);
    if has_hf || glint_gain > 0.0 || quzhi_gain > 0.0 {
        reference = bilinear(a, b, c, d, pos.weight);
    }
    if has_hf {
        let j = i + vec4u(2u * plane);
        let base = bilinear(rgb(j.x), rgb(j.y), rgb(j.z), rgb(j.w), pos.weight);
        delta += hf * clamp((reference + 12.0) / (base + 12.0), vec3f(0.5), vec3f(2.5));
    }
    let source = textureLoad(src, vec2i(id.xy), 0);
    let original = round(source.rgb * 255.0);
    if glint_gain > 0.0 {
        delta -= max(original - reference, vec3f(0.0)) * glint_gain;
    }
    if quzhi_gain > 0.0 {
        let clean_canon = reference + canon_delta;
        let lifted = original + delta;
        let deficit = min(max(clean_canon - lifted, vec3f(0.0)), max(reference - original, vec3f(0.0)));
        delta += deficit * quzhi_gain;
    }
    if view.flyaway_scale > 0.0 {
        let weights = vec4f(vec4u(data[i.x], data[i.y], data[i.z], data[i.w]) >> vec4u(24u)) * view.flyaway_scale;
        delta += bilinear((a - original) * weights.x, (b - original) * weights.y,
                          (c - original) * weights.z, (d - original) * weights.w, pos.weight);
    }
    let corrected = original + delta;
    // Rust round() sends positive ties up, unlike WGSL round() (ties to even).
    let quantized = clamp(floor(corrected + 0.5), vec3f(0.0), vec3f(255.0));
    textureStore(dst, vec2i(id.xy), vec4f(quantized / 255.0, source.a));
}
