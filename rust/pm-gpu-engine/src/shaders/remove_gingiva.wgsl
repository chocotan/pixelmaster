// Straight RGBA throughout: alpha carries protection, not RGB coverage.
@group(0) @binding(0) var image: texture_2d<f32>;
@group(0) @binding(1) var layer: texture_2d<f32>;
@group(0) @binding(2) var<uniform> uv_rows: array<vec4f, 2>;
@group(0) @binding(3) var upper_lip: texture_2d<f32>;

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_copy(@builtin(position) p: vec4f) -> @location(0) vec4f {
    return textureLoad(image, vec2i(p.xy), 0);
}

// Texel centers are integers here. RGBA32Float need not support filtering.
fn bilinear(tex: texture_2d<f32>, point: vec2f) -> vec4f {
    let last = vec2i(textureDimensions(tex)) - vec2i(1);
    let p = clamp(point, vec2f(0.0), vec2f(last));
    let lo = vec2i(floor(p));
    let hi = min(lo + vec2i(1), last);
    let f = fract(p);
    let a = mix(textureLoad(tex, lo, 0), textureLoad(tex, vec2i(hi.x, lo.y), 0), f.x);
    let b = mix(textureLoad(tex, vec2i(lo.x, hi.y), 0), textureLoad(tex, hi, 0), f.x);
    return mix(a, b, f.y);
}

fn lip_offset(field: texture_2d<f32>, p: vec2f) -> vec2f {
    let uv = p / vec2f(textureDimensions(image));
    return bilinear(field, uv * vec2f(textureDimensions(field)) - 0.5).xy;
}

// 0x94: accumulate the minimum over all available face masks.
fn cutout(p: vec2f, oral_point: vec2f) -> vec4f {
    let src = textureLoad(image, vec2i(p), 0);
    let uv = vec4f(oral_point / vec2f(textureDimensions(image)), 1.0, 0.0);
    let roi = vec2f(dot(uv_rows[0], uv), dot(uv_rows[1], uv));
    let green = bilinear(layer, roi * vec2f(textureDimensions(layer)) - 0.5).g;
    return vec4f(src.rgb, min(src.a, 1.0 - green));
}

@fragment
fn fs_cutout(@builtin(position) p: vec4f) -> @location(0) vec4f {
    return cutout(p.xy, p.xy);
}

@fragment
fn fs_cutout_lip(@builtin(position) p: vec4f) -> @location(0) vec4f {
    return cutout(p.xy, p.xy + lip_offset(upper_lip, p.xy));
}

struct MeshVertex {
    @builtin(position) position: vec4f,
    @location(0) source: vec2f,
    @location(1) nose_lip: vec2f,
}

@vertex
fn vs_mesh(@location(0) destination: vec2f, @location(1) source: vec2f,
           @location(2) nose_lip: vec2f) -> MeshVertex {
    let clip = destination * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
    return MeshVertex(vec4f(clip, 0.0, 1.0), source, nose_lip);
}

// 0x3f: combine the two inner Catmull-Rom taps per axis. Keep both signed lobes.
fn bicubic(b: vec2f) -> vec4f {
    let p = floor(b - 0.5);
    let t = b - (p + 0.5);
    let w0 = t * (-0.5 + t * (1.0 - 0.5 * t));
    let w1 = 1.0 + t * t * (-2.5 + 1.5 * t);
    let w2 = t * (0.5 + t * (2.0 - 1.5 * t));
    let w3 = t * t * (-0.5 + 0.5 * t);
    let inner = w1 + w2;
    let mid = p + w2 / inner;
    let x = vec3f(p.x - 1.0, mid.x, p.x + 2.0);
    let y = vec3f(p.y - 1.0, mid.y, p.y + 2.0);
    let wx = vec3f(w0.x, inner.x, w3.x);
    let wy = vec3f(w0.y, inner.y, w3.y);
    var rgba = vec4f(0.0);
    for (var j = 0; j < 3; j++) {
        for (var i = 0; i < 3; i++) {
            rgba += bilinear(image, vec2f(x[i], y[j])) * wx[i] * wy[j];
        }
    }
    return rgba;
}

@fragment
fn fs_upper_lip(@builtin(position) p: vec4f) -> @location(0) vec4f {
    let offset = lip_offset(layer, p.xy);
    if all(offset == vec2f(0.0)) { return textureLoad(image, vec2i(p.xy), 0); }
    return bicubic(p.xy + offset);
}

@fragment
fn fs_reshape(v: MeshVertex) -> @location(0) vec4f {
    let size = vec2f(textureDimensions(image));
    let dst = v.position.xy / size;
    let margin = vec2f(2.49) - abs(4.98 * (v.source - 0.5));
    let edge = clamp(min(margin.x, margin.y), 0.0, 1.0);
    // The native subnasale can lie above the visible base of the nose.
    // Start at the midpoint of the gap in destination space, reach full
    // travel at the source lip and interpolate coordinates, never two colours.
    let src_height = v.nose_lip.x;
    let dst_height = v.nose_lip.y;
    if dst_height <= 0.0 { return textureLoad(image, vec2i(v.position.xy), 0); }
    var keep = edge;
    if src_height < 1.0 {
        keep *= smoothstep(0.0, (1.0 - src_height) + dst_height, dst_height);
    }
    let uv = dst + (v.source - dst) * keep;
    return bicubic(uv * size);
}

// 0x95: retain the original alpha even for translucent input.
@fragment
fn fs_backfill(@builtin(position) p: vec4f) -> @location(0) vec4f {
    let warped = textureLoad(image, vec2i(p.xy), 0);
    let base = textureLoad(layer, vec2i(p.xy), 0);
    if warped.a == 0.0 || all(warped.rgb == base.rgb) { return base; }
    return vec4f(mix(base.rgb, warped.rgb, warped.a), base.a);
}
