// HeadNarrow (222): old and new are distinct, full-canvas RGBA32F fields.
@group(0) @binding(0) var previous: texture_2d<f32>;
@group(0) @binding(1) var layer: texture_2d<f32>;

struct MeshVertex {
    @builtin(position) position: vec4f,
    @location(0) source: vec2f,
}

@vertex
fn vs_mesh(@location(0) destination: vec2f, @location(1) source: vec2f) -> MeshVertex {
    let clip = destination * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
    return MeshVertex(vec4f(clip, 0.0, 1.0), source);
}

fn bilinear(uv: vec2f) -> vec2f {
    let size = vec2f(textureDimensions(previous));
    let p = clamp(uv * size - 0.5, vec2f(0.0), size - 1.0);
    let lo = vec2i(floor(p));
    let hi = min(lo + vec2i(1), vec2i(size) - vec2i(1));
    let t = fract(p);
    let a = textureLoad(previous, lo, 0).rg;
    let b = textureLoad(previous, vec2i(hi.x, lo.y), 0).rg;
    let c = textureLoad(previous, vec2i(lo.x, hi.y), 0).rg;
    let d = textureLoad(previous, hi, 0).rg;
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

fn compose(pixel: vec2f, q: vec2f, delta: vec2f) -> vec4f {
    let old = textureLoad(previous, vec2i(pixel), 0);
    if all(delta == vec2f(0.0)) { return old; }
    return vec4f(bilinear(q + delta) + delta, old.ba);
}

@fragment
fn fs_compose(v: MeshVertex) -> @location(0) vec4f {
    let q = v.position.xy / vec2f(textureDimensions(previous));
    let margin = vec2f(2.49) - abs(4.98 * (v.source - 0.5));
    let edge = clamp(min(margin.x, margin.y), 0.0, 1.0);
    let b = q + (v.source - q) * edge;
    let old = textureLoad(previous, vec2i(v.position.xy), 0);
    return vec4f(bilinear(b) + b - q, old.ba);
}

@vertex
fn vs_full(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let xy = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_after(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    let q = pos.xy / vec2f(textureDimensions(previous));
    return compose(pos.xy, q, textureLoad(layer, vec2i(pos.xy), 0).rg);
}
