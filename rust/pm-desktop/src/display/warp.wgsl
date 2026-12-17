struct Field {
    size: vec2u,
    offsets: array<vec2f>,
};
@group(0) @binding(0) var photo: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> field: Field;
@group(0) @binding(2) var result: texture_storage_2d<rgba8unorm, write>;

fn displacement(uv: vec2f) -> vec2f {
    let last = field.size - 1u;
    let p = clamp(uv * vec2f(field.size) - 0.5, vec2f(0), vec2f(last));
    let a = vec2u(p);
    let b = min(a + 1u, last);
    let f = fract(p);
    let row0 = a.y * field.size.x;
    let row1 = b.y * field.size.x;
    let x = mix(field.offsets[row0+a.x], field.offsets[row0+b.x], f.x);
    let y = mix(field.offsets[row1+a.x], field.offsets[row1+b.x], f.x);
    return mix(x, y, f.y);
}

// The SDK interpolates already encoded bytes for interactive frames, not linear sRGB samples.
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(photo);
    if any(id.xy >= size) { return; }
    let uv = (vec2f(id.xy) + 0.5) * (vec2f(1) / vec2f(size));
    let delta = displacement(uv);
    if all(abs(delta) < vec2f(1e-6)) {
        textureStore(result, id.xy, textureLoad(photo, id.xy, 0));
        return;
    }
    let p = clamp((uv + delta) * vec2f(size) - 0.5, vec2f(0), vec2f(size - 1u));
    let a = vec2u(p);
    let b = min(a + 1u, size - 1u);
    let f = fract(p);
    let top = mix(textureLoad(photo, a, 0), textureLoad(photo, vec2u(b.x,a.y), 0), f.x);
    let bot = mix(textureLoad(photo, vec2u(a.x,b.y), 0), textureLoad(photo, b, 0), f.x);
    textureStore(result, id.xy, mix(top, bot, f.y));
}
