struct Field {
    size: vec2u,
    _pad: vec2u,
    region_uv: vec4f,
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
    let x = mix(field.offsets[row0 + a.x], field.offsets[row0 + b.x], f.x);
    let y = mix(field.offsets[row1 + a.x], field.offsets[row1 + b.x], f.x);
    return mix(x, y, f.y);
}

fn catmull_rom_weights(t: f32) -> vec4f {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4f(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    );
}

fn sample_row(y: i32, x0: i32, x1: i32, x2: i32, x3: i32, wx: vec4f) -> vec4f {
    let uy = u32(y);
    let c0 = textureLoad(photo, vec2u(u32(x0), uy), 0);
    let c1 = textureLoad(photo, vec2u(u32(x1), uy), 0);
    let c2 = textureLoad(photo, vec2u(u32(x2), uy), 0);
    let c3 = textureLoad(photo, vec2u(u32(x3), uy), 0);
    return c0 * wx.x + c1 * wx.y + c2 * wx.z + c3 * wx.w;
}

fn sample_catmull_rom(size: vec2u, src_local_uv: vec2f) -> vec4f {
    let max_coord = vec2i(size) - vec2i(1);
    let p = src_local_uv * vec2f(size) - 0.5;
    let base = vec2i(floor(p));
    let f = fract(p);
    let wx = catmull_rom_weights(f.x);
    let wy = catmull_rom_weights(f.y);

    let x0 = clamp(base.x - 1, 0, max_coord.x);
    let x1 = clamp(base.x, 0, max_coord.x);
    let x2 = clamp(base.x + 1, 0, max_coord.x);
    let x3 = clamp(base.x + 2, 0, max_coord.x);

    let y0 = clamp(base.y - 1, 0, max_coord.y);
    let y1 = clamp(base.y, 0, max_coord.y);
    let y2 = clamp(base.y + 1, 0, max_coord.y);
    let y3 = clamp(base.y + 2, 0, max_coord.y);

    let acc = sample_row(y0, x0, x1, x2, x3, wx) * wy.x
        + sample_row(y1, x0, x1, x2, x3, wx) * wy.y
        + sample_row(y2, x0, x1, x2, x3, wx) * wy.z
        + sample_row(y3, x0, x1, x2, x3, wx) * wy.w;
    return clamp(acc, vec4f(0.0), vec4f(1.0));
}

// High-sharpness Catmull-Rom bicubic interpolation matching pm-sdk's release warp parity.
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let size = textureDimensions(photo);
    if any(id.xy >= size) { return; }
    let local_uv = (vec2f(id.xy) + 0.5) * (vec2f(1) / vec2f(size));
    let img_uv = field.region_uv.xy + local_uv * field.region_uv.zw;
    let delta = displacement(img_uv);
    if all(abs(delta) < vec2f(1e-6)) {
        textureStore(result, id.xy, textureLoad(photo, id.xy, 0));
        return;
    }
    let src_local_uv = (img_uv + delta - field.region_uv.xy) / field.region_uv.zw;
    textureStore(result, id.xy, sample_catmull_rom(size, src_local_uv));
}
