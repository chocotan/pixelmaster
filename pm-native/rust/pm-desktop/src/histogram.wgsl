@group(0) @binding(0) var photo: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> bins: array<atomic<u32>, 1024>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(photo);
    let step = select(2u, 4u, max(size.x, size.y) > 1024u);
    let p = id.xy * step;
    if any(p >= size) { return; }
    let rgb = vec3<u32>(round(textureLoad(photo, p, 0).rgb * 255.0));
    atomicAdd(&bins[(rgb.r * 54u + rgb.g * 183u + rgb.b * 19u) >> 8u], 1u);
    atomicAdd(&bins[256u + rgb.r], 1u);
    atomicAdd(&bins[512u + rgb.g], 1u);
    atomicAdd(&bins[768u + rgb.b], 1u);
}
