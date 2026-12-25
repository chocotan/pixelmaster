@group(0) @binding(0) var photo: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> bins: array<atomic<u32>, 1024>;

var<workgroup> local_bins: array<atomic<u32>, 1024>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    atomicStore(&local_bins[local_idx], 0u);
    atomicStore(&local_bins[local_idx + 256u], 0u);
    atomicStore(&local_bins[local_idx + 512u], 0u);
    atomicStore(&local_bins[local_idx + 768u], 0u);
    workgroupBarrier();

    let size = textureDimensions(photo);
    let step = select(2u, 4u, max(size.x, size.y) > 1024u);
    let p = id.xy * step;
    if all(p < size) {
        let rgb = vec3<u32>(round(textureLoad(photo, p, 0).rgb * 255.0));
        atomicAdd(&local_bins[(rgb.r * 54u + rgb.g * 183u + rgb.b * 19u) >> 8u], 1u);
        atomicAdd(&local_bins[256u + rgb.r], 1u);
        atomicAdd(&local_bins[512u + rgb.g], 1u);
        atomicAdd(&local_bins[768u + rgb.b], 1u);
    }
    workgroupBarrier();

    let c0 = atomicLoad(&local_bins[local_idx]);
    if c0 != 0u { atomicAdd(&bins[local_idx], c0); }
    let c1 = atomicLoad(&local_bins[local_idx + 256u]);
    if c1 != 0u { atomicAdd(&bins[local_idx + 256u], c1); }
    let c2 = atomicLoad(&local_bins[local_idx + 512u]);
    if c2 != 0u { atomicAdd(&bins[local_idx + 512u], c2); }
    let c3 = atomicLoad(&local_bins[local_idx + 768u]);
    if c3 != 0u { atomicAdd(&bins[local_idx + 768u], c3); }
}
