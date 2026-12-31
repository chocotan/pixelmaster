// Fujifilm X-Trans Greycard finish kernel (#3):
// Inverse Anscombe VST + 3x3 clip highlight fallback (>= 0.98) + 64px smoothstep tile feather
// + daylight WB + camera matrix -> linear RGBA f32 accumulator.

struct XTransParams {
    // [tile_core_w, tile_core_h, feather_edges_mask, tile_offset_packed]
    dims: vec4<u32>,
    levels: vec4<f32>,
    shot: vec4<f32>,
    shift_amt: vec4<f32>,
    wb: vec4<f32>,
    camera: array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<uniform> p: XTransParams;
@group(0) @binding(1) var<storage, read> raw_packed: array<u32>;
@group(0) @binding(2) var<storage, read> prediction: array<f32>;
@group(0) @binding(3) var<storage, read_write> acc: array<vec4<f32>>;

fn ramp_64(dist: i32) -> f32 {
    let t = clamp((f32(dist) + 0.5) / 64.0, 0.0, 1.0);
    return max(t * t * (3.0 - 2.0 * t), 0.001);
}

fn load_norm_sample(x: i32, y: i32) -> f32 {
    let cx = clamp(x, 0, 671);
    let cy = clamp(y, 0, 671);
    let idx = u32(cy * 672 + cx);
    let word = raw_packed[idx >> 1u];
    let code = f32((word >> ((idx & 1u) * 16u)) & 0xFFFFu);
    let white = max(p.levels.w, p.levels.y + 1.0);
    return max((code - p.levels.y) / (white - p.levels.y), 0.0);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let core_w = p.dims.x;
    let core_h = p.dims.y;
    if id.x >= core_w || id.y >= core_h {
        return;
    }
    let tx = id.x + 96u;
    let ty = id.y + 96u;
    let plane_px = 672u * 672u;
    let q = ty * 672u + tx;

    // 3x3 clipped-sensor proximity fallback
    var max_nb = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            max_nb = max(max_nb, load_norm_sample(i32(tx) + dx, i32(ty) + dy));
        }
    }
    let clip_t = smoothstep(0.72, 0.98, max_nb);
    let raw_c = load_norm_sample(i32(tx), i32(ty));

    var cam = vec3<f32>(0.0);
    for (var c = 0u; c < 3u; c++) {
        let d = max(prediction[c * plane_px + q], 0.0);
        let inv = 0.25 * p.shot[c] * d * d + d * p.shift_amt[c];
        let val = mix(inv, raw_c, clip_t);
        cam[c] = val * p.wb[c];
    }
    var rgb = vec3<f32>(0.0);
    for (var c = 0u; c < 3u; c++) {
        rgb[c] = dot(p.camera[c].xyz, cam);
    }
    rgb = max(rgb * p.wb.w, vec3<f32>(0.0));

    // 64px smoothstep tile overlap feather
    let mask = p.dims.z;
    let wx = min(
        select(1.0, ramp_64(i32(id.x)), (mask & 1u) != 0u),
        select(1.0, ramp_64(i32(core_w) - 1 - i32(id.x)), (mask & 2u) != 0u)
    );
    let wy = min(
        select(1.0, ramp_64(i32(id.y)), (mask & 4u) != 0u),
        select(1.0, ramp_64(i32(core_h) - 1 - i32(id.y)), (mask & 8u) != 0u)
    );
    let w = wx * wy;
    let o = id.y * core_w + id.x;
    acc[o] = acc[o] + vec4<f32>(rgb, 1.0) * w;
}
