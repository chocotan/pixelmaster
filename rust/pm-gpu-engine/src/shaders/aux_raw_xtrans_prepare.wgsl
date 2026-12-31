// Fujifilm X-Trans 1-channel 6x6 phase-aligned Greycard input prepare kernel (#3).
// Inputs: packed U16 672x672 sensor tile (`raw`), 6x6 X-Trans CFA LUT (`pattern`, 36 entries).
// Outputs: [1, 1, 672, 672] Anscombe-VST stabilized f32 tensor (`prepared`).

struct XTransParams {
    // [width, height, tile_x, tile_y]
    dims: vec4<u32>,
    // [black_r, black_g, black_b, white]
    levels: vec4<f32>,
    // [shot_r, shot_g, shot_b, 0]
    shot: vec4<f32>,
    // [shift_r, shift_g, shift_b, blend_amount]
    shift_amt: vec4<f32>,
    // [wb_r, wb_g, wb_b, dr_gain]
    wb: vec4<f32>,
    camera: array<vec4<f32>, 3>,
};

@group(0) @binding(0) var<uniform> p: XTransParams;
@group(0) @binding(1) var<storage, read> raw_packed: array<u32>;
@group(0) @binding(2) var<storage, read> pattern_6x6: array<u32>;
@group(0) @binding(3) var<storage, read_write> prepared: array<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= 672u || id.y >= 672u {
        return;
    }
    let idx = id.y * 672u + id.x;
    let word = raw_packed[idx >> 1u];
    let code = f32((word >> ((idx & 1u) * 16u)) & 0xFFFFu);
    let ch = pattern_6x6[(id.y % 6u) * 6u + (id.x % 6u)] % 3u;
    let black = p.levels[ch];
    let white = max(p.levels.w, black + 1.0);
    let norm = max((code - black) / (white - black), 0.0);
    let s = p.shot[ch];
    let sh = max(p.shift_amt[ch], 1.0e-6);
    prepared[idx] = (2.0 * norm) / (sqrt(s * norm + sh * sh) + sh);
}
