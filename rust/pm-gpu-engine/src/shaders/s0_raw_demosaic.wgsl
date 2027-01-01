// Zhang-Wu 21-tap directional LMMSE Bayer demosaic + local HCG highlight recovery
// + deferred DNG GainMap + linear-sRGB matrix + RGBA-f16 packer (#1 / #2B).

struct DemosaicParams {
    // [width, height, red_x, red_y]
    dims: vec4<u32>,
    // [out_width, out_height, flip_bits, cells_x]
    out_dims: vec4<u32>,
    // [crop_x, crop_y, crop_w, crop_h]
    crop_rect: vec4<u32>,
    // [toe, range_max, inv_range, compand_range]
    lmmse: vec4<f32>,
    black: vec4<f32>,
    white: vec4<f32>,
    // Relative daylight WB multipliers [R, G1, B, G2] normalized to min > 0
    wb: vec4<f32>,
    camera: array<vec4<f32>, 3>,
    // [clip_r, clip_g, clip_b, dr_gain]
    hcg: vec4<f32>,
    // [grid_w, grid_h, has_gain_map, pack_pairs]
    gain_grid: vec4<u32>,
};

@group(0) @binding(0) var<uniform> p: DemosaicParams;
@group(0) @binding(1) var<storage, read_write> cfa_words: array<u32>;
@group(0) @binding(2) var<storage, read_write> diff_words: array<u32>;
@group(0) @binding(3) var<storage, read> gain_map: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> out_f16: array<u32>;

const REACH: i32 = 10;
const LOW_PASS_0: f32 = 0.20416369;
const LOW_PASS_1: f32 = 0.18017383;
const LOW_PASS_2: f32 = 0.12383154;
const LOW_PASS_3: f32 = 0.06628224;
const LOW_PASS_4: f32 = 0.02763055;
const VAR_FLOOR: f32 = 1.0e-10;

fn cfa_color(x: i32, y: i32) -> u32 {
    let rx = i32(p.dims.z & 1u);
    let ry = i32(p.dims.w & 1u);
    let same_x = (x & 1) == rx;
    let same_y = (y & 1) == ry;
    if same_x && same_y {
        return 0u; // R
    }
    if !same_x && !same_y {
        return 2u; // B
    }
    return select(3u, 1u, same_y); // G on R row = 1, G on B row = 3
}

fn load_unit(idx: u32) -> f32 {
    let word = cfa_words[idx >> 1u];
    let code = (word >> ((idx & 1u) * 16u)) & 0xFFFFu;
    return f32(code) * (1.0 / 65535.0);
}

fn encode_sample(raw_u16: u32, idx: u32) -> u32 {
    let w = p.dims.x;
    let x = i32(idx % w);
    let y = i32(idx / w);
    let ch = cfa_color(x, y);
    let b = p.black[ch];
    let wl = max(p.white[ch], b + 1.0);
    let norm = max((f32(raw_u16) - b) / (wl - b), 0.0);
    let linear = min(norm * p.wb[ch], p.lmmse.y);
    let toe = p.lmmse.x;
    let companded = sqrt(linear + toe * toe) - toe;
    let q = clamp(companded * p.lmmse.z, 0.0, 1.0) * 65535.0;
    return u32(clamp(floor(q + 0.5), 0.0, 65535.0));
}

const ENCODE_THREADS: u32 = 256u;
@compute @workgroup_size(ENCODE_THREADS, 1, 1)
fn lmmse_encode(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
) {
    let total_samples = p.dims.x * p.dims.y;
    let total_words = (total_samples + 1u) >> 1u;
    // The CFA buffer is transformed in place. Each pair must be processed
    // exactly once, even when a large sensor requires several dispatch rows.
    let pair = id.y * grid.x * ENCODE_THREADS + id.x;
    if pair >= total_words {
        return;
    }
    let first = pair * 2u;
    let word = cfa_words[pair];
    let lo = encode_sample(word & 0xFFFFu, first);
    var hi = word >> 16u;
    if first + 1u < total_samples {
        hi = encode_sample(hi, first + 1u);
    }
    cfa_words[pair] = lo | (hi << 16u);
}

fn reflect_idx(index: i32, size: i32) -> i32 {
    if size <= 1 {
        return 0;
    }
    let period = 2 * size - 2;
    var m = index % period;
    if m < 0 {
        m += period;
    }
    return select(period - m, m, m < size);
}

fn fused_difference(x: i32, y: i32) -> f32 {
    let w = i32(p.dims.x);
    let h = i32(p.dims.y);
    let ry_base = u32(reflect_idx(y, h) * w);
    let rx_base = u32(reflect_idx(x, w));

    var ests = vec2<f32>(0.0);
    var vars = vec2<f32>(0.0);
    for (var axis = 0u; axis < 2u; axis++) {
        var samples: array<f32, 21>;
        if axis == 0u {
            for (var k = 0; k < 21; k++) {
                samples[k] = load_unit(ry_base + u32(reflect_idx(x + k - REACH, w)));
            }
        } else {
            for (var k = 0; k < 21; k++) {
                samples[k] = load_unit(u32(reflect_idx(y + k - REACH, h) * w) + rx_base);
            }
        }
        var obs: array<f32, 17>;
        for (var k = 0; k < 17; k++) {
            let second = 0.25 * (samples[k] + samples[k + 4])
                - 0.5 * (samples[k + 1] + samples[k + 3])
                + 0.5 * samples[k + 2];
            obs[k] = select(second, -second, (k & 1) == 0);
        }
        var smooth_obs: array<f32, 9>;
        var mean = 0.0;
        for (var k = 0; k < 9; k++) {
            let s = LOW_PASS_0 * obs[k + 4]
                + LOW_PASS_1 * (obs[k + 3] + obs[k + 5])
                + LOW_PASS_2 * (obs[k + 2] + obs[k + 6])
                + LOW_PASS_3 * (obs[k + 1] + obs[k + 7])
                + LOW_PASS_4 * (obs[k] + obs[k + 8]);
            smooth_obs[k] = s;
            mean += s;
        }
        mean *= (1.0 / 9.0);
        var sig_var = 0.0;
        var noi_var = 0.0;
        for (var k = 0; k < 9; k++) {
            let sd = smooth_obs[k] - mean;
            let nd = smooth_obs[k] - obs[k + 4];
            sig_var += sd * sd;
            noi_var += nd * nd;
        }
        sig_var *= (1.0 / 9.0);
        noi_var *= (1.0 / 9.0);
        let tot = sig_var + noi_var + VAR_FLOOR;
        let est = mean + (sig_var / tot) * (obs[8] - mean);
        let evar = (sig_var * noi_var) / tot;
        if axis == 0u {
            ests.x = est;
            vars.x = evar;
        } else {
            ests.y = est;
            vars.y = evar;
        }
    }
    let half_floor = 0.5 * VAR_FLOOR;
    return ((vars.y + half_floor) * ests.x + (vars.x + half_floor) * ests.y)
        / (vars.x + vars.y + VAR_FLOOR);
}

fn pack_diff_i16(d: f32) -> u32 {
    let scaled = clamp(d, -1.0, 1.0) * 32767.0;
    let q = i32(floor(scaled + 0.5));
    return u32(q) & 0xFFFFu;
}

@compute @workgroup_size(16, 16, 1)
fn lmmse_diff(@builtin(global_invocation_id) id: vec3<u32>) {
    let cells_x = (p.dims.x + 1u) >> 1u;
    let cells_y = (p.dims.y + 1u) >> 1u;
    if id.x >= cells_x || id.y >= cells_y {
        return;
    }
    let rx = i32(p.dims.z & 1u);
    let ry = i32(p.dims.w & 1u);
    let x = i32(id.x * 2u);
    let y = i32(id.y * 2u);
    let dr = fused_difference(x + rx, y + ry);
    let db = fused_difference(x + (1 - rx), y + (1 - ry));
    diff_words[id.y * cells_x + id.x] = pack_diff_i16(dr) | (pack_diff_i16(db) << 16u);
}

fn diff_at(x: i32, y: i32, off_x: i32, off_y: i32) -> f32 {
    let cells_x = i32((p.dims.x + 1u) >> 1u);
    let cells_y = i32((p.dims.y + 1u) >> 1u);
    let cx = clamp((x - off_x) >> 1, 0, cells_x - 1);
    let cy = clamp((y - off_y) >> 1, 0, cells_y - 1);
    let word = diff_words[u32(cy * cells_x + cx)];
    let rx = i32(p.dims.z & 1u);
    let raw16 = select(word >> 16u, word & 0xFFFFu, off_x == rx);
    // Sign-extend 16-bit two's complement
    let signed_val = (i32(raw16 << 16u)) >> 16;
    return f32(signed_val) * (1.0 / 32767.0);
}

fn diag_diff(x: i32, y: i32, ox: i32, oy: i32) -> f32 {
    return 0.25 * (
        diff_at(x - 1, y - 1, ox, oy) +
        diff_at(x + 1, y - 1, ox, oy) +
        diff_at(x - 1, y + 1, ox, oy) +
        diff_at(x + 1, y + 1, ox, oy)
    );
}

fn axial_diff(x: i32, y: i32, ax: i32, ay: i32, ox: i32, oy: i32) -> f32 {
    let fx = 2 * ay;
    let fy = 2 * ax;
    let near = diff_at(x - ax, y - ay, ox, oy) + diff_at(x + ax, y + ay, ox, oy);
    let far = diff_at(x - ax - fx, y - ay - fy, ox, oy)
        + diff_at(x - ax + fx, y - ay + fy, ox, oy)
        + diff_at(x + ax - fx, y + ay - fy, ox, oy)
        + diff_at(x + ax + fx, y + ay + fy, ox, oy);
    return 0.375 * near + 0.0625 * far;
}

fn unit_rgb_at(x: i32, y: i32) -> vec3<f32> {
    let cx = clamp(x, 0, i32(p.dims.x) - 1);
    let cy = clamp(y, 0, i32(p.dims.y) - 1);
    let native = load_unit(u32(cy * i32(p.dims.x) + cx));
    let rx = i32(p.dims.z & 1u);
    let ry = i32(p.dims.w & 1u);
    let bx = 1 - rx;
    let by = 1 - ry;
    let is_rx = (cx & 1) == rx;
    let is_ry = (cy & 1) == ry;
    if is_rx && is_ry {
        let g = native + diff_at(cx, cy, rx, ry);
        return vec3<f32>(native, g, g - diag_diff(cx, cy, bx, by));
    }
    if !is_rx && !is_ry {
        let g = native + diff_at(cx, cy, bx, by);
        return vec3<f32>(g - diag_diff(cx, cy, rx, ry), g, native);
    }
    let rax = select(0, 1, is_ry);
    let ray = 1 - rax;
    let r = native - axial_diff(cx, cy, rax, ray, rx, ry);
    let b = native - axial_diff(cx, cy, ray, rax, bx, by);
    return vec3<f32>(r, native, b);
}

fn unit_to_linear(u: vec3<f32>) -> vec3<f32> {
    let comp = max(u, vec3<f32>(0.0)) * p.lmmse.w;
    let toe = p.lmmse.x;
    return comp * (comp + 2.0 * toe);
}

fn sample_gain_map(x: i32, y: i32) -> vec3<f32> {
    if p.gain_grid.z == 0u || p.gain_grid.x == 0u || p.gain_grid.y == 0u {
        return vec3<f32>(1.0);
    }
    let gw = p.gain_grid.x;
    let gh = p.gain_grid.y;
    let fx = clamp(f32(x) / max(f32(p.dims.x) - 1.0, 1.0), 0.0, 1.0) * f32(gw - 1u);
    let fy = clamp(f32(y) / max(f32(p.dims.y) - 1.0, 1.0), 0.0, 1.0) * f32(gh - 1u);
    let x0 = min(u32(floor(fx)), gw - 1u);
    let y0 = min(u32(floor(fy)), gh - 1u);
    let x1 = min(x0 + 1u, gw - 1u);
    let y1 = min(y0 + 1u, gh - 1u);
    let tx = fx - f32(x0);
    let ty = fy - f32(y0);
    let g00 = gain_map[y0 * gw + x0].xyz;
    let g10 = gain_map[y0 * gw + x1].xyz;
    let g01 = gain_map[y1 * gw + x0].xyz;
    let g11 = gain_map[y1 * gw + x1].xyz;
    let top = mix(g00, g10, tx);
    let bot = mix(g01, g11, tx);
    return mix(top, bot, ty);
}

fn reconstruct_hcg(rgb: vec3<f32>, sx: i32, sy: i32) -> vec3<f32> {
    let clip = p.hcg.xyz;
    let cens = smoothstep(clip * 0.88, clip, rgb);
    let any_c = max(cens.x, max(cens.y, cens.z));
    if any_c <= 0.001 {
        return rgb;
    }
    // Opposing/unclipped local neighbor mean within 5x5 (step 2 preserves sub-cell speed)
    var ratio_sum = vec3<f32>(0.0);
    var w_sum = 0.0;
    for (var dy = -4; dy <= 4; dy += 2) {
        for (var dx = -4; dx <= 4; dx += 2) {
            let ns = unit_to_linear(unit_rgb_at(sx + dx, sy + dy));
            let n_cens = max(max(ns.x / clip.x, ns.y / clip.y), ns.z / clip.z);
            if n_cens < 0.92 && (ns.x + ns.y + ns.z) > 1e-4 {
                let luma = (ns.x + ns.y + ns.z) * (1.0 / 3.0);
                ratio_sum += ns / max(luma, 1e-5);
                w_sum += 1.0;
            }
        }
    }
    let ratio = select(vec3<f32>(1.0), ratio_sum / max(w_sum, 1.0), w_sum > 0.5);
    let peak = max(rgb.x, max(rgb.y, rgb.z));
    let est = ratio * peak;
    // Blend partially clipped channels smoothly toward local color ratio * peak luma
    return mix(rgb, est, cens);
}

@compute @workgroup_size(16, 16, 1)
fn lmmse_hcg_develop(@builtin(global_invocation_id) id: vec3<u32>) {
    let ow = p.out_dims.x;
    let oh = p.out_dims.y;
    if id.x >= ow || id.y >= oh {
        return;
    }
    let flip = p.out_dims.z;
    var rx = id.x;
    var ry = id.y;
    let pre_w = p.crop_rect.z;
    let pre_h = p.crop_rect.w;
    if (flip & 4u) != 0u {
        let tmp = rx;
        rx = ry;
        ry = tmp;
    }
    if (flip & 1u) != 0u {
        rx = pre_w - 1u - rx;
    }
    if (flip & 2u) != 0u {
        ry = pre_h - 1u - ry;
    }
    let sx = i32(p.crop_rect.x + rx);
    let sy = i32(p.crop_rect.y + ry);

    var lin = unit_to_linear(unit_rgb_at(sx, sy));
    lin = reconstruct_hcg(lin, sx, sy);
    // Deferred DNG Stage-2 GainMap strictly applied AFTER highlight recovery
    lin = lin * sample_gain_map(sx, sy);

    // Match LibRaw scale_colors (`pre_mul / max(pre_mul)`) before rgb_cam transform.
    let max_wb = max(p.wb.x, max(p.wb.y, p.wb.z));
    let cam_rgb = lin / max(max_wb, 1e-5);
    var srgb = vec3<f32>(0.0);
    for (var c = 0u; c < 3u; c++) {
        srgb[c] = dot(p.camera[c].xyz, cam_rgb);
    }
    srgb = max(srgb * p.hcg.w, vec3<f32>(0.0));

    let out_idx = (id.y * ow + id.x) * 2u;
    out_f16[out_idx] = pack2x16float(vec2<f32>(srgb.x, srgb.y));
    out_f16[out_idx + 1u] = pack2x16float(vec2<f32>(srgb.z, 1.0));
}
