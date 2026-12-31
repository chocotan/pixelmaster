// Standalone Advanced Local Grading compute shader:
//   1. Local Detail: Masked 5x5 Edge-Preserving Bilateral Luma Denoise,
//      Wide Edge-Aware Oklab Chroma Denoise, Chroma-Frequency De-Moire,
//      and Halo-Clamped Edge-Masked Multi-Scale Unsharp Mask Sharpness.
//   2. Local Point Color: Up to 4 targeted Oklab LCh range swatches per mask
//      with hue/lightness-preserving gamut compression.
//   3. Local 3D LUT: Exact 6-tetrahedra 3D .cube LUT interpolation with strength.
//
// Strictly weighted by local mask alpha: coverage == 0 leaves pixels untouched.
// Supports both linear sRGB (flags.x == 0, default RGBA16F pass before S7)
// and display sRGB (flags.x == 1) IO seamlessly.

struct ProGradingUniform {
    ai: vec4u,
    custom: vec4u,
    // x = active_record_count, y = linear_io (1 = linear sRGB IO, 0 = display sRGB IO),
    // z = has_coordinates (1 = sample UV from coordinates texture, 0 = direct pixel UV), w = pad
    config: vec4u,
    pad: vec4u,
}

struct LocalPointColorGpu {
    // sample = [L, C, h_rad, variance]
    sample: vec4f,
    // adjustment = [hue_shift_rad, sat_shift, lum_shift, active_flag]
    adjustment: vec4f,
    // widths = [hue_width, chroma_width, lum_width, 0]
    widths: vec4f,
}

struct ProGradingRecord {
    // x = mask (1=AllPeople, 2=Bg, 3..6=Person, 7..38=Custom), y = semantic (0..16),
    // z = feature_flags (bit0=point_color, bit1=lut3d, bit2=detail), w = point_count (0..4)
    header: vec4u,
    // x = sharpness (0..100), y = sharpness_radius (0.5..3.0),
    // z = sharpness_masking (0..100), w = denoise_luma (0..100)
    detail0: vec4f,
    // x = denoise_chroma (0..100), y = moire (0..100), z = lut_strength (0..1), w = blend_mode (0..5)
    detail1: vec4f,
    // x = lut_offset (vec4f index into lut_data), y = lut_size (edge N), z = pad, w = pad
    lut_meta: vec4u,
    lut_domain_min: vec4f,
    lut_domain_max: vec4f,
    points: array<LocalPointColorGpu, 4>,
}

@group(0) @binding(0) var source_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var coord_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> u: ProGradingUniform;
@group(0) @binding(4) var<storage, read> records: array<ProGradingRecord>;
@group(0) @binding(5) var<storage, read> lut_data: array<vec4f>;
@group(0) @binding(6) var<storage, read> local_ai: array<u32>;
@group(0) @binding(7) var<storage, read> local_custom: array<u32>;

fn clean3(v: vec3f) -> vec3f {
    return select(vec3f(0.0), v, abs(v) <= vec3f(65504.0));
}

fn smooth_unit(v: f32) -> f32 {
    let t = clamp(v, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn wrap_angle(v: f32) -> f32 {
    return v - floor((v + 3.141592653589793) / 6.283185307179586) * 6.283185307179586;
}

fn srgb_to_linear(v0: vec3f) -> vec3f {
    let v = clamp(clean3(v0), vec3f(0.0), vec3f(1.0));
    return select(pow((v + 0.055) / 1.055, vec3f(2.4)), v / 12.92, v <= vec3f(0.04045));
}

fn linear_to_srgb(v0: vec3f) -> vec3f {
    let v = max(clean3(v0), vec3f(0.0));
    return select(1.055 * pow(v, vec3f(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3f(0.0031308));
}

fn luma_srgb(c: vec3f) -> f32 {
    return c.r * 0.2126 + c.g * 0.7152 + c.b * 0.0722;
}

fn linear_to_oklab(v: vec3f) -> vec3f {
    let lms = vec3f(
        dot(v, vec3f(0.4121764600, 0.5362739563, 0.05144037306)),
        dot(v, vec3f(0.2119092047, 0.6807178855, 0.1073998436)),
        dot(v, vec3f(0.08834481239, 0.2818539739, 0.6302809119)),
    );
    let c = sign(lms) * pow(abs(lms), vec3f(1.0 / 3.0));
    return vec3f(
        dot(c, vec3f(0.2104542553, 0.7936177850, -0.004072046839)),
        dot(c, vec3f(1.977998495, -2.428592205, 0.4505937099)),
        dot(c, vec3f(0.02590403706, 0.7827717662, -0.8086757660)),
    );
}

fn oklab_to_linear_raw(v: vec3f) -> vec3f {
    let t = vec3f(
        v.x + 0.3963377774 * v.y + 0.2158037573 * v.z,
        v.x - 0.1055613458 * v.y - 0.06385417283 * v.z,
        v.x - 0.08948418498 * v.y - 1.291485548 * v.z,
    );
    let c = t * t * t;
    return vec3f(
        dot(c, vec3f(4.077186584, -3.307622433, 0.2308591902)),
        dot(c, vec3f(-1.268576503, 2.609687090, -0.3411557376)),
        dot(c, vec3f(-0.004196542781, -0.7033996582, 1.706796050)),
    );
}

fn oklab_to_linear_gamut(ok: vec3f) -> vec3f {
    let raw = oklab_to_linear_raw(ok);
    if all(raw >= vec3f(0.0)) && all(raw <= vec3f(1.0)) {
        return raw;
    }
    let l = clamp(ok.x, 0.0, 1.0);
    if l <= 0.0 { return vec3f(0.0); }
    if l >= 1.0 { return vec3f(1.0); }
    var lo = 0.0;
    var hi = 1.0;
    for (var i = 0u; i < 7u; i++) {
        let mid = 0.5 * (lo + hi);
        let cand = oklab_to_linear_raw(vec3f(l, ok.y * mid, ok.z * mid));
        let inside = all(cand >= vec3f(0.0)) && all(cand <= vec3f(1.0));
        lo = select(lo, mid, inside);
        hi = select(mid, hi, inside);
    }
    return clamp(oklab_to_linear_raw(vec3f(l, ok.y * lo, ok.z * lo)), vec3f(0.0), vec3f(1.0));
}

fn fade_weight(width: f32, delta: f32) -> f32 {
    return 1.0 - smooth_unit((delta - width * 0.5) / max(width * 0.5, 1e-6));
}

// --- Mask Bank Sampling (matches s7_color_finish.wgsl 68/69-ch AI + 32-slot custom) ---
fn sparse_byte(at: vec2u, ch: u32) -> f32 {
    let owner = ch / 17u;
    let count = local_ai[1u];
    if owner >= count { return 0.0; }
    var index = 16u + count * 20u + at.y * local_ai[2u] + at.x;
    if ch != 11u {
        let d = 4u + owner * 5u;
        let lo = vec2u(local_ai[d], local_ai[d + 1u]);
        let hi = vec2u(local_ai[d + 2u], local_ai[d + 3u]);
        if any(at < lo) || any(at >= hi) { return 0.0; }
        index = local_ai[d + 4u] + ((at.y - lo.y) * (hi.x - lo.x) + at.x - lo.x) * 17u + ch % 17u;
    }
    return f32((local_ai[index / 4u] >> ((index % 4u) * 8u)) & 255u);
}

fn local_mask_value(point: vec2i, channel: u32, custom: bool) -> f32 {
    var bank = u.ai;
    if custom { bank = u.custom; }
    if bank.w == 0u { return 0.0; }
    let xy = vec2u(clamp(point, vec2i(0), vec2i(bank.xy) - 1));
    if !custom && bank.z == 69u { return sparse_byte(xy, channel) / 255.0; }
    if channel >= bank.z { return 0.0; }
    let index = (xy.y * bank.x + xy.x) * bank.z + channel;
    var word = 0u;
    if custom { word = local_custom[index / 4u]; } else { word = local_ai[index / 4u]; }
    return f32((word >> ((index % 4u) * 8u)) & 255u) / 255.0;
}

fn local_mask(uv: vec2f, channel: u32, custom: bool) -> f32 {
    var size = u.ai.xy;
    if custom { size = u.custom.xy; }
    let pos = uv * vec2f(size) - 0.5;
    let lo = vec2i(floor(pos));
    let t = pos - floor(pos);
    let top = mix(local_mask_value(lo, channel, custom), local_mask_value(lo + vec2i(1, 0), channel, custom), t.x);
    let bot = mix(local_mask_value(lo + vec2i(0, 1), channel, custom), local_mask_value(lo + vec2i(1, 1), channel, custom), t.x);
    return clamp(mix(top, bot, t.y), 0.0, 1.0);
}

fn eval_mask_coverage(uv: vec2f, mask_id: u32, semantic: u32) -> f32 {
    if mask_id == 1u {
        var cov = 0.0;
        var count = 4u;
        if u.ai.z == 69u { count = local_ai[1u]; }
        for (var person = 0u; person < count; person++) {
            cov = max(cov, local_mask(uv, person * 17u + semantic, false));
        }
        return cov;
    }
    if mask_id == 2u && semantic == 0u {
        return local_mask(uv, 11u, false);
    }
    if mask_id >= 3u && mask_id <= 6u {
        return local_mask(uv, (mask_id - 3u) * 17u + semantic, false);
    }
    if mask_id >= 7u && mask_id <= 38u && semantic == 0u {
        return local_mask(uv, mask_id - 7u, true);
    }
    return 0.0;
}

fn load_display_srgb(xy: vec2i, dims: vec2i) -> vec3f {
    let clamped = clamp(xy, vec2i(0), dims - vec2i(1));
    let raw = clean3(textureLoad(source_tex, clamped, 0).rgb);
    if u.config.y != 0u {
        return clamp(linear_to_srgb(raw), vec3f(0.0), vec3f(1.0));
    }
    return clamp(raw, vec3f(0.0), vec3f(1.0));
}

// --- 1. Local Detail: Bilateral Luma Denoise + Opponent Chroma Denoise + De-Moire + Unsharp ---
fn apply_local_detail(
    center_srgb: vec3f,
    xy: vec2i,
    dims: vec2i,
    sharpness_in: f32,
    radius_in: f32,
    masking_in: f32,
    denoise_luma_in: f32,
    denoise_chroma_in: f32,
    moire_in: f32,
) -> vec3f {
    let sharp = clamp(sharpness_in / 100.0, 0.0, 1.0);
    let dn_l = clamp(denoise_luma_in / 100.0, 0.0, 1.0);
    let dn_c = clamp(denoise_chroma_in / 100.0, 0.0, 1.0);
    let moire = clamp(moire_in / 100.0, 0.0, 1.0);

    if sharp <= 1e-4 && dn_l <= 1e-4 && dn_c <= 1e-4 && moire <= 1e-4 {
        return center_srgb;
    }

    let y0 = luma_srgb(center_srgb);
    let c0 = center_srgb - vec3f(y0);

    // 5x5 neighborhood sweep computes bilateral luma, opponent chroma, moire energy, & unsharp blur in one pass.
    var sum_y_bilat = 0.0;
    var w_y_bilat = 0.0;
    var sum_c_bilat = vec3f(0.0);
    var w_c_bilat = 0.0;
    var sum_c_moire = vec3f(0.0);
    var w_c_moire = 0.0;
    var sum_y_blur1 = 0.0;
    var w_y_blur1 = 0.0;
    var sum_y_blur2 = 0.0;
    var w_y_blur2 = 0.0;

    var y_var_acc = 0.0;
    var c_var_acc = 0.0;
    var grad_max = 0.0;
    var tap_count = 0.0;

    let sigma_r_luma = mix(0.035, 0.14, dn_l);
    let inv_2sr_l = 1.0 / (2.0 * sigma_r_luma * sigma_r_luma);
    let sigma_r_chr = mix(0.06, 0.22, max(dn_c, moire));
    let inv_2sr_c = 1.0 / (2.0 * sigma_r_chr * sigma_r_chr);
    // Moire step widens across fabric/herringbone weave periods (4..16 px).
    let moire_step = select(2, 4, moire > 0.35);

    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let d2 = f32(dx * dx + dy * dy);
            let s = load_display_srgb(xy + vec2i(dx, dy), dims);
            let ys = luma_srgb(s);
            let cs = s - vec3f(ys);
            let dy_abs = abs(ys - y0);
            let dc_len = length(cs - c0);

            if dx != 0 || dy != 0 {
                if abs(dx) <= 1 && abs(dy) <= 1 {
                    grad_max = max(grad_max, dy_abs);
                }
            }
            y_var_acc += dy_abs * dy_abs;
            c_var_acc += dc_len * dc_len;
            tap_count += 1.0;

            // Spatial Gaussian weights (radius-1 fine & radius-2 medium)
            let g1 = exp(-d2 * 0.55);
            let g2 = exp(-d2 * 0.18);
            sum_y_blur1 += ys * g1;
            w_y_blur1 += g1;
            sum_y_blur2 += ys * g2;
            w_y_blur2 += g2;

            // Edge-preserving bilateral luma kernel
            let wl = g2 * exp(-(ys - y0) * (ys - y0) * inv_2sr_l);
            sum_y_bilat += ys * wl;
            w_y_bilat += wl;

            // Edge-aware opponent chroma kernel (guided by luminance similarity)
            let wc = g2 * exp(-(ys - y0) * (ys - y0) * inv_2sr_c);
            sum_c_bilat += cs * wc;
            w_c_bilat += wc;

            // Wider chroma kernel for moire suppression across 2..6px weave cycles
            if moire > 1e-4 {
                let sm = load_display_srgb(xy + vec2i(dx * moire_step, dy * moire_step), dims);
                let ym = luma_srgb(sm);
                let cm = sm - vec3f(ym);
                // Guide gently by broad luma similarity so high-contrast cloth edges don't bleed chroma
                let wm = g2 * exp(-(ym - y0) * (ym - y0) / (2.0 * 0.22 * 0.22));
                sum_c_moire += cm * wm;
                w_c_moire += wm;
            }
        }
    }

    var y_out = y0;
    var c_out = c0;

    // Step A: Bilateral Luma Denoise
    if dn_l > 1e-4 {
        let y_bilat = sum_y_bilat / max(w_y_bilat, 1e-6);
        y_out = mix(y_out, y_bilat, dn_l * 0.92);
    }

    // Step B: Edge-Aware Opponent Chroma Denoise
    if dn_c > 1e-4 {
        let c_bilat = sum_c_bilat / max(w_c_bilat, 1e-6);
        c_out = mix(c_out, c_bilat, dn_c * 0.95);
    }

    // Step C: Chroma-Frequency De-Moire (suppresses oscillating false rainbow chroma on fine textures)
    if moire > 1e-4 {
        let c_low = sum_c_moire / max(w_c_moire, 1e-6);
        let y_std = sqrt(y_var_acc / max(tap_count, 1.0));
        let c_std = sqrt(c_var_acc / max(tap_count, 1.0));
        let c_dev = length(c_out - c_low);
        let hf_luma_gate = smooth_unit((y_std - 0.020) / 0.065);
        let hf_gate = smooth_unit((c_std - 0.010) / 0.050) * (0.45 + 0.55 * hf_luma_gate);
        let spike_gate = smooth_unit((c_dev - 0.008) / 0.045);
        let m_gate = clamp(max(hf_gate, spike_gate * 0.85), 0.0, 1.0);
        // Replace false oscillating chroma with smooth low-frequency opponent chroma and damp rainbow fringes on fine weaves
        let damped = mix(c_out, c_low, clamp(moire * (0.40 + 0.60 * m_gate), 0.0, 0.96));
        let weave_gate = max(m_gate, hf_luma_gate * 0.92);
        let sat_damp = 1.0 - 0.78 * moire * weave_gate * smooth_unit((length(damped) - 0.025) / 0.11);
        c_out = damped * sat_damp;
    }

    // Step D: Edge-Masked Halo-Clamped Multi-Scale Unsharp Mask Sharpness
    if sharp > 1e-4 {
        let blur1 = sum_y_blur1 / max(w_y_blur1, 1e-6);
        let blur2 = sum_y_blur2 / max(w_y_blur2, 1e-6);
        let rad_t = clamp((radius_in - 0.5) / 2.5, 0.0, 1.0);
        let detail_sig = mix(y_out - blur1, y_out - blur2, rad_t);
        let mask_thresh = 0.004 + clamp(masking_in / 100.0, 0.0, 1.0) * 0.065;
        let edge_mask = select(smooth_unit((grad_max - mask_thresh * 0.35) / max(mask_thresh, 1e-4)), 1.0, masking_in <= 0.5);
        // Soft-clamp halo excursions to prevent black/white ringing on high-contrast silhouettes
        let boost = clamp(detail_sig * (1.8 + 1.4 * rad_t) * sharp * edge_mask, -0.22, 0.22);
        y_out = clamp(y_out + boost, 0.0, 1.0);
    }

    return clamp(vec3f(y_out) + c_out, vec3f(0.0), vec3f(1.0));
}

// --- 2. Local Point Color (up to 4 targeted Oklab LCh swatches per mask) ---
fn apply_local_point_colors(srgb_in: vec3f, rec: ProGradingRecord) -> vec3f {
    let count = min(rec.header.w, 4u);
    if count == 0u {
        return srgb_in;
    }
    let lin = srgb_to_linear(srgb_in);
    let ok = linear_to_oklab(lin);
    var l = ok.x;
    var c = length(ok.yz);
    var h = atan2(ok.z, ok.y);
    var any_applied = false;

    for (var i = 0u; i < count; i++) {
        let pt = rec.points[i];
        if pt.adjustment.w < 0.5 {
            continue;
        }
        any_applied = true;
        let sample_val = pt.sample;
        let adj = pt.adjustment;
        let widths = max(pt.widths.xyz, vec3f(1e-6));
        let hw = select(
            fade_weight(widths.x, abs(wrap_angle(h - sample_val.z))) * smooth_unit((c - 0.005) / 0.02),
            1.0,
            sample_val.y < 0.02,
        );
        let w = hw
            * fade_weight(widths.y, abs(c - sample_val.y))
            * fade_weight(widths.z, abs(l - sample_val.x));
        h += w * (sample_val.w * wrap_angle(h - sample_val.z) + adj.x);
        c = max((c + w * sample_val.w * (c - sample_val.y)) * (1.0 + w * adj.y), 0.0);
        l += w * (sample_val.w * (l - sample_val.x) + adj.z);
    }

    if !any_applied {
        return srgb_in;
    }
    let out_lin = oklab_to_linear_gamut(vec3f(l, c * cos(h), c * sin(h)));
    return clamp(linear_to_srgb(out_lin), vec3f(0.0), vec3f(1.0));
}

// --- 3. Local 3D LUT (exact 6-tetrahedra interpolation in display sRGB) ---
fn lut3d_at(offset: u32, n: u32, r: u32, g: u32, b: u32) -> vec3f {
    return lut_data[offset + r + (g + b * n) * n].rgb;
}

fn sample_lut3d_tetrahedral(rgb: vec3f, rec: ProGradingRecord) -> vec3f {
    let n = rec.lut_meta.y;
    let strength = clamp(rec.detail1.z, 0.0, 1.0);
    if n < 2u || strength <= 1e-4 {
        return rgb;
    }
    let offset = rec.lut_meta.x;
    let span = max(rec.lut_domain_max.xyz - rec.lut_domain_min.xyz, vec3f(1e-6));
    let scaled = clamp((rgb - rec.lut_domain_min.xyz) / span, vec3f(0.0), vec3f(1.0)) * f32(n - 1u);

    let r0 = min(u32(floor(scaled.r)), n - 1u);
    let g0 = min(u32(floor(scaled.g)), n - 1u);
    let b0 = min(u32(floor(scaled.b)), n - 1u);
    let r1 = min(r0 + 1u, n - 1u);
    let g1 = min(g0 + 1u, n - 1u);
    let b1 = min(b0 + 1u, n - 1u);

    let fr = scaled.r - f32(r0);
    let fg = scaled.g - f32(g0);
    let fb = scaled.b - f32(b0);

    let c000 = lut3d_at(offset, n, r0, g0, b0);
    let c111 = lut3d_at(offset, n, r1, g1, b1);

    var c_a = c000;
    var c_b = c111;
    var wa = 0.0;
    var wb = 0.0;
    var wc = 0.0;

    if fr >= fg {
        if fg >= fb {
            c_a = lut3d_at(offset, n, r1, g0, b0);
            c_b = lut3d_at(offset, n, r1, g1, b0);
            wa = fr - fg;
            wb = fg - fb;
            wc = fb;
        } else if fr >= fb {
            c_a = lut3d_at(offset, n, r1, g0, b0);
            c_b = lut3d_at(offset, n, r1, g0, b1);
            wa = fr - fb;
            wb = fb - fg;
            wc = fg;
        } else {
            c_a = lut3d_at(offset, n, r0, g0, b1);
            c_b = lut3d_at(offset, n, r1, g0, b1);
            wa = fb - fr;
            wb = fr - fg;
            wc = fg;
        }
    } else if fb > fg {
        c_a = lut3d_at(offset, n, r0, g0, b1);
        c_b = lut3d_at(offset, n, r0, g1, b1);
        wa = fb - fg;
        wb = fg - fr;
        wc = fr;
    } else if fb > fr {
        c_a = lut3d_at(offset, n, r0, g1, b0);
        c_b = lut3d_at(offset, n, r0, g1, b1);
        wa = fg - fb;
        wb = fb - fr;
        wc = fr;
    } else {
        c_a = lut3d_at(offset, n, r0, g1, b0);
        c_b = lut3d_at(offset, n, r1, g1, b0);
        wa = fg - fr;
        wb = fr - fb;
        wc = fb;
    }

    let w0 = 1.0 - wa - wb - wc;
    let mapped = clamp(c000 * w0 + c_a * wa + c_b * wb + c111 * wc, vec3f(0.0), vec3f(1.0));
    return mix(rgb, mapped, strength);
}

fn apply_blend_mode(base_srgb: vec3f, graded_srgb: vec3f, mode: u32) -> vec3f {
    if mode == 0u {
        return graded_srgb;
    }
    if mode == 1u {
        // Luminosity: graded lightness L with base chrominance (a, b) in Oklab.
        let b_ok = linear_to_oklab(srgb_to_linear(base_srgb));
        let g_ok = linear_to_oklab(srgb_to_linear(graded_srgb));
        return clamp(linear_to_srgb(oklab_to_linear_gamut(vec3f(g_ok.x, b_ok.y, b_ok.z))), vec3f(0.0), vec3f(1.0));
    }
    if mode == 2u {
        // Color: base lightness L with graded chrominance (a, b) in Oklab.
        let b_ok = linear_to_oklab(srgb_to_linear(base_srgb));
        let g_ok = linear_to_oklab(srgb_to_linear(graded_srgb));
        return clamp(linear_to_srgb(oklab_to_linear_gamut(vec3f(b_ok.x, g_ok.y, g_ok.z))), vec3f(0.0), vec3f(1.0));
    }
    if mode == 3u {
        // Pegtop Soft Light in display sRGB.
        let a = base_srgb;
        let b = graded_srgb;
        return clamp((1.0 - 2.0 * b) * (a * a) + 2.0 * b * a, vec3f(0.0), vec3f(1.0));
    }
    if mode == 4u {
        return clamp(base_srgb * graded_srgb, vec3f(0.0), vec3f(1.0));
    }
    // Screen
    return clamp(1.0 - (1.0 - base_srgb) * (1.0 - graded_srgb), vec3f(0.0), vec3f(1.0));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3u) {
    let dims_u = textureDimensions(output_tex);
    if any(id.xy >= dims_u) {
        return;
    }
    let xy = vec2i(id.xy);
    let dims = vec2i(dims_u);
    let src = textureLoad(source_tex, xy, 0);

    if u.config.x == 0u {
        textureStore(output_tex, xy, src);
        return;
    }

    var uv = (vec2f(id.xy) + 0.5) / vec2f(dims_u);
    if u.config.z != 0u {
        uv = textureLoad(coord_tex, xy, 0).rg;
        if any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) {
            textureStore(output_tex, xy, src);
            return;
        }
    }

    let base_srgb = load_display_srgb(xy, dims);
    var delta = vec3f(0.0);
    var weight = 0.0;

    for (var i = 0u; i < u.config.x; i++) {
        let rec = records[i];
        let flags = rec.header.z;
        if flags == 0u {
            continue;
        }
        let cov = eval_mask_coverage(uv, rec.header.x, rec.header.y);
        if cov <= 1e-4 {
            continue;
        }
        var graded = base_srgb;
        if (flags & 4u) != 0u {
            graded = apply_local_detail(
                graded,
                xy,
                dims,
                rec.detail0.x,
                rec.detail0.y,
                rec.detail0.z,
                rec.detail0.w,
                rec.detail1.x,
                rec.detail1.y,
            );
        }
        if (flags & 1u) != 0u {
            graded = apply_local_point_colors(graded, rec);
        }
        if (flags & 2u) != 0u {
            graded = sample_lut3d_tetrahedral(graded, rec);
        }
        let blend_mode = u32(round(clamp(rec.detail1.w, 0.0, 5.0)));
        graded = apply_blend_mode(base_srgb, graded, blend_mode);
        weight += cov;
        delta += cov * (graded - base_srgb);
    }

    if weight <= 1e-4 {
        textureStore(output_tex, xy, src);
        return;
    }

    let final_srgb = clamp(base_srgb + delta / max(1.0, weight), vec3f(0.0), vec3f(1.0));
    var out_rgb = final_srgb;
    if u.config.y != 0u {
        out_rgb = srgb_to_linear(final_srgb);
    }
    textureStore(output_tex, xy, vec4f(out_rgb, src.a));
}
