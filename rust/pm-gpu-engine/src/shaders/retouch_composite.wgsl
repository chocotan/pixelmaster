// GPU retouch delta ROI bilinear resampler & stage composite + linear-light L3 color transfer.

struct CompositeParams {
    roi_rect: vec4i,    // [rl, rt, rr, rb] full ROI in working canvas coordinates
    clip_rect: vec4i,   // [cl, ct, cr, cb] intersected working pixel bounds
    tex_dims: vec4u,    // [patch_w, patch_h, flags, blend_mode]
    weights0: vec4f,    // [deg, wk_or_right_or_bot, acne_or_left_or_top_or_master, spot_or_hp_or_cd]
    weights1: vec4f,    // [tex_or_yy, reserved0, reserved1, reserved2]
}

struct TransferParams {
    extent: vec4u,      // [out_w, out_h, l2_offset_x, l2_offset_y]
    l1_extent: vec4u,   // [base_w, base_h, transfer_flags, linear_io]
    thresholds: vec4f,  // [eps, l2_diff_thr, desat_frac, max_ratio]
}

// build.rs resolves these declarations from the renderer contract before pipeline creation.
override FLAG_HAS_MASK: u32;
override FLAG_HAS_BODY_MASK: u32;
override FLAG_HAS_WOCAN_MASK: u32;
override FLAG_HAS_MULTIHEAD: u32;
override FLAG_HAS_HIGH_FREQ: u32;
override FLAG_DO_FEATHER: u32;
override FLAG_MASK_DIV_080: u32;
override FLAG_LINEAR_WORKING: u32;
override FLAG_QUANTIZE_F16: u32;
override FLAG_ROI_DISPATCH: u32;

override MODE_STANDARD: u32;
override MODE_BLEMISH_MULTIHEAD: u32;
override MODE_BODY_MASK_080: u32;
override MODE_BODY_NEUTRAL_GRAY_SAT: u32;
override MODE_WOCAN_KEEP: u32;
override MODE_SXB: u32;
override MODE_FLW_LEFT_RIGHT: u32;
override MODE_QHQ_PROTECT: u32;
override MODE_CLOTHES_TOP_BOTTOM: u32;
override MODE_LERP_ENDPOINT: u32;
override MODE_MASK_SUPPORT_ONLY: u32;
// MakeupSnapshot is a texture copy on the command encoder.
override MODE_MAKEUP_RESTORE: u32;

override MASK_ALPHA_NORM: f32;
override ROI_FEATHER_FRACTION: f32;
override ROI_FEATHER_MIN_PX: f32;
override QHQ_PROTECT_MIN: f32;
override QHQ_PROTECT_STRENGTH: f32;
override SXB_SHADOW_LUMA_START: f32;
override SXB_SHADOW_LUMA_WIDTH: f32;
override SXB_SHADOW_RED: f32;
override SXB_SHADOW_GREEN: f32;
override SXB_SHADOW_BLUE: f32;
override BLEMISH_CONFIDENCE_START: f32;
override BLEMISH_CONFIDENCE_WIDTH: f32;
override BLEMISH_MASK_START: f32;
override BLEMISH_MASK_END: f32;

override TRANSFER_L3_FLAG_CLEAN_NEIGHBORHOOD: u32;
override TRANSFER_L3_FLAG_QUANTIZE_F16: u32;
override TRANSFER_L3_FLAG_L3_IS_U8: u32;
override TRANSFER_L3_IDENTITY_EPS: f32;
override TRANSFER_L3_MIN_CLEAN_NB_EDGE: u32;
override TRANSFER_L3_DOUBLE_LIFT_RATIO: f32;
override TRANSFER_L3_DOUBLE_LIFT_DIFF: f32;
override TRANSFER_L3_CENTER_CHANGE_MIN: f32;
override TRANSFER_L3_NEIGHBOR_CHANGE_MIN: f32;
override TRANSFER_L3_NB_CHANGE_DECAY: f32;
override TRANSFER_L3_NB_COLOR_DECAY: f32;
override TRANSFER_L3_NB_RATIO_DECAY: f32;
override TRANSFER_L3_NB_WEIGHT_EPS: f32;
override TRANSFER_L3_NB_WEIGHT_SUM_MIN: f32;
override TRANSFER_L3_NB_WEIGHT_SUM_SPAN: f32;
override TRANSFER_L3_DIFF_SMOOTH_SPAN: f32;

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var delta_tex: texture_2d<f32>;
@group(0) @binding(2) var mask_tex: texture_2d<f32>;
@group(0) @binding(3) var body_mask_tex: texture_2d<f32>;
@group(0) @binding(4) var wocan_mask_tex: texture_2d<f32>;
@group(0) @binding(5) var multihead_tex: texture_2d<f32>;
@group(0) @binding(6) var high_freq_tex: texture_2d<f32>;
@group(0) @binding(7) var dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(8) var<uniform> p: CompositeParams;

@group(0) @binding(9) var l1_tex: texture_2d<f32>;
@group(0) @binding(10) var l2_tex: texture_2d<f32>;
@group(0) @binding(11) var l3_tex: texture_2d<f32>;
@group(0) @binding(12) var l3_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(13) var<uniform> tp: TransferParams;

struct ConvertParams {
    origin_xy: vec2u,
    linear_io: u32,
    pad: u32,
}

@group(0) @binding(14) var conv_u8_in: texture_2d<f32>;
@group(0) @binding(15) var conv_work_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(16) var<uniform> cp: ConvertParams;

@group(0) @binding(17) var conv_work_in: texture_2d<f32>;
@group(0) @binding(18) var conv_u8_out: texture_storage_2d<rgba8unorm, write>;

struct KeepTextureParams {
    extent: vec4u,      // [w, h, flags, pad]
    roi_rect: vec4i,    // [rl, rt, rr, rb] mask ROI in working pixel bounds
    mask_dims: vec4u,   // [mask_w, mask_h, pad, pad]
    weights: vec4f,     // [gain, pad, pad, pad]
}

override KT_FLAG_HAS_MASK: u32;
override KT_FLAG_SOFTEN: u32;
override KT_FLAG_LINEAR_WORKING: u32;
override KT_FLAG_QUANTIZE_F16: u32;
override KT_MASK_EPS: f32;
override KT_WEIGHT_MAX: f32;
override KT_HF_CLAMP: f32;
override KT_BOX_RADIUS: u32;

@group(0) @binding(19) var kt_post_tex: texture_2d<f32>;
@group(0) @binding(20) var kt_src_tex: texture_2d<f32>;
@group(0) @binding(21) var kt_mask_tex: texture_2d<f32>;
@group(0) @binding(22) var kt_dst_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(23) var<uniform> kp: KeepTextureParams;

fn clean3(v: vec3f) -> vec3f {
    return select(vec3f(0.), v, abs(v) <= vec3f(65504.));
}

fn lin_to_srgb(v0: vec3f) -> vec3f {
    let v = clamp(clean3(v0), vec3f(0.), vec3f(1.));
    return select(1.055 * pow(v, vec3f(1. / 2.4)) - 0.055, v * 12.92, v <= vec3f(0.0031308));
}

fn srgb_to_lin(v0: vec3f) -> vec3f {
    let v = clamp(clean3(v0), vec3f(0.), vec3f(1.));
    return select(pow((v + 0.055) / 1.055, vec3f(2.4)), v / 12.92, v <= vec3f(0.04045));
}

fn maybe_quant_f16(v: vec4f, quant: bool) -> vec4f {
    if !quant { return v; }
    return vec4f(unpack2x16float(pack2x16float(v.xy)), unpack2x16float(pack2x16float(v.zw)));
}

fn bilerp_v(tex: texture_2d<f32>, i0: vec2i, i1: vec2i, t: vec2f) -> vec4f {
    let a = textureLoad(tex, i0, 0);
    let b = textureLoad(tex, vec2i(i1.x, i0.y), 0);
    let c = textureLoad(tex, vec2i(i0.x, i1.y), 0);
    let d = textureLoad(tex, i1, 0);
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

fn bilerp_s(tex: texture_2d<f32>, i0: vec2i, i1: vec2i, t: vec2f) -> f32 {
    let a = textureLoad(tex, i0, 0).r;
    let b = textureLoad(tex, vec2i(i1.x, i0.y), 0).r;
    let c = textureLoad(tex, vec2i(i0.x, i1.y), 0).r;
    let d = textureLoad(tex, i1, 0).r;
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

@compute @workgroup_size(8, 8)
fn composite_patch(@builtin(global_invocation_id) id: vec3u) {
    let flags = p.tex_dims.z;
    let roi_dispatch = (flags & FLAG_ROI_DISPATCH) != 0u;
    let origin = select(vec2i(0), p.clip_rect.xy, roi_dispatch);
    let xy = origin + vec2i(id.xy);
    let dims = vec2i(textureDimensions(dst_tex));
    if any(xy < vec2i(0)) || any(xy >= dims) { return; }
    if roi_dispatch && any(xy >= p.clip_rect.zw) { return; }
    let src_px = textureLoad(src_tex, xy, 0);
    let quant_f16 = (flags & FLAG_QUANTIZE_F16) != 0u;

    if any(xy < p.clip_rect.xy) || any(xy >= p.clip_rect.zw) {
        textureStore(dst_tex, xy, maybe_quant_f16(src_px, quant_f16));
        return;
    }

    let full_roi_size = max(vec2f(p.roi_rect.zw - p.roi_rect.xy), vec2f(1.));
    let full_l = vec2f(xy - p.roi_rect.xy);
    let tex_dims_f = max(vec2f(p.tex_dims.xy), vec2f(1.));
    let fpos = clamp((full_l + 0.5) * (tex_dims_f / full_roi_size) - 0.5, vec2f(0.), tex_dims_f - 1.);
    let i0 = vec2i(floor(fpos));
    let i1 = min(i0 + 1, vec2i(p.tex_dims.xy) - 1);
    let t = fpos - floor(fpos);

    var mask_val = 1.0;
    if (flags & FLAG_HAS_MASK) != 0u {
        let m00 = textureLoad(mask_tex, i0, 0).r;
        let m10 = textureLoad(mask_tex, vec2i(i1.x, i0.y), 0).r;
        let m01 = textureLoad(mask_tex, vec2i(i0.x, i1.y), 0).r;
        let m11 = textureLoad(mask_tex, i1, 0).r;
        if m00 <= 0. && m10 <= 0. && m01 <= 0. && m11 <= 0. {
            textureStore(dst_tex, xy, maybe_quant_f16(src_px, quant_f16));
            return;
        }
        mask_val = mix(mix(m00, m10, t.x), mix(m01, m11, t.x), t.y);
        if mask_val <= 0. {
            textureStore(dst_tex, xy, maybe_quant_f16(src_px, quant_f16));
            return;
        }
    }

    var feather = 1.0;
    if (flags & FLAG_DO_FEATHER) != 0u {
        let bw = max(full_roi_size.x * ROI_FEATHER_FRACTION, ROI_FEATHER_MIN_PX);
        let bh = max(full_roi_size.y * ROI_FEATHER_FRACTION, ROI_FEATHER_MIN_PX);
        let dx = min(full_l.x + 0.5, full_roi_size.x - full_l.x - 0.5);
        let dy = min(full_l.y + 0.5, full_roi_size.y - full_l.y - 0.5);
        let tx_f = clamp(dx / bw, 0., 1.);
        let ty_f = clamp(dy / bh, 0., 1.);
        feather = (tx_f * tx_f * (3. - 2. * tx_f)) * (ty_f * ty_f * (3. - 2. * ty_f));
    }

    let delta_raw = bilerp_v(delta_tex, i0, i1, t).rgb;
    let is_linear = (flags & FLAG_LINEAR_WORKING) != 0u;
    let excess = select(vec3f(0.), max(src_px.rgb - 1., vec3f(0.)), is_linear);
    let canon = select(src_px.rgb, lin_to_srgb(src_px.rgb), is_linear);

    let mode = p.tex_dims.w;
    let deg = p.weights0.x;
    let mask_080 = (flags & FLAG_MASK_DIV_080) != 0u;
    // Conditioned RGB endpoints retain zero support, without a second soft-mask blend.
    let support_only = mode == MODE_QHQ_PROTECT || mode == MODE_MASK_SUPPORT_ONLY || mode == MODE_FLW_LEFT_RIGHT;
    let base_alpha = select(
        select(mask_val, clamp(mask_val / MASK_ALPHA_NORM, 0., 1.), (flags & FLAG_HAS_MASK) != 0u && mask_080) * feather,
        feather, support_only);
    var out_canon = canon;

    if mode == MODE_BLEMISH_MULTIHEAD {
        if (flags & FLAG_HAS_MULTIHEAD) != 0u {
            let mm = clamp(bilerp_v(multihead_tex, i0, i1, t).rgb, vec3f(0.), vec3f(1.));
            let a_val = clamp(p.weights0.z, 0., 1.);
            let f_val = clamp(p.weights0.w, 0., 1.);
            let t_val = clamp(p.weights1.x, 0., 1.);
            // Match stages::blemish_coverage. Filter the total and spot
            // confidences once, before weighting their disjoint components.
            let raw = vec2f(max(mm.x, max(mm.y, mm.z)), mm.z);
            let db_t = clamp((raw - vec2f(BLEMISH_CONFIDENCE_START)) / BLEMISH_CONFIDENCE_WIDTH, vec2f(0.), vec2f(1.));
            let masks = raw * (db_t * db_t * (vec2f(3.) - 2. * db_t));
            let mask_gate = smoothstep(BLEMISH_MASK_START, BLEMISH_MASK_END, mask_val);
            let eff_p = ((masks.x - masks.y) * a_val + masks.y * f_val) * mask_gate;
            let alpha = clamp(deg * eff_p, 0., 1.) * feather;
            if alpha > 1e-4 {
                var hf = vec3f(0.);
                if (flags & FLAG_HAS_HIGH_FREQ) != 0u && t_val > 0. {
                    hf = bilerp_v(high_freq_tex, i0, i1, t).rgb * (0.45 * t_val * alpha);
                }
                out_canon = clamp(canon + delta_raw * alpha + hf, vec3f(0.), vec3f(1.));
            }
        }
    } else if mode == MODE_BODY_MASK_080 {
        let bm = select(mask_val, bilerp_s(body_mask_tex, i0, i1, t), (flags & FLAG_HAS_BODY_MASK) != 0u) * feather;
        let ratio = clamp(bm / MASK_ALPHA_NORM, 0., 1.) * deg;
        if ratio > 1e-4 {
            out_canon = clamp(canon + (delta_raw * feather) * ratio, vec3f(0.), vec3f(1.));
        }
    } else if mode == MODE_BODY_NEUTRAL_GRAY_SAT {
        let bm = select(mask_val, bilerp_s(body_mask_tex, i0, i1, t), (flags & FLAG_HAS_BODY_MASK) != 0u) * feather;
        if bm > 1e-6 && deg > 0. {
            let ratio = clamp(deg, 0., 1.);
            out_canon = clamp(canon + (delta_raw * feather) * ratio, vec3f(0.), vec3f(1.));
        }
    } else if mode == MODE_WOCAN_KEEP || mode == MODE_MASK_SUPPORT_ONLY {
        let wk = clamp(p.weights0.y, 0., 1.);
        let wm = select(0., clamp(bilerp_s(wocan_mask_tex, i0, i1, t), 0., 1.), (flags & FLAG_HAS_WOCAN_MASK) != 0u);
        let eff = deg * clamp(1.0 - wk * wm, 0., 1.);
        if eff > 0. && any(delta_raw != vec3f(0.)) {
            out_canon = clamp(canon + (delta_raw * base_alpha) * eff, vec3f(0.), vec3f(1.));
        }
    } else if mode == MODE_SXB {
        if deg > 0. {
            let has_body = (flags & FLAG_HAS_BODY_MASK) != 0u;
            let has_mask = (flags & FLAG_HAS_MASK) != 0u;
            let gate = select(
                select(feather, clamp(base_alpha, 0., 1.), has_mask),
                clamp(bilerp_s(body_mask_tex, i0, i1, t), 0., 1.),
                has_body
            );
            if gate > 1e-4 {
                let sxb_master = clamp(p.weights0.z, 0., 1.);
                let rem = sxb_master * clamp(p.weights0.w, 0., 1.);
                let sxb_yy = sxb_master * clamp(p.weights1.x, 0., 1.);
                var rgb = canon;
                if rem > 0. && any(delta_raw != vec3f(0.)) {
                    let rg = select(rem * gate, rem * gate * base_alpha, has_body);
                    rgb = clamp(rgb + delta_raw * rg, vec3f(0.), vec3f(1.));
                }
                if sxb_yy > 0. && (flags & FLAG_HAS_WOCAN_MASK) != 0u {
                    let jm = clamp(bilerp_s(wocan_mask_tex, i0, i1, t), 0., 1.);
                    let yy_mask = select(gate, gate * clamp(base_alpha, 0., 1.), has_body && has_mask);
                    let sw = clamp(sxb_yy * jm * yy_mask, 0., 1.);
                    if sw > 1e-4 {
                        let lum = dot(rgb, vec3f(0.299, 0.587, 0.114));
                        let ht = clamp((lum - SXB_SHADOW_LUMA_START) / SXB_SHADOW_LUMA_WIDTH, 0., 1.);
                        let head = ht * ht * (3. - 2. * ht);
                        let eff = sw * head;
                        let absorption = vec3f(SXB_SHADOW_RED, SXB_SHADOW_GREEN, SXB_SHADOW_BLUE);
                        rgb = clamp(rgb * (1. - absorption * eff), vec3f(0.), vec3f(1.));
                    }
                }
                out_canon = rgb;
            }
        }
    } else if mode == MODE_FLW_LEFT_RIGHT {
        if any(delta_raw != vec3f(0.)) {
            var eff = deg;
            if (flags & FLAG_HAS_WOCAN_MASK) != 0u {
                let sr = clamp(bilerp_s(wocan_mask_tex, i0, i1, t), 0., 1.);
                eff = clamp(mix(p.weights0.z, p.weights0.y, sr), 0., 1.);
            }
            if eff > 1e-4 {
                out_canon = clamp(canon + (delta_raw * base_alpha) * eff, vec3f(0.), vec3f(1.));
            }
        }
    } else if mode == MODE_QHQ_PROTECT {
        if any(delta_raw != vec3f(0.)) {
            let hp = clamp(p.weights0.w, 0., 1.);
            var eff = deg;
            if hp > QHQ_PROTECT_MIN && (flags & FLAG_HAS_WOCAN_MASK) != 0u {
                let bc = clamp(bilerp_s(wocan_mask_tex, i0, i1, t), 0., 1.);
                eff = deg * clamp(1.0 - QHQ_PROTECT_STRENGTH * hp * bc, 0., 1.);
            }
            if eff > 1e-4 {
                out_canon = clamp(canon + (delta_raw * base_alpha) * eff, vec3f(0.), vec3f(1.));
            }
        }
    } else if mode == MODE_CLOTHES_TOP_BOTTOM {
        var eff_deg = deg;
        if (flags & FLAG_HAS_WOCAN_MASK) != 0u {
            let sv = clamp(bilerp_s(wocan_mask_tex, i0, i1, t), 0., 1.);
            eff_deg = clamp(mix(p.weights0.z, p.weights0.y, sv), 0., 1.);
        }
        if eff_deg > 1e-4 {
            let bm = select(1., bilerp_s(body_mask_tex, i0, i1, t), (flags & FLAG_HAS_BODY_MASK) != 0u);
            let ratio = select(eff_deg, clamp(bm / MASK_ALPHA_NORM, 0., 1.) * eff_deg, (flags & FLAG_HAS_BODY_MASK) != 0u);
            if ratio > 1e-4 {
                out_canon = clamp(canon + (delta_raw * feather) * ratio, vec3f(0.), vec3f(1.));
            }
        }
    } else if mode == MODE_MAKEUP_RESTORE {
        // Exact RGB byte-domain mix. Keep an unmodified floating-point channel
        // intact for subsequent corrections when the group did not edit it.
        let code = floor(255. * clamp(mask_val, 0., 1.) + 0.5);
        // Fully opaque makeup must restore negative changes exactly as well.
        let m = select(code, 256., code >= 255.);
        let post = floor(255. * clamp(canon, vec3f(0.), vec3f(1.)) + 0.5);
        let pre = floor(255. * clamp(delta_raw, vec3f(0.), vec3f(1.)) + 0.5);
        if m > 0. {
            let restored = floor(((256. - m) * post + m * pre) / 256.) / 255.;
            out_canon = select(restored, canon, post == pre);
        }
    } else if mode == MODE_LERP_ENDPOINT {
        let alpha = clamp(deg * base_alpha, 0., 1.);
        if alpha > 0. {
            out_canon = clamp(mix(canon, delta_raw, alpha), vec3f(0.), vec3f(1.));
        }
    } else {
        if any(delta_raw != vec3f(0.)) && deg > 0. {
            out_canon = clamp(canon + (delta_raw * base_alpha) * deg, vec3f(0.), vec3f(1.));
        }
    }

    let final_rgb = select(out_canon, srgb_to_lin(out_canon) + excess, is_linear);
    textureStore(dst_tex, xy, maybe_quant_f16(vec4f(final_rgb, src_px.a), quant_f16));
}

fn eval_transfer_l3(out_xy: vec2i) -> vec4f {
    let base_xy = out_xy + vec2i(tp.extent.zw);
    let max_out = vec2i(tp.extent.xy) - 1;
    let max_base = vec2i(tp.l1_extent.xy) - 1;
    let linear_io = tp.l1_extent.w != 0u;
    let l3_is_u8 = (tp.l1_extent.z & TRANSFER_L3_FLAG_L3_IS_U8) != 0u;

    let raw1 = textureLoad(l1_tex, clamp(base_xy, vec2i(0), max_base), 0);
    let raw2 = textureLoad(l2_tex, clamp(base_xy, vec2i(0), max_base), 0);
    let raw3_loaded = textureLoad(l3_tex, out_xy, 0);
    let raw3 = select(raw3_loaded, vec4f(srgb_to_lin(raw3_loaded.rgb), raw3_loaded.a), l3_is_u8 && linear_io);

    let l1 = select(srgb_to_lin(raw1.rgb), max(clean3(raw1.rgb), vec3f(0.)), linear_io);
    let l2 = select(srgb_to_lin(raw2.rgb), max(clean3(raw2.rgb), vec3f(0.)), linear_io);
    let l3 = select(srgb_to_lin(raw3.rgb), max(clean3(raw3.rgb), vec3f(0.)), linear_io);

    let s1 = select(clamp(raw1.rgb, vec3f(0.), vec3f(1.)), lin_to_srgb(l1), linear_io);
    let s2 = select(clamp(raw2.rgb, vec3f(0.), vec3f(1.)), lin_to_srgb(l2), linear_io);

    if all(abs(l2 - l1) < vec3f(TRANSFER_L3_IDENTITY_EPS)) {
        return raw3;
    }
    if all(abs(l3 - l1) < vec3f(TRANSFER_L3_IDENTITY_EPS)) {
        return select(vec4f(s2, raw3.a), vec4f(raw2.rgb, raw3.a), linear_io);
    }

    let eps = tp.thresholds.x;
    let max_ratio = tp.thresholds.w;
    var mr = min((l3 + eps) / (l1 + eps), vec3f(max_ratio));

    if (tp.l1_extent.z & TRANSFER_L3_FLAG_CLEAN_NEIGHBORHOOD) != 0u && all(tp.extent.xy >= vec2u(TRANSFER_L3_MIN_CLEAN_NB_EDGE)) {
        let d21 = abs(s2 - s1);
        let l2_diff = max(d21.r, max(d21.g, d21.b));
        if l2_diff > tp.thresholds.y {
            let c_l3d = abs(l3 - l1);
            let center_l3_mag = max(c_l3d.r, max(c_l3d.g, c_l3d.b));
            let is_double_lift = max(mr.r, max(mr.g, mr.b)) > TRANSFER_L3_DOUBLE_LIFT_RATIO
                && l2_diff > TRANSFER_L3_DOUBLE_LIFT_DIFF;
            let mr_norm = mr / max(mr.r + mr.g + mr.b, eps);
            var ring = array<vec2i, 16>(
                vec2i(-8, 0), vec2i(8, 0), vec2i(0, -8), vec2i(0, 8),
                vec2i(-6, -6), vec2i(6, -6), vec2i(-6, 6), vec2i(6, 6),
                vec2i(-16, 0), vec2i(16, 0), vec2i(0, -16), vec2i(0, 16),
                vec2i(-11, -11), vec2i(11, -11), vec2i(-11, 11), vec2i(11, 11)
            );
            var w_sum = 0.;
            var sum_mr = vec3f(0.);
            for (var k = 0u; k < 16u; k++) {
                let nout = clamp(out_xy + ring[k], vec2i(0), max_out);
                let nbase = clamp(nout + vec2i(tp.extent.zw), vec2i(0), max_base);
                let nr1 = textureLoad(l1_tex, nbase, 0).rgb;
                let nr2 = textureLoad(l2_tex, nbase, 0).rgb;
                let nr3_loaded = textureLoad(l3_tex, nout, 0).rgb;
                let nr3 = select(nr3_loaded, srgb_to_lin(nr3_loaded), l3_is_u8 && linear_io);
                let nl1 = select(srgb_to_lin(nr1), max(clean3(nr1), vec3f(0.)), linear_io);
                let nl2 = select(srgb_to_lin(nr2), max(clean3(nr2), vec3f(0.)), linear_io);
                let nl3 = select(srgb_to_lin(nr3), max(clean3(nr3), vec3f(0.)), linear_io);
                let nl3_d = abs(nl3 - nl1);
                let nb_l3_mag = max(nl3_d.r, max(nl3_d.g, nl3_d.b));
                if center_l3_mag > TRANSFER_L3_CENTER_CHANGE_MIN && nb_l3_mag < TRANSFER_L3_NEIGHBOR_CHANGE_MIN {
                    continue;
                }
                let ns1 = select(clamp(nr1, vec3f(0.), vec3f(1.)), lin_to_srgb(nl1), linear_io);
                let ns2 = select(clamp(nr2, vec3f(0.), vec3f(1.)), lin_to_srgb(nl2), linear_io);
                let ndc = abs(ns2 - ns1);
                let nb_change = max(ndc.r, max(ndc.g, ndc.b));
                let nc = abs(ns2 - s2);
                let nb_col_dist = (nc.r + nc.g + nc.b) * (1. / 3.);
                let nb_mr = min((nl3 + eps) / (nl1 + eps), vec3f(max_ratio));
                let nb_mr_norm = nb_mr / max(nb_mr.r + nb_mr.g + nb_mr.b, eps);
                let mr_diff = select(
                    dot(abs(nb_mr - mr), vec3f(1.0)),
                    dot(abs(nb_mr_norm - mr_norm), vec3f(1.0)),
                    is_double_lift,
                );
                let w = exp(-nb_change * TRANSFER_L3_NB_CHANGE_DECAY - nb_col_dist * TRANSFER_L3_NB_COLOR_DECAY)
                    * exp(-mr_diff * TRANSFER_L3_NB_RATIO_DECAY);
                if w > TRANSFER_L3_NB_WEIGHT_EPS {
                    sum_mr = sum_mr + w * nb_mr;
                    w_sum = w_sum + w;
                }
            }
            if w_sum > TRANSFER_L3_NB_WEIGHT_SUM_MIN {
                let t = clamp((l2_diff - tp.thresholds.y) / TRANSFER_L3_DIFF_SMOOTH_SPAN, 0., 1.);
                let smooth_t = t * t * (3. - 2. * t);
                let conf = clamp((w_sum - TRANSFER_L3_NB_WEIGHT_SUM_MIN) / TRANSFER_L3_NB_WEIGHT_SUM_SPAN, 0., 1.);
                let blend = smooth_t * conf;
                mr = mix(mr, sum_mr / w_sum, blend);
            }
        }
    }

    var out_lin = (l2 + eps) * mr - eps;
    let c1 = max(l1.r, max(l1.g, l1.b)) - min(l1.r, min(l1.g, l1.b));
    let c3 = max(l3.r, max(l3.g, l3.b)) - min(l3.r, min(l3.g, l3.b));
    if c1 > eps && c3 < c1 * tp.thresholds.z {
        let sat_ratio = clamp(c3 / (c1 * tp.thresholds.z), 0., 1.);
        let y_out = dot(out_lin, vec3f(0.2126, 0.7152, 0.0722));
        out_lin = mix(vec3f(y_out), out_lin, sat_ratio);
    }

    let excess = select(vec3f(0.), max(clean3(raw3.rgb) - 1., vec3f(0.)), linear_io);
    let out_val = select(lin_to_srgb(out_lin), max(out_lin, vec3f(0.)) + excess, linear_io);
    return vec4f(out_val, raw3.a);
}

@compute @workgroup_size(8, 8)
fn transfer_l3(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= tp.extent.xy) { return; }
    let out_xy = vec2i(id.xy);
    let quant_f16 = (tp.l1_extent.z & TRANSFER_L3_FLAG_QUANTIZE_F16) != 0u;
    textureStore(l3_out, out_xy, maybe_quant_f16(eval_transfer_l3(out_xy), quant_f16));
}

@compute @workgroup_size(8, 8)
fn transfer_l3_u8(@builtin(global_invocation_id) id: vec3u) {
    if any(id.xy >= tp.extent.xy) { return; }
    let out_xy = vec2i(id.xy);
    let linear_io = tp.l1_extent.w != 0u;
    let px = eval_transfer_l3(out_xy);
    let rgb = select(clean3(px.rgb), lin_to_srgb(px.rgb), linear_io);
    let clamped = clamp(vec4f(rgb, px.a), vec4f(0.), vec4f(1.));
    let rounded = floor(clamped * 255. + 0.5) / 255.;
    textureStore(conv_u8_out, out_xy, rounded);
}

@compute @workgroup_size(8, 8)
fn u8_to_work(@builtin(global_invocation_id) id: vec3u) {
    let dims = textureDimensions(conv_work_out);
    if any(id.xy >= dims) { return; }
    let xy = vec2i(id.xy);
    let px = textureLoad(conv_u8_in, xy, 0);
    let rgb = select(px.rgb, srgb_to_lin(px.rgb), cp.linear_io != 0u);
    textureStore(conv_work_out, xy, vec4f(rgb, px.a));
}

@compute @workgroup_size(8, 8)
fn work_to_u8(@builtin(global_invocation_id) id: vec3u) {
    let dims = textureDimensions(conv_u8_out);
    if any(id.xy >= dims) { return; }
    let dst_xy = vec2i(id.xy);
    let src_dims = vec2i(textureDimensions(conv_work_in));
    let src_xy = clamp(dst_xy + vec2i(cp.origin_xy), vec2i(0), src_dims - 1);
    let px = textureLoad(conv_work_in, src_xy, 0);
    let rgb = select(clean3(px.rgb), lin_to_srgb(px.rgb), cp.linear_io != 0u);
    let clamped = clamp(vec4f(rgb, px.a), vec4f(0.), vec4f(1.));
    let rounded = floor(clamped * 255. + 0.5) / 255.;
    textureStore(conv_u8_out, dst_xy, rounded);
}

@compute @workgroup_size(8, 8)
fn keep_texture(@builtin(global_invocation_id) id: vec3u) {
    let dims = kp.extent.xy;
    if any(id.xy >= dims) { return; }
    let xy = vec2i(id.xy);
    let post_px = textureLoad(kt_post_tex, xy, 0);
    let flags = kp.extent.z;
    let quant_f16 = (flags & KT_FLAG_QUANTIZE_F16) != 0u;
    let gain = kp.weights.x;

    if dims.x < 3u || dims.y < 3u || gain <= 0.0 {
        textureStore(kt_dst_tex, xy, maybe_quant_f16(post_px, quant_f16));
        return;
    }

    var m = 1.0;
    if (flags & KT_FLAG_HAS_MASK) != 0u {
        if any(xy < kp.roi_rect.xy) || any(xy >= kp.roi_rect.zw) {
            textureStore(kt_dst_tex, xy, maybe_quant_f16(post_px, quant_f16));
            return;
        }
        let mdims = kp.mask_dims.xy;
        if kp.roi_rect.x == 0 && kp.roi_rect.y == 0
            && kp.roi_rect.z == i32(dims.x) && kp.roi_rect.w == i32(dims.y)
            && all(mdims == dims)
        {
            m = textureLoad(kt_mask_tex, xy, 0).r;
        } else {
            let full_roi_size = max(vec2f(kp.roi_rect.zw - kp.roi_rect.xy), vec2f(1.));
            let full_l = vec2f(xy - kp.roi_rect.xy);
            let mdims_f = max(vec2f(mdims), vec2f(1.));
            let fpos = clamp((full_l + 0.5) * (mdims_f / full_roi_size) - 0.5, vec2f(0.), mdims_f - 1.);
            let i0 = vec2i(floor(fpos));
            let i1 = min(i0 + 1, vec2i(mdims) - 1);
            let t = fpos - floor(fpos);
            m = bilerp_s(kt_mask_tex, i0, i1, t);
        }
        if m <= KT_MASK_EPS {
            textureStore(kt_dst_tex, xy, maybe_quant_f16(post_px, quant_f16));
            return;
        }
    }

    let is_linear = (flags & KT_FLAG_LINEAR_WORKING) != 0u;
    let is_soften = (flags & KT_FLAG_SOFTEN) != 0u;

    // Scale 5x5 sampling stride above 2048px so 4K/45MP keep_texture matches preview scale 1:1.
    let kt_step = max(i32(round(f32(max(dims.x, dims.y)) / 2048.0)), 1);
    var acc = vec3f(0.);
    var cnt = 0.0;
    var src_center = vec3f(0.);
    let radius = i32(KT_BOX_RADIUS);
    for (var dy = -radius; dy <= radius; dy++) {
        let ny = xy.y + dy * kt_step;
        if ny < 0 || ny >= i32(dims.y) { continue; }
        for (var dx = -radius; dx <= radius; dx++) {
            let nx = xy.x + dx * kt_step;
            if nx < 0 || nx >= i32(dims.x) { continue; }
            let raw = textureLoad(kt_src_tex, vec2i(nx, ny), 0).rgb;
            let s = select(clean3(raw), lin_to_srgb(raw), is_linear);
            acc = acc + s;
            cnt = cnt + 1.0;
            if dx == 0 && dy == 0 {
                src_center = s;
            }
        }
    }
    let low = acc / cnt;
    let post_excess = select(vec3f(0.), max(clean3(post_px.rgb) - 1., vec3f(0.)), is_linear);
    let post_canon = select(clean3(post_px.rgb), lin_to_srgb(post_px.rgb), is_linear);
    let w = clamp(gain * m, 0.0, KT_WEIGHT_MAX);
    var out_canon: vec3f;
    if !is_soften {
        let hf = clamp(src_center - low, vec3f(-KT_HF_CLAMP), vec3f(KT_HF_CLAMP));
        out_canon = clamp(post_canon + hf * w, vec3f(0.), vec3f(1.));
    } else {
        out_canon = clamp(post_canon + (low - post_canon) * w, vec3f(0.), vec3f(1.));
    }
    let final_rgb = select(out_canon, srgb_to_lin(out_canon) + post_excess, is_linear);
    textureStore(kt_dst_tex, xy, maybe_quant_f16(vec4f(final_rgb, post_px.a), quant_f16));
}
