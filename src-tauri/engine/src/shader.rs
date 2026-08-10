//! WGSL shaders for the PixelMaster pipeline.

/// Cached target-to-source similarity MLS field. Eight fixed ROI controls pin
/// the face-box boundary, so displacement is exactly zero outside the box.
pub const WARP_MLS: &str = r#"
struct FaceData {
    bbox: vec4f,
    k01: vec4f,
    k23: vec4f,
    k4: vec4f,
    eye_l: vec4f,
    eye_r: vec4f,
    mouth: vec4f,
    pad: vec4f,
    body: vec4f,
};
@group(0) @binding(0) var<storage, read> faces: array<FaceData, 8>;
@group(0) @binding(1) var<storage, read> anchors: array<vec4f, 512>;
@group(0) @binding(2) var raw_out: texture_storage_2d<rgba16float, write>;

fn boundary_point(i: u32, lo: vec2f, hi: vec2f) -> vec2f {
    let mid = (lo + hi) * 0.5;
    switch i {
        case 0u: { return lo; }
        case 1u: { return vec2f(mid.x, lo.y); }
        case 2u: { return vec2f(hi.x, lo.y); }
        case 3u: { return vec2f(hi.x, mid.y); }
        case 4u: { return hi; }
        case 5u: { return vec2f(mid.x, hi.y); }
        case 6u: { return vec2f(lo.x, hi.y); }
        default: { return vec2f(lo.x, mid.y); }
    }
}

fn metric(p: vec2f, aspect: f32) -> vec2f {
    return vec2f(p.x, p.y * aspect);
}

fn mls_weight(x: vec2f, p: vec2f, boost: f32) -> f32 {
    return boost / (dot(x - p, x - p) + 1e-7);
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
    let dims = textureDimensions(raw_out);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let uv = (vec2f(gid.xy) + 0.5) / vec2f(dims);
    let aspect = f32(dims.y) / max(f32(dims.x), 1.0);
    let x = metric(uv, aspect);
    var best_disp = vec2f(0.0);
    var best_fade = 0.0;
    var best_face = 0.0;

    for (var fi = 0u; fi < 8u; fi = fi + 1u) {
        let fb = faces[fi].bbox;
        let face_w = fb.z - fb.x;
        if (face_w <= 0.001 || fb.w <= fb.y) { break; }
        let first = anchors[fi * 64u];
        if (length(first.zw - first.xy) < 1e-6) { continue; }
        let lo = fb.xy;
        let hi = fb.zw;
        if (any(uv < lo) || any(uv > hi)) { continue; }

        var sum_w = 0.0;
        var p_bar = vec2f(0.0);
        var q_bar = vec2f(0.0);
        for (var ai = 0u; ai < 64u; ai = ai + 1u) {
            let an = anchors[fi * 64u + ai];
            if (length(an.zw - an.xy) < 1e-6) { break; }
            let p = metric(an.zw, aspect);
            let q = metric(an.xy, aspect);
            let w = mls_weight(x, p, 1.0);
            sum_w += w;
            p_bar += w * p;
            q_bar += w * q;
        }
        for (var bi = 0u; bi < 8u; bi = bi + 1u) {
            let bp = metric(boundary_point(bi, lo, hi), aspect);
            let w = mls_weight(x, bp, 4.0);
            sum_w += w;
            p_bar += w * bp;
            q_bar += w * bp;
        }
        if (sum_w <= 1e-6) { continue; }
        p_bar /= sum_w;
        q_bar /= sum_w;

        var a = 0.0;
        var b = 0.0;
        var mu = 0.0;
        for (var ai = 0u; ai < 64u; ai = ai + 1u) {
            let an = anchors[fi * 64u + ai];
            if (length(an.zw - an.xy) < 1e-6) { break; }
            let p = metric(an.zw, aspect);
            let q = metric(an.xy, aspect);
            let w = mls_weight(x, p, 1.0);
            let ph = p - p_bar;
            let qh = q - q_bar;
            a += w * dot(ph, qh);
            b += w * (ph.x * qh.y - ph.y * qh.x);
            mu += w * dot(ph, ph);
        }
        for (var bi = 0u; bi < 8u; bi = bi + 1u) {
            let bp = metric(boundary_point(bi, lo, hi), aspect);
            let w = mls_weight(x, bp, 4.0);
            let ph = bp - p_bar;
            let qh = bp - q_bar;
            a += w * dot(ph, qh);
            b += w * (ph.x * qh.y - ph.y * qh.x);
            mu += w * dot(ph, ph);
        }
        if (mu <= 1e-8) { continue; }
        let v = x - p_bar;
        let mapped_metric = q_bar + vec2f(a * v.x - b * v.y, b * v.x + a * v.y) / mu;
        let mapped = vec2f(mapped_metric.x, mapped_metric.y / max(aspect, 1e-5));
        let edge = min(min(uv.x - lo.x, hi.x - uv.x), min(uv.y - lo.y, hi.y - uv.y));
        let feather = max(face_w * 0.04, 2.0 / f32(dims.x));
        let fade = smoothstep(0.0, feather, edge);
        let disp = clamp((mapped - uv) * fade, vec2f(-0.08), vec2f(0.08));
        if (fade > best_fade) {
            best_fade = fade;
            best_disp = disp;
            best_face = f32(fi + 1u);
        }
    }
    textureStore(raw_out, vec2i(gid.xy), vec4f(best_disp, 1.0, best_face));
}
"#;

/// Jacobian scan reduces per-pixel determinants to one conservative confidence
/// per face. A separate apply pass prevents raw/final texture aliasing.
pub const WARP_VALIDATE: &str = r#"
@group(0) @binding(0) var raw_field: texture_2d<f32>;
struct Minima { values: array<atomic<u32>, 8>, };
@group(0) @binding(1) var<storage, read_write> minima: Minima;

fn mapping_at(p: vec2i, dims: vec2i) -> vec2f {
    let pc = clamp(p, vec2i(0), dims - vec2i(1));
    let uv = (vec2f(pc) + 0.5) / vec2f(dims);
    return uv + textureLoad(raw_field, pc, 0).xy;
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
    let udims = textureDimensions(raw_field);
    if (gid.x >= udims.x || gid.y >= udims.y) { return; }
    let p = vec2i(gid.xy);
    let raw = textureLoad(raw_field, p, 0);
    if (raw.w < 0.5) { return; }
    let dims = vec2i(udims);
    let m = mapping_at(p, dims);
    var dx: vec2f;
    var dy: vec2f;
    if (p.x + 1 < dims.x) {
        dx = (mapping_at(p + vec2i(1, 0), dims) - m) * f32(dims.x);
    } else {
        dx = (m - mapping_at(p - vec2i(1, 0), dims)) * f32(dims.x);
    }
    if (p.y + 1 < dims.y) {
        dy = (mapping_at(p + vec2i(0, 1), dims) - m) * f32(dims.y);
    } else {
        dy = (m - mapping_at(p - vec2i(0, 1), dims)) * f32(dims.y);
    }
    let det = dx.x * dy.y - dx.y * dy.x;
    var confidence = 1.0;
    if (det < 0.2) {
        confidence = clamp(det / 0.2, 0.0, 1.0);
    }
    let face_index = min(u32(round(raw.w)) - 1u, 7u);
    atomicMin(&minima.values[face_index], u32(round(confidence * 1000000.0)));
}
"#;

pub const WARP_APPLY: &str = r#"
@group(0) @binding(0) var raw_field: texture_2d<f32>;
struct Minima { values: array<atomic<u32>, 8>, };
@group(0) @binding(1) var<storage, read_write> minima: Minima;
@group(0) @binding(2) var final_out: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
    let dims = textureDimensions(final_out);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let p = vec2i(gid.xy);
    let raw = textureLoad(raw_field, p, 0);
    if (raw.w < 0.5) {
        textureStore(final_out, p, vec4f(0.0));
        return;
    }
    let face_index = min(u32(round(raw.w)) - 1u, 7u);
    let confidence = f32(atomicLoad(&minima.values[face_index])) / 1000000.0;
    textureStore(final_out, p, vec4f(raw.xy * confidence, confidence, 1.0));
}
"#;

/// Source-relative coarse dark channel. R stores normalized dark ratio and G stores
/// source linear luma for the edge-aware refinement and full-resolution upsampling.
pub const DEHAZE_COARSE: &str = r#"
struct Meta {
    ambient_linear: vec3f,
    source_linear: f32,
};
@group(0) @binding(0) var source_tex: texture_2d<f32>;
@group(0) @binding(1) var<uniform> config: Meta;
@group(0) @binding(2) var output_tex: texture_storage_2d<rgba16float, write>;
const LUMA: vec3f = vec3f(0.2126, 0.7152, 0.0722);

fn srgb_decode_ch(c_in: f32) -> f32 {
    let c = max(c_in, 0.0);
    if (c <= 0.04045) { return c / 12.92; }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn source_linear_at(p: vec2i, dims: vec2i) -> vec3f {
    let sample = textureLoad(source_tex, clamp(p, vec2i(0), dims - vec2i(1)), 0).rgb;
    if (config.source_linear > 0.5) { return max(sample, vec3f(0.0)); }
    return vec3f(srgb_decode_ch(sample.r), srgb_decode_ch(sample.g), srgb_decode_ch(sample.b));
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
    let udims = textureDimensions(output_tex);
    if (gid.x >= udims.x || gid.y >= udims.y) { return; }
    let dims = vec2i(udims);
    let center = vec2i(gid.xy);
    let center_linear = source_linear_at(center, dims);
    let guide_luma = dot(center_linear, LUMA);
    var dark = min(
        center_linear.r / max(config.ambient_linear.r, 1e-4),
        min(
            center_linear.g / max(config.ambient_linear.g, 1e-4),
            center_linear.b / max(config.ambient_linear.b, 1e-4),
        ),
    );
    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let sample = source_linear_at(center + vec2i(ox, oy), dims);
            if (abs(dot(sample, LUMA) - guide_luma) > 0.08) { continue; }
            let normalized = sample / max(config.ambient_linear, vec3f(1e-4));
            dark = min(dark, min(normalized.r, min(normalized.g, normalized.b)));
        }
    }
    textureStore(output_tex, center, vec4f(clamp(dark, 0.0, 1.0), guide_luma, 0.0, 1.0));
}
"#;

/// Edge-aware coarse refinement. This is the reduced-resolution counterpart of
/// darktable/RawTherapee guided transmission smoothing, implemented as a bounded
/// 13-tap joint bilateral filter to keep source-load cost predictable.
pub const DEHAZE_REFINE: &str = r#"
@group(0) @binding(0) var raw_tex: texture_2d<f32>;
@group(0) @binding(1) var output_tex: texture_storage_2d<rgba16float, write>;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3u) {
    let udims = textureDimensions(output_tex);
    if (gid.x >= udims.x || gid.y >= udims.y) { return; }
    let dims = vec2i(udims);
    let center_coord = vec2i(gid.xy);
    let center = textureLoad(raw_tex, center_coord, 0);
    var weighted_dark = 0.0;
    var weight_sum = 0.0;
    for (var oy = -2; oy <= 2; oy = oy + 1) {
        for (var ox = -2; ox <= 2; ox = ox + 1) {
            if (abs(ox) + abs(oy) > 2) { continue; }
            let coord = clamp(center_coord + vec2i(ox, oy), vec2i(0), dims - vec2i(1));
            let sample = textureLoad(raw_tex, coord, 0);
            let distance2 = f32(ox * ox + oy * oy);
            let guide_delta = sample.g - center.g;
            let spatial = exp(-distance2 / (2.0 * 1.15 * 1.15));
            let range = exp(-(guide_delta * guide_delta) / (2.0 * 0.08 * 0.08));
            let weight = spatial * range;
            weighted_dark += sample.r * weight;
            weight_sum += weight;
        }
    }
    textureStore(
        output_tex,
        center_coord,
        vec4f(weighted_dark / max(weight_sum, 1e-5), center.g, 0.0, 1.0),
    );
}
"#;

/// Full grading pass:
///   source encoding boundary -> portrait/inpaint suite -> linear exposure/WB/calibration ->
///   shared monotone luma-preserving tone -> levels -> HSL -> curve LUT -> detail output.
///
/// Raster sources arrive as display sRGB. Linear RAW sources are encoded exactly once after
/// sampling so the existing portrait and inpaint contracts remain display-referred.
pub const ADJUST: &str = r#"
struct Params {
    b0: vec4f, // exposure, contrast, saturation, vibrance
    b1: vec4f, // highlights, shadows, whites, blacks
    b2: vec4f, // kelvin (0=off), temperature, tint, levels_in_black
    b3: vec4f, // levels_in_white, levels_gamma, levels_out_black, levels_out_white
    b4: vec4f, // sharpen, noise_reduction, grain_amount, grain_size
    b5: vec4f, // vignette, vignette_mid, distortion, chromatic_aberration
    b6: vec4f, // keystone_v, keystone_h, rotate (deg), zoom
    b6b: vec4f, // pan_x, pan_y, apply_curve, skin_smooth
    b6c: vec4f, // active_face (-1=all), blemish, keep_texture, deoil
    b6d: vec4f, // skin_texture, skin_glow, skin_whiten, skin_ruddy
    b6e: vec4f, // dark_circle, teeth_white, eye_bright, eye_red
    b7: vec4f,  // mask_enabled, face_slim, face_small, v_face
    b8: vec4f,  // chin_len, chin_sharp, eye_size, eye_dist
    b9: vec4f,  // nose_size, mouth_size, mouth_width, warp_enabled
    b10: vec4f, // face_bright, face_skin_uniform, body_skin_uniform, body_mask_mode
    hsl: array<vec4f, 8>, // per hue sector: x=hue shift, y=saturation, z=luminance
    lv_in_b: vec4f,  // per-channel levels: input black (rgb)
    lv_in_w: vec4f,  // input white
    lv_gamma: vec4f, // mid gamma
    lv_out_b: vec4f, // output black
    lv_out_w: vec4f, // output white
    b11: vec4f, // brightness, texture, clarity, dehaze
    ce: array<vec4f, 12>, // 4 个选区 × 3 vec4：[active,hue,sat,light] [hueW,hueS,lightW,lightS] [shiftH,shiftS,shiftL,uniform]
    ce_mask: vec4f, // show_mask, -, -, -
    b16: vec4f, // cg_sh_h, cg_sh_s, cg_sh_l, cg_mid_h
    b17: vec4f, // cg_mid_s, cg_mid_l, cg_hi_h, cg_hi_s
    b18: vec4f, // cg_hi_l, cg_blend, cg_balance, preview_detail_scale
    b19: vec4f, // sharpen_radius, sharpen_detail, color_noise, source_linear
    b20: vec4f, // 校准矩阵行 0 (rgb)，w = 启用标志
    b21: vec4f, // 校准矩阵行 1
    b22: vec4f, // 校准矩阵行 2
    b23: vec4f, // lt_mask(0/1/2), lt_exposure, lt_contrast, lt_brightness
    b24: vec4f, // lt_highlights, lt_shadows, lt_whites, lt_blacks
    b25: vec4f, // lt_texture, lt_clarity, lt_dehaze, lt_vibrance
    b26: vec4f, // lt_saturation, ambient.r, ambient.g, ambient.b
};
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var curve_lut: texture_2d<f32>;
@group(0) @binding(4) var blur_tex: texture_2d<f32>; // next mip level (cheap gaussian)
@group(0) @binding(5) var blur2_tex: texture_2d<f32>; // mip+2 (stronger blur for skin)
struct FaceData {
    bbox: vec4f, // x1,y1,x2,y2 in uv
    k01: vec4f,  // kp0.xy, kp1.xy (eyes)
    k23: vec4f,  // kp2.xy (nose), kp3.xy (mouth l)
    k4: vec4f,   // kp4.xy (mouth r), pad
    eye_l: vec4f,  // cx,cy,r,pad (106-landmark cluster)
    eye_r: vec4f,
    mouth: vec4f,  // cx,cy,rx,ry
    pad: vec4f,
    body: vec4f,  // x=body RGBA slot + 1, 0=unbound
};
@group(0) @binding(6) var<storage, read> faces: array<FaceData, 8>;
@group(0) @binding(7) var mask_tex: texture_2d<f32>; // semantic mask (R=skin G=teeth B=eyes A=lips/hair)
@group(0) @binding(8) var dehaze_tex: texture_2d<f32>; // cached source-relative refined dark ratio + guide luma
@group(0) @binding(9) var body_mask_tex: texture_2d<f32>; // legacy union in R or four person slots in RGBA
@group(0) @binding(10) var warp_field_tex: texture_2d<f32>; // cached source-uv offset, confidence, valid
struct InpaintPatchData {
    source_rect: vec4f, // source uv: x, y, width, height
    atlas_rect: vec4f,  // atlas uv: x, y, width, height
};
@group(0) @binding(11) var<storage, read> inpaint_patches: array<InpaintPatchData, 16>;
@group(0) @binding(12) var inpaint_atlas: texture_2d<f32>; // display-encoded sRGB bytes, matching source texture

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var out: VsOut;
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    out.pos = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2f(xy.x, 1.0 - xy.y);
    return out;
}

const LUMA: vec3f = vec3f(0.2126, 0.7152, 0.0722);

// Kelvin -> xy 白点色度（Kim et al. 三次样条 / RawTherapee colortemp.cc）。
// <4000K 普朗克轨迹，>=4000K CIE D 日光轨迹。
fn kelvin2xy(k_in: f32) -> vec2f {
    let k = clamp(k_in, 1667.0, 25000.0);
    var x: f32; var y: f32;
    if (k < 4000.0) {
        x = -0.2661239e9 / (k*k*k) - 0.2343589e6 / (k*k) + 0.8776956e3 / k + 0.179910;
        y = -1.1063814*x*x*x - 1.34811020*x*x + 2.18555832*x - 0.20219683;
    } else {
        if (k <= 7000.0) {
            x = -4.6070e9 / (k*k*k) + 2.9678e6 / (k*k) + 0.09911e3 / k + 0.244063;
        } else {
            x = -2.0064e9 / (k*k*k) + 1.9018e6 / (k*k) + 0.24748e3 / k + 0.237040;
        }
        y = -3.0 * x*x + 2.87 * x - 0.275;
    }
    return vec2f(x, y);
}

// Bradford CAT 矩阵（WGSL mat3x3f 为列主序构造）
const BRADFORD_M = mat3x3f(
    vec3f(0.8951, -0.7502, 0.0389),
    vec3f(0.2664, 1.7135, -0.0685),
    vec3f(-0.1614, 0.0367, 1.0296),
);
const BRADFORD_MI = mat3x3f(
    vec3f(0.9869929, 0.4323053, -0.0085287),
    vec3f(-0.1470543, 0.5183603, 0.0400428),
    vec3f(0.1599627, 0.0492912, 0.9684867),
);
const SRGB2XYZ = mat3x3f(
    vec3f(0.4124564, 0.2126729, 0.0193339),
    vec3f(0.3575761, 0.7151522, 0.1191920),
    vec3f(0.1804375, 0.0721750, 0.9503041),
);
const XYZ2SRGB = mat3x3f(
    vec3f(3.2404542, -0.9692660, 0.0556434),
    vec3f(-1.5371385, 1.8760108, -0.2040259),
    vec3f(-0.4985314, 0.0415560, 1.0572252),
);

fn transform_uv(uv: vec2f) -> vec2f {
    var p = uv - vec2f(0.5);
    // lens distortion (radial, barrel<->pincushion)
    let r2 = dot(p, p);
    p = p * (1.0 + params.b5.z / 100.0 * 0.3 * r2);
    // keystone (projective approx)
    let w = 1.0 + params.b6.x / 100.0 * p.y * 0.8 + params.b6.y / 100.0 * p.x * 0.8;
    p = p / max(w, 0.05);
    // rotate
    let a = params.b6.z * 0.01745329252;
    let cs = cos(a);
    let sn = sin(a);
    p = vec2f(cs * p.x - sn * p.y, sn * p.x + cs * p.y);
    // zoom + pan (pan applied in zoomed space: full zoom-independent feel)
    p = p / max(params.b6.w, 0.05) + vec2f(params.b6b.x, params.b6b.y);
    return p + vec2f(0.5);
}

fn rgb2hsl(c: vec3f) -> vec3f {
    let maxc = max(c.r, max(c.g, c.b));
    let minc = min(c.r, min(c.g, c.b));
    let l = (maxc + minc) * 0.5;
    if (maxc == minc) {
        return vec3f(0.0, 0.0, l);
    }
    let d = maxc - minc;
    var s: f32;
    if (l > 0.5) {
        s = d / (2.0 - maxc - minc);
    } else {
        s = d / (maxc + minc);
    }
    var h: f32;
    if (maxc == c.r) {
        h = (c.g - c.b) / d;
        if (c.g < c.b) {
            h = h + 6.0;
        }
    } else if (maxc == c.g) {
        h = (c.b - c.r) / d + 2.0;
    } else {
        h = (c.r - c.g) / d + 4.0;
    }
    return vec3f(h / 6.0, s, l);
}

fn hue2rgb(p: f32, q: f32, t_in: f32) -> f32 {
    var t = fract(t_in);
    if (t < 1.0 / 6.0) { return p + (q - p) * 6.0 * t; }
    if (t < 0.5) { return q; }
    if (t < 2.0 / 3.0) { return p + (q - p) * (2.0 / 3.0 - t) * 6.0; }
    return p;
}

fn hsl2rgb(hsl: vec3f) -> vec3f {
    if (hsl.y == 0.0) {
        return vec3f(hsl.z);
    }
    var q: f32;
    if (hsl.z < 0.5) {
        q = hsl.z * (1.0 + hsl.y);
    } else {
        q = hsl.z + hsl.y - hsl.z * hsl.y;
    }
    let p = 2.0 * hsl.z - q;
    return vec3f(
        hue2rgb(p, q, hsl.x + 1.0 / 3.0),
        hue2rgb(p, q, hsl.x),
        hue2rgb(p, q, hsl.x - 1.0 / 3.0),
    );
}

fn srgb_decode_ch(c_in: f32) -> f32 {
    let c = max(c_in, 0.0);
    if (c <= 0.04045) { return c / 12.92; }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_encode_ch(c_in: f32) -> f32 {
    let c = max(c_in, 0.0);
    if (c <= 0.0031308) { return 12.92 * c; }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn srgb_decode3(c: vec3f) -> vec3f {
    return vec3f(srgb_decode_ch(c.r), srgb_decode_ch(c.g), srgb_decode_ch(c.b));
}

fn srgb_encode3(c: vec3f) -> vec3f {
    return vec3f(srgb_encode_ch(c.r), srgb_encode_ch(c.g), srgb_encode_ch(c.b));
}

fn apply_luma_target(c: vec3f, y_new: f32) -> vec3f {
    let y = dot(c, LUMA);
    if (y <= 1e-5) { return vec3f(max(y_new, 0.0)); }
    return c * clamp(y_new / y, 0.0, 64.0);
}

fn highlight_shoulder_y(y: f32) -> f32 {
    if (y <= 1.0) { return y; }
    return 1.0 + log2(max(y, 1.0)) * 0.35;
}

fn exposure_linear(c_display: vec3f, exposure: f32) -> vec3f {
    var out = srgb_decode3(c_display) * exp2(exposure);
    let y = dot(out, LUMA);
    if (y > 1.0) { out = apply_luma_target(out, highlight_shoulder_y(y)); }
    return out;
}

fn global_linear_color(c_display: vec3f) -> vec3f {
    var out = exposure_linear(c_display, params.b0.x);
    let tint = params.b2.z / 100.0;
    let reference_kelvin = select(5250.0, 6500.0, params.b19.w > 0.5);
    var source_kelvin = reference_kelvin;
    if (params.b2.x > 0.0) {
        source_kelvin = params.b2.x;
    } else if (abs(params.b2.y) > 0.001) {
        source_kelvin = 1000000.0
            / (1000000.0 / reference_kelvin - 80.0 * params.b2.y / 100.0);
    }
    if (abs(source_kelvin - reference_kelvin) > 0.01 || abs(tint) > 0.001) {
        var source_xy = kelvin2xy(source_kelvin);
        source_xy.x -= tint * 0.02;
        source_xy.y += tint * 0.05;
        let destination_xy = kelvin2xy(reference_kelvin);
        let source_white = vec3f(
            source_xy.x / source_xy.y,
            1.0,
            (1.0 - source_xy.x - source_xy.y) / source_xy.y,
        );
        let destination_white = vec3f(
            destination_xy.x / destination_xy.y,
            1.0,
            (1.0 - destination_xy.x - destination_xy.y) / destination_xy.y,
        );
        let ratio = (BRADFORD_M * destination_white) / (BRADFORD_M * source_white);
        let xyz = SRGB2XYZ * out;
        out = XYZ2SRGB * (BRADFORD_MI * ((BRADFORD_M * xyz) * ratio));
        out = max(out, vec3f(0.0));
    }
    if (params.b20.w > 0.5) {
        out = vec3f(
            dot(params.b20.xyz, out),
            dot(params.b21.xyz, out),
            dot(params.b22.xyz, out),
        );
        out = max(out, vec3f(0.0));
    }
    return out;
}

fn monotone_tangent(left: f32, right: f32) -> f32 {
    if (left <= 0.0 || right <= 0.0) { return 0.0; }
    return 2.0 * left * right / (left + right);
}

fn monotone_segment(
    x: f32,
    x0: f32,
    x1: f32,
    y0: f32,
    y1: f32,
    m0: f32,
    m1: f32,
) -> f32 {
    let width = x1 - x0;
    let t = clamp((x - x0) / width, 0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * width * m0
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * width * m1;
}

// Five display-luma knots with non-negative secants and harmonic-mean tangents.
// The construction is monotone for every slider combination, including ±100 extremes.
fn four_zone_y(y_in: f32, zones: vec4f) -> f32 {
    let z = zones / 100.0; // highlights, shadows, whites, blacks
    var y0 = max(0.0, z.w * 0.04);
    var y1 = max(y0 + 0.002, 0.18 + z.w * 0.10 + z.y * 0.10);
    var y2 = max(y1 + 0.002, 0.50 + z.y * 0.04 + z.x * 0.04);
    var y3 = max(y2 + 0.002, 0.82 + z.x * 0.10 + z.z * 0.10);
    var y4 = max(y3 + 0.002, 1.00 + z.z * 0.04);

    let d0 = (y1 - y0) / 0.18;
    let d1 = (y2 - y1) / 0.32;
    let d2 = (y3 - y2) / 0.32;
    let d3 = (y4 - y3) / 0.18;
    let m1 = monotone_tangent(d0, d1);
    let m2 = monotone_tangent(d1, d2);
    let m3 = monotone_tangent(d2, d3);
    let y = max(y_in, 0.0);
    if (y < 0.18) { return monotone_segment(y, 0.0, 0.18, y0, y1, d0, m1); }
    if (y < 0.50) { return monotone_segment(y, 0.18, 0.50, y1, y2, m1, m2); }
    if (y < 0.82) { return monotone_segment(y, 0.50, 0.82, y2, y3, m2, m3); }
    if (y <= 1.0) { return monotone_segment(y, 0.82, 1.0, y3, y4, m3, d3); }
    return y4 + (y - 1.0) * d3;
}

fn detail_shape(detail: f32, edge_reference: f32) -> f32 {
    let damp = 1.0 / (1.0 + edge_reference * 6.0);
    return detail / (1.0 + abs(detail) * 3.0) * damp;
}

// Joint-bilateral upsampling of the cached source-relative refined dark map.
fn dehaze_dark_ratio(uv: vec2f, full_guide_luma: f32) -> f32 {
    let dimensions = vec2f(textureDimensions(dehaze_tex, 0));
    let texel = 1.0 / max(dimensions, vec2f(1.0));
    let offsets = array<vec2f, 5>(
        vec2f(0.0),
        vec2f(1.0, 0.0),
        vec2f(-1.0, 0.0),
        vec2f(0.0, 1.0),
        vec2f(0.0, -1.0),
    );
    var weighted_dark = 0.0;
    var weight_sum = 0.0;
    for (var index = 0u; index < 5u; index = index + 1u) {
        let sample_uv = clamp(uv + offsets[index] * texel, vec2f(0.0), vec2f(1.0));
        let sample = textureSampleLevel(dehaze_tex, src_sampler, sample_uv, 0.0);
        let guide_delta = sample.g - full_guide_luma;
        let spatial = select(0.72, 1.0, index == 0u);
        let range = exp(-(guide_delta * guide_delta) / (2.0 * 0.06 * 0.06));
        let weight = spatial * range;
        weighted_dark += sample.r * weight;
        weight_sum += weight;
    }
    return clamp(weighted_dark / max(weight_sum, 1e-5), 0.0, 1.0);
}

struct ToneArgs {
    contrast: f32,
    brightness: f32,
    zones: vec4f,
    texture: f32,
    clarity: f32,
    dehaze: f32,
    vibrance: f32,
    saturation: f32,
};

fn apply_vibrance_saturation(c_in: vec3f, vibrance: f32, saturation: f32, dehaze: f32) -> vec3f {
    var out = c_in;
    let y = dot(out, LUMA);
    let chroma = out - vec3f(y);
    let delta = clamp(length(chroma), 0.0, 1.0);
    let vib = vibrance / 100.0 / 1.4;
    let vib_gain = select(vib * (1.0 - pow(delta, abs(vib))), 0.0, abs(vib) < 1e-6);
    out = vec3f(y) + chroma * max(1.0 + vib_gain + dehaze / 100.0 * 0.25, 0.0);

    let sat = clamp(saturation / 100.0, -1.0, 1.0);
    let y2 = dot(out, LUMA);
    if (sat < 0.0) {
        return mix(out, vec3f(y2), -sat);
    }
    return vec3f(y2) + (out - vec3f(y2)) * (1.0 + sat);
}

fn apply_tone_after_exposure(
    c_in: vec3f,
    source: vec3f,
    blur: vec3f,
    blur2: vec3f,
    uv: vec2f,
    ambient_display: vec3f,
    detail_scale: f32,
    args: ToneArgs,
) -> vec3f {
    var out = c_in;
    let dehaze = args.dehaze / 100.0;
    if (abs(dehaze) > 0.001) {
        let ambient = clamp(ambient_display, vec3f(0.05), vec3f(1.0));
        let full_guide_luma = dot(srgb_decode3(clamp(source, vec3f(0.0), vec3f(1.0))), LUMA);
        let dark = dehaze_dark_ratio(uv, full_guide_luma);
        // RawTherapee maps strength linearly to a maximum DCP omega of 0.9.
        let omega = 0.9 * abs(dehaze);
        let input_linear = srgb_decode3(clamp(out, vec3f(0.0), vec3f(1.0)));
        let ambient_linear = srgb_decode3(ambient);
        var transmission = clamp(1.0 - omega * dark, 0.1, 1.0);
        var recovered: vec3f;
        if (dehaze > 0.0) {
            // RT's `tl` bound prevents the inverse haze equation from creating
            // negative channels without imposing an arbitrary high fixed floor.
            let normalized = input_linear / max(ambient_linear, vec3f(1e-4));
            let nonnegative_floor = 1.001 - min(normalized.r, min(normalized.g, normalized.b));
            transmission = max(transmission, clamp(nonnegative_floor, 0.1, 1.0));
            recovered = (input_linear - ambient_linear * (1.0 - transmission)) / transmission;
        } else {
            recovered = input_linear * transmission + ambient_linear * (1.0 - transmission);
        }
        out = srgb_encode3(max(recovered, vec3f(0.0)));
    }
    var y = dot(out, LUMA);
    out = apply_luma_target(out, four_zone_y(y, args.zones));

    let bright = args.brightness / 100.0;
    if (abs(bright) > 0.001) {
        let exponent = select(1.0 - bright, 1.0 / (1.0 + bright), bright >= 0.0);
        y = dot(out, LUMA);
        out = apply_luma_target(out, pow(max(y, 0.0), exponent));
    }

    let contrast_exponent = 1.0 + args.contrast / 100.0 * 0.45;
    y = dot(out, LUMA);
    // Exact IEC 61966-2-1 encoding of scene-linear 18% middle grey.
    const CONTRAST_PIVOT: f32 = 0.46135613;
    var contrast_y = pow(max(y, 1e-6) / CONTRAST_PIVOT, contrast_exponent) * CONTRAST_PIVOT;
    if (contrast_exponent > 1.0) { contrast_y = highlight_shoulder_y(contrast_y); }
    out = apply_luma_target(out, contrast_y);

    let texture_amount = args.texture / 100.0;
    if (abs(texture_amount) > 0.001) {
        let fine = dot(source, LUMA) - dot(blur, LUMA);
        let medium = dot(blur, LUMA) - dot(blur2, LUMA);
        let shaped = detail_shape(fine * 0.9 + medium * 0.6, abs(medium));
        out += vec3f(shaped * texture_amount * 1.35 * detail_scale);
    }
    let clarity_amount = args.clarity / 100.0;
    if (abs(clarity_amount) > 0.001) {
        let medium = dot(source, LUMA) - dot(blur2, LUMA);
        let mid_weight = max(1.0 - abs(dot(out, LUMA) * 2.0 - 1.0), 0.0);
        out += vec3f(
            detail_shape(medium, abs(medium)) * clarity_amount * 0.75 * mid_weight * detail_scale,
        );
    }
    return apply_vibrance_saturation(out, args.vibrance, args.saturation, args.dehaze);
}

fn hash12(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}

fn value_noise(p: vec2f) -> f32 {
    let cell = floor(p);
    var fraction = fract(p);
    fraction = fraction * fraction * (vec2f(3.0) - 2.0 * fraction);
    let top = mix(hash12(cell), hash12(cell + vec2f(1.0, 0.0)), fraction.x);
    let bottom = mix(
        hash12(cell + vec2f(0.0, 1.0)),
        hash12(cell + vec2f(1.0, 1.0)),
        fraction.x,
    );
    return mix(top, bottom, fraction.y);
}

fn skin_color_gate(c: vec3f) -> f32 {
    let y = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
    let cb = 0.564 * (c.b - y) + 0.5;
    let cr = 0.713 * (c.r - y) + 0.5;
    return smoothstep(0.28, 0.34, cb) * (1.0 - smoothstep(0.46, 0.52, cb))
        * smoothstep(0.50, 0.55, cr) * (1.0 - smoothstep(0.66, 0.72, cr));
}

/// Mask-aware joint bilateral low-frequency estimate. The sample spacing is
/// face-relative, so the same control behaves consistently on preview/export.
fn bilateral_skin(uv: vec2f, center: vec3f, face_w: f32) -> vec3f {
    let tex_size = vec2f(textureDimensions(src_tex, 0));
    let y_aspect = tex_size.y / max(tex_size.x, 1.0);
    let step_uv = vec2f(face_w * 0.012, face_w * 0.012 / max(y_aspect, 1e-4));
    var sum = center;
    var wsum = 1.0;
    for (var oy = -2; oy <= 2; oy = oy + 1) {
        for (var ox = -2; ox <= 2; ox = ox + 1) {
            if (ox == 0 && oy == 0) { continue; }
            if (abs(ox) + abs(oy) > 2) { continue; }
            let po = vec2f(f32(ox), f32(oy));
            let suv = clamp(uv + po * step_uv, vec2f(0.0), vec2f(1.0));
            var sample_c = textureSampleLevel(src_tex, src_sampler, suv, 0.0).rgb;
            if (params.b19.w > 0.5) { sample_c = srgb_encode3(sample_c); }
            let delta = sample_c - center;
            let dy = dot(delta, LUMA);
            let chroma_delta = delta - vec3f(dy);
            let range_d = abs(dy) * 1.15 + length(chroma_delta);
            let range_w = exp(-(range_d * range_d) / (2.0 * 0.075 * 0.075));
            let spatial_w = exp(-dot(po, po) / (2.0 * 1.15 * 1.15));
            var mask_w = 0.0;
            if (params.b7.x > 0.5) {
                mask_w = textureSampleLevel(mask_tex, src_sampler, suv, 0.0).r;
            } else {
                mask_w = skin_color_gate(sample_c);
            }
            let w = spatial_w * range_w * mask_w;
            sum += sample_c * w;
            wsum += w;
        }
    }
    return sum / max(wsum, 1e-5);
}

fn apply_inpaint(source_uv: vec2f, base: vec3f) -> vec4f {
    var color = base;
    var coverage = 0.0;
    let atlas_size = vec2f(textureDimensions(inpaint_atlas, 0));
    let half_texel = 0.5 / max(atlas_size, vec2f(1.0));
    for (var i = 0u; i < 16u; i = i + 1u) {
        let repair_meta = inpaint_patches[i];
        if (repair_meta.source_rect.z <= 0.0 || repair_meta.source_rect.w <= 0.0) { continue; }
        let local = (source_uv - repair_meta.source_rect.xy) / repair_meta.source_rect.zw;
        if (local.x < 0.0 || local.x > 1.0 || local.y < 0.0 || local.y > 1.0) { continue; }
        let atlas_min = repair_meta.atlas_rect.xy + half_texel;
        let atlas_max = repair_meta.atlas_rect.xy + repair_meta.atlas_rect.zw - half_texel;
        let atlas_uv = clamp(repair_meta.atlas_rect.xy + local * repair_meta.atlas_rect.zw, atlas_min, atlas_max);
        let repaired = textureSampleLevel(inpaint_atlas, src_sampler, atlas_uv, 0.0);
        color = mix(color, repaired.rgb, repaired.a);
        coverage = mix(coverage, 1.0, repaired.a);
    }
    return vec4f(color, coverage);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let uv0 = transform_uv(in.uv);
    var uv = uv0;
    // --- cached inverse warp field (target -> source, source-uv space) ---
    // Similarity MLS and Jacobian validation run only when anchors change.
    if (params.b9.w > 0.5) {
        let field = textureSampleLevel(warp_field_tex, src_sampler, uv0, 0.0);
        var d = field.xy;
        if (field.w > 0.5 && params.b7.x > 0.5) {
            let semantic = textureSampleLevel(mask_tex, src_sampler, uv0, 0.0);
            let mask_size = vec2f(textureDimensions(mask_tex, 0));
            let mask_coord = vec2i(clamp(floor(uv0 * mask_size), vec2f(0.0), mask_size - 1.0));
            let semantic_class = textureLoad(mask_tex, mask_coord, 0);
            let lips_or_face_detail = step(0.75, semantic.a);
            let face_content = max(max(semantic.r, semantic.g), max(semantic.b, lips_or_face_detail));
            // Hair is a discrete class (A=128), so use nearest texel. Linear
            // alpha would pass through 0.5 at every A=255 lip boundary.
            let hair = 1.0 - smoothstep(0.02, 0.08, abs(semantic_class.a - 0.502));
            d *= face_content * (1.0 - hair);
        }
        if (field.w > 0.5) {
            uv = uv0 + d;
        }
    }
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return vec4f(0.0, 0.0, 0.0, 1.0);
    }

    // chromatic aberration: radial channel split
    let ca_off = (uv - vec2f(0.5)) * (params.b5.w / 100.0) * 0.006;
    var src_c = vec3f(
        textureSample(src_tex, src_sampler, uv + ca_off).r,
        textureSample(src_tex, src_sampler, uv).g,
        textureSample(src_tex, src_sampler, uv - ca_off).b,
    );
    var blur_c = textureSample(blur_tex, src_sampler, uv).rgb;
    var blur2_c = textureSample(blur2_tex, src_sampler, uv).rgb;
    if (params.b19.w > 0.5) {
        src_c = srgb_encode3(src_c);
        blur_c = srgb_encode3(blur_c);
        blur2_c = srgb_encode3(blur2_c);
    }

    // noise reduction: 多尺度预滤波（强度越大参考越粗的 mip 层——2x box 只去最高频噪，
    // 压不住中频噪点；darktable denoise 类模块均为多尺度）
    let nr = clamp(params.b4.y / 100.0, 0.0, 1.0);
    let nr_target = mix(blur_c, blur2_c, nr);
    src_c = mix(src_c, nr_target, nr * 0.85);
    // 减少杂色（LR color NR）：色度替换为 mip+2 模糊层色度，亮度细节保留
    let cnr = clamp(params.b19.z / 100.0, 0.0, 1.0);
    if (cnr > 0.001) {
        let lum_s = dot(src_c, LUMA);
        let lum_b2 = dot(blur2_c, LUMA);
        src_c = mix(src_c, vec3f(lum_s) + (blur2_c - vec3f(lum_b2)), cnr);
    }
    // LaMa assets are source-coordinate overlays and therefore follow the same
    // inverse warp as the source. Composite before all color/tone adjustments.
    // Original-source unsharp detail is suppressed by repair alpha so removed
    // objects and blemishes cannot be reintroduced later in the pipeline.
    let inpainted = apply_inpaint(uv, src_c);
    src_c = inpainted.rgb;

    var c = src_c;

    // --- skin suite (face+skin-color masked): 磨皮/祛痘/祛油光/纹理/光泽/美白/红润 ---
    let has_skin = params.b6b.w > 0.01 || params.b6c.y > 0.01 || params.b6c.w > 0.01
        || abs(params.b6d.x) > 0.01 || params.b6d.y > 0.01 || params.b6d.z > 0.01 || params.b6d.w > 0.01
        || params.b10.x > 0.01 || params.b10.y > 0.01;
    if (has_skin) {
        var smask = 0.0;
        var member = 0.0;
        var filter_face_w = 0.20;
        var skin_ref = vec3f(0.72, 0.54, 0.46);
        for (var i = 0u; i < 8u; i = i + 1u) {
            let f = faces[i];
            let bw = f.bbox.z - f.bbox.x;
            let bh = f.bbox.w - f.bbox.y;
            if (bw <= 0.001 || bh <= 0.001) { continue; }
            if (params.b6c.x >= -0.5 && f32(i) != params.b6c.x) { continue; }
            let cx = (f.bbox.x + f.bbox.z) * 0.5;
            let cy = (f.bbox.y + f.bbox.w) * 0.5;
            let ex = bw * 0.62;
            let ey = bh * 0.72;
            let d = length(vec2f((uv.x - cx) / ex, (uv.y - cy) / ey));
            var m = 1.0 - smoothstep(0.72, 1.0, d);
            if (m > member) {
                member = m;
                filter_face_w = bw;
                if (f.pad.w > 0.5) { skin_ref = f.pad.xyz; }
            }
            if (m <= 0.0) { continue; }
            if (params.b7.x <= 0.5) {
                // 无分割模型时，五官几何避让并使用软肤色门控。
                let r_eye = bw * 0.14;
                let r_nose = bw * 0.10;
                let r_mouth = bw * 0.12;
                let pts = array<vec2f, 5>(f.k01.xy, f.k01.zw, f.k23.xy, f.k23.zw, f.k4.xy);
                let rs = array<f32, 5>(r_eye, r_eye, r_nose, r_mouth, r_mouth);
                for (var k = 0; k < 5; k = k + 1) {
                    let dd = distance(uv, pts[k]);
                    m *= smoothstep(rs[k] * 0.6, rs[k] * 1.3, dd);
                }
                m *= skin_color_gate(c);
                smask = max(smask, m);
            }
        }
        if (params.b7.x > 0.5) {
            // 语义分割皮肤（逐像素，已排除五官），椭圆 member 只负责人脸选择过滤
            let ms = textureSampleLevel(mask_tex, src_sampler, uv, 0.0).r;
            smask = ms * member;
        }
        if (smask > 0.001) {
            var low = c;
            let needs_low = params.b6b.w > 0.01 || params.b6c.y > 0.01 || params.b6c.w > 0.01
                || abs(params.b6d.x) > 0.01 || params.b10.x > 0.01 || params.b10.y > 0.01;
            if (needs_low) { low = bilateral_skin(uv, c, filter_face_w); }
            let lum0 = dot(c, LUMA);
            var detail = c - low;
            // 磨皮：联合双边低频保住五官/轮廓边缘，高频保留设硬下限以保毛孔。
            let smooth_amount = clamp(params.b6b.w / 100.0, 0.0, 1.0);
            let texture_floor = mix(0.25, 0.65, clamp(params.b6c.z / 100.0, 0.0, 1.0));
            detail *= mix(1.0, texture_floor, smooth_amount);
            // 祛斑祛痘：仅抑制暗向细节，质感滑杆同时保护暗部。
            let blem = clamp(params.b6c.y / 100.0, 0.0, 1.0);
            let shadow_protect = clamp(params.b6c.z / 100.0, 0.0, 1.0)
                * (1.0 - smoothstep(0.16, 0.48, lum0));
            detail = select(detail, detail * (1.0 - blem * (1.0 - shadow_protect)), detail < vec3f(0.0));
            // 祛油光：只压正向高频；纹理度作用于剩余高频。
            let deo = clamp(params.b6c.w / 100.0, 0.0, 1.0);
            detail = select(detail, detail * (1.0 - 0.70 * deo), detail > vec3f(0.0));
            detail *= 1.0 + params.b6d.x / 100.0 * 0.8;
            var ps = low + detail;
            let hl = smoothstep(0.70, 0.95, lum0);
            ps -= hl * deo * 0.18;
            ps += params.b6d.y / 100.0 * smoothstep(0.60, 0.90, lum0) * 0.18;

            // 肤色统一只修正联合双边低频的色度，并限制单次改变量；原始光影和纹理保持。
            let fu = clamp(params.b10.y / 100.0, 0.0, 1.0);
            let low_y = dot(low, LUMA);
            let ref_y = dot(skin_ref, LUMA);
            let low_chroma = low - vec3f(low_y);
            let ref_chroma = skin_ref - vec3f(ref_y);
            let chroma_fix = clamp(ref_chroma - low_chroma, vec3f(-0.12), vec3f(0.12));
            ps += chroma_fix * fu * 0.55;
            ps += clamp(ref_y - low_y, -0.12, 0.12) * fu * 0.08;

            // 面部提亮作用于 log-luma 的低频照明，高光用幂曲线自然压缩，细节按比例重建。
            let fb = clamp(params.b10.x / 100.0, 0.0, 1.0);
            if (fb > 1e-6) {
                let py = max(dot(ps, LUMA), 1e-4);
                let illum = max(low_y, 1e-4);
                let detail_log = clamp(log2(py) - log2(illum), -0.45, 0.45);
                let lifted_illum = 1.0 - pow(max(1.0 - illum, 1e-4), 1.0 + fb * 0.55);
                let lifted_y = clamp(lifted_illum * exp2(detail_log * (1.0 - fb * 0.04)), 0.0, 0.985);
                ps *= lifted_y / py;
            }

            let wh = params.b6d.z / 100.0;
            ps += wh * vec3f(0.085, 0.09, 0.105) * (1.0 - lum0);
            let ru = params.b6d.w / 100.0;
            let mid = smoothstep(0.15, 0.45, lum0) * (1.0 - smoothstep(0.75, 0.95, lum0));
            ps += ru * mid * vec3f(0.06, -0.005, -0.015);
            c = mix(c, clamp(ps, vec3f(0.0), vec3f(1.0)), smask);
        }
    }

    // 身体肤色统一：legacy 模式保留全局均值与多人单人安全降级；instance
    // 模式按 RGBA slot 找到绑定脸，只使用该人物的肤色参考。
    if (params.b10.z > 0.01 && params.b10.w > 0.5) {
        let body_masks = textureSampleLevel(body_mask_tex, src_sampler, uv, 0.0);
        var face_member = 0.0;
        var body_mask = 0.0;
        var body_ref = vec3f(0.72, 0.54, 0.46);
        if (params.b10.w < 1.5) {
            var face_count = 0.0;
            var ref_sum = vec3f(0.0);
            var ref_count = 0.0;
            for (var i = 0u; i < 8u; i = i + 1u) {
                let f = faces[i];
                let bw = f.bbox.z - f.bbox.x;
                let bh = f.bbox.w - f.bbox.y;
                if (bw <= 0.001 || bh <= 0.001) { break; }
                face_count += 1.0;
                let selected = params.b6c.x < -0.5 || f32(i) == params.b6c.x;
                if (selected && f.pad.w > 0.5) {
                    ref_sum += f.pad.xyz;
                    ref_count += 1.0;
                }
                let center = vec2f((f.bbox.x + f.bbox.z) * 0.5, (f.bbox.y + f.bbox.w) * 0.5);
                let d = length(vec2f((uv.x - center.x) / (bw * 0.68), (uv.y - center.y) / (bh * 0.78)));
                face_member = max(face_member, 1.0 - smoothstep(0.88, 1.08, d));
            }
            if (ref_count > 0.5) { body_ref = ref_sum / ref_count; }
            let person_scope_ok = params.b6c.x < -0.5 || face_count < 1.5;
            body_mask = body_masks.r * select(0.0, 1.0, person_scope_ok);
        } else {
            for (var i = 0u; i < 8u; i = i + 1u) {
                let f = faces[i];
                let bw = f.bbox.z - f.bbox.x;
                let bh = f.bbox.w - f.bbox.y;
                if (bw <= 0.001 || bh <= 0.001) { break; }
                let center = vec2f((f.bbox.x + f.bbox.z) * 0.5, (f.bbox.y + f.bbox.w) * 0.5);
                let d = length(vec2f((uv.x - center.x) / (bw * 0.68), (uv.y - center.y) / (bh * 0.78)));
                face_member = max(face_member, 1.0 - smoothstep(0.88, 1.08, d));
                let selected = params.b6c.x < -0.5 || f32(i) == params.b6c.x;
                if (!selected || f.pad.w <= 0.5 || f.body.x < 0.5) { continue; }
                let slot = min(u32(f.body.x) - 1u, 3u);
                let person_mask = body_masks[slot];
                if (person_mask > body_mask) {
                    body_mask = person_mask;
                    body_ref = f.pad.xyz;
                }
            }
        }
        let bm = body_mask * (1.0 - face_member);
        if (bm > 0.001) {
            let u = clamp(params.b10.z / 100.0, 0.0, 1.0);
            let cy = dot(c, LUMA);
            let ry = dot(body_ref, LUMA);
            let chroma = c - vec3f(cy);
            let ref_chroma = body_ref - vec3f(ry);
            let chroma_fix = clamp(ref_chroma - chroma, vec3f(-0.12), vec3f(0.12));
            let unified = c + chroma_fix * u * 0.48;
            c = mix(c, clamp(unified, vec3f(0.0), vec3f(1.0)), bm);
        }
    }

    // --- 祛黑眼圈 / 牙齿美白 / 亮眼（106 关键点聚类区域） ---
    if (params.b6e.x > 0.01 || params.b6e.y > 0.01 || params.b6e.z > 0.01 || params.b6e.w > 0.01) {
        let m4 = textureSampleLevel(mask_tex, src_sampler, uv, 0.0);
        for (var i = 0u; i < 8u; i = i + 1u) {
            let f = faces[i];
            let bw = f.bbox.z - f.bbox.x;
            if (bw <= 0.001) { continue; }
            if (params.b6c.x >= -0.5 && f32(i) != params.b6c.x) { continue; }
            let use_mask = params.b7.x > 0.5;
            // 祛黑眼圈：眼下区（眼簇下缘延伸带）
            if (params.b6e.x > 0.01 && f.eye_l.z > 0.0) {
                for (var e = 0; e < 2; e = e + 1) {
                    let ec = select(f.eye_l.xyz, f.eye_r.xyz, e == 1);
                    let dx = (uv.x - ec.x) / (ec.z * 1.15);
                    let dy = (uv.y - ec.y - ec.z * 0.85) / (ec.z * 0.75);
                    var m = (1.0 - smoothstep(0.55, 1.0, length(vec2f(dx, dy))))
                        * step(ec.y, uv.y);
                    if (use_mask) { m = m * m4.r; } // 只作用于皮肤
                    if (m > 0.001) {
                        let lift = params.b6e.x / 100.0 * m;
                        c = c + lift * (0.35 - min(dot(c, LUMA), 0.35)) * 0.9;
                    }
                }
            }
            // 牙齿美白：嘴簇内圈，降黄 + 明度
            if (params.b6e.y > 0.01 && f.mouth.z > 0.0) {
                let dx = (uv.x - f.mouth.x) / (f.mouth.z * 0.72);
                let dy = (uv.y - f.mouth.y) / (f.mouth.w * 0.55);
                var m = 1.0 - smoothstep(0.6, 1.0, length(vec2f(dx, dy)));
                if (use_mask) {
                    // 牙齿类（嘴唇已排除），乘椭圆限定在该人脸
                    m = m4.g * (1.0 - smoothstep(0.9, 1.3, length(vec2f(dx, dy))));
                }
                if (m > 0.001) {
                    let tw = params.b6e.y / 100.0 * m;
                    let lumt = dot(c, LUMA);
                    // 降黄：蓝通道抬升 + 去饱和；明度微抬
                    c = c + tw * vec3f(0.02, 0.03, 0.075);
                    c = mix(c, vec3f(lumt), tw * 0.45) + tw * 0.04;
                }
            }
            // 亮眼 / 祛红血丝：眼簇内
            if ((params.b6e.z > 0.01 || params.b6e.w > 0.01) && f.eye_l.z > 0.0) {
                for (var e = 0; e < 2; e = e + 1) {
                    let ec = select(f.eye_l.xyz, f.eye_r.xyz, e == 1);
                    let d = distance(uv, ec.xy) / ec.z;
                    var m = 1.0 - smoothstep(0.7, 1.1, d);
                    if (use_mask) { m = max(m4.b, m4.r * 0.0) * (1.0 - smoothstep(1.0, 1.6, d)); }
                    if (m > 0.001) {
                        let lume = dot(c, LUMA);
                        let sat_proxy = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
                        // 亮眼：眼白（低饱和高亮）提亮，瞳孔（低亮）微增对比
                        let eb = params.b6e.z / 100.0 * m;
                        let white_mask = smoothstep(0.5, 0.7, lume) * (1.0 - smoothstep(0.10, 0.22, sat_proxy));
                        c = c + eb * white_mask * 0.14;
                        let iris_mask = 1.0 - smoothstep(0.25, 0.5, lume);
                        c = mix(c, (c - vec3f(lume)) * (1.0 + eb * 0.35) + vec3f(lume), iris_mask);
                        // 祛红血丝：红色显著超出绿蓝的像素压回
                        let red_excess = c.r - (c.g + c.b) * 0.5;
                        let red_mask = smoothstep(0.05, 0.14, red_excess);
                        c.r = c.r - params.b6e.w / 100.0 * m * red_mask * red_excess * 0.8;
                    }
                }
            }
        }
    }

    // Transform the pixel and atmospheric light through the same exposure/WB/calibration domain.
    // RAW uses LibRaw's fixed D65 daylight reference; raster retains the 5250K relative center.
    c = global_linear_color(c);
    let global_ambient = srgb_encode3(global_linear_color(clamp(params.b26.yzw, vec3f(0.0), vec3f(1.0))));
    c = srgb_encode3(c);

    let global_tone = ToneArgs(
        params.b0.y,
        params.b11.x,
        params.b1,
        params.b11.y,
        params.b11.z,
        params.b11.w,
        params.b0.w,
        params.b0.z,
    );
    c = apply_tone_after_exposure(
        c,
        src_c,
        blur_c,
        blur2_c,
        uv,
        global_ambient,
        1.0 - inpainted.a,
        global_tone,
    );

    // 局部影调：主体/背景蒙版内的影调链（公式与全局一致，参数独立）
    if (params.b23.x > 0.5) {
        // 主体 = 人物并集：body slot 蒙版取最大（含衣物），脸部椭圆并入
        let body_masks = textureSampleLevel(body_mask_tex, src_sampler, uv, 0.0);
        var subject = max(max(body_masks.r, body_masks.g), max(body_masks.b, body_masks.a));
        for (var i = 0u; i < 8u; i++) {
            let f = faces[i];
            let bw = f.bbox.z - f.bbox.x;
            let bh = f.bbox.w - f.bbox.y;
            if (bw <= 0.001 || bh <= 0.001) { break; }
            let fcenter = vec2f((f.bbox.x + f.bbox.z) * 0.5, (f.bbox.y + f.bbox.w) * 0.5);
            let dd = length(vec2f((uv.x - fcenter.x) / (bw * 0.68), (uv.y - fcenter.y) / (bh * 0.78)));
            subject = max(subject, 1.0 - smoothstep(0.9, 1.1, dd));
        }
        var lm = select(1.0 - subject, subject, params.b23.x < 1.5);
        if (lm > 0.001) {
            let local_linear = exposure_linear(c, params.b23.y);
            let local_ambient = srgb_encode3(exposure_linear(global_ambient, params.b23.y));
            let local_tone = ToneArgs(
                params.b23.z,
                params.b23.w,
                params.b24,
                params.b25.x,
                params.b25.y,
                params.b25.z,
                params.b25.w,
                params.b26.x,
            );
            let lc = apply_tone_after_exposure(
                srgb_encode3(local_linear),
                src_c,
                blur_c,
                blur2_c,
                uv,
                local_ambient,
                1.0 - inpainted.a,
                local_tone,
            );
            c = mix(c, lc, lm);
        }
    }

    // levels (input/output points + mid gamma)
    let in_b = params.b2.w;
    let in_w = max(params.b3.x, in_b + 0.01);
    c = clamp((c - in_b) / (in_w - in_b), vec3f(0.0), vec3f(1.0));
    let inv_g = 1.0 / max(params.b3.y, 0.05);
    c = pow(c, vec3f(inv_g));
    c = params.b3.z + c * (params.b3.w - params.b3.z);

    // per-channel levels（master 之后按通道再映射；恒等值 0/1/1/0/1）
    let li_b = params.lv_in_b.xyz;
    let li_w = max(params.lv_in_w.xyz, li_b + vec3f(0.01));
    c = clamp((c - li_b) / (li_w - li_b), vec3f(0.0), vec3f(1.0));
    let ich_g = vec3f(1.0) / max(params.lv_gamma.xyz, vec3f(0.05));
    c = pow(c, ich_g);
    c = params.lv_out_b.xyz + c * (params.lv_out_w.xyz - params.lv_out_b.xyz);

    // HSL: 8 hue sectors
    var hsl = rgb2hsl(clamp(c, vec3f(0.0), vec3f(1.0)));
    let hsl_src = hsl; // 色彩编辑器选区基于 HSL 调整前的颜色（避免反馈漂移）
    if (hsl.y > 0.001) {
        let hue_deg = hsl.x * 360.0;
        let sector_centers = array<f32, 8>(0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 320.0);
        for (var i = 0u; i < 8u; i++) {
            let center = sector_centers[i];
            var dist = abs(hue_deg - center);
            dist = min(dist, 360.0 - dist);
            // 窄平台 + 平滑衰减：±8° 全权重，±32° 归零。
            // 原 ±45° 线性三角窗会让暗棕发色（hue≈25-35°）吃红区 ~1/3 权重
            let w = 1.0 - smoothstep(8.0, 32.0, dist);
            if (w > 0.0) {
                // hue shift: ±100 maps to ±35° (Lightroom 语义，红拉满到橙而非绿)
                hsl.x = fract(hsl.x + w * params.hsl[i].x * 0.35 / 360.0);
                hsl.y = clamp(hsl.y * (1.0 + w * params.hsl[i].y / 100.0), 0.0, 1.0);
                // 明亮度：中点加权（黑白端点不动）+ 幅度收敛，防止硬 clamp 出死黑/死白块
                hsl.z = clamp(hsl.z + w * params.hsl[i].z / 100.0 * 0.3 * (1.0 - abs(hsl.z * 2.0 - 1.0)), 0.0, 1.0);
            }
        }
        c = hsl2rgb(hsl);
    }

    // 色彩编辑器：多选区（色相扇形 × 亮度带）+ 偏移 + 均匀度 + 蒙版并集预览
    var ce_w_max = 0.0;
    for (var si = 0u; si < 4u; si++) {
        let s0 = params.ce[si * 3u];
        let s1 = params.ce[si * 3u + 1u];
        let s2 = params.ce[si * 3u + 2u];
        if (s0.x < 0.5) { continue; }
        let ce_hue = s0.y;
        let ce_sat = s0.z / 100.0;
        let ce_lit = s0.w / 100.0;
        let ce_hs = s1.y / 100.0;
        let ce_ls = s1.w / 100.0;
        var dhue = abs(hsl_src.x * 360.0 - ce_hue);
        dhue = min(dhue, 360.0 - dhue);
        let hw = 1.0 - smoothstep(s1.x, s1.x + max(ce_hs * 60.0, 1.0), dhue);
        let dlit = abs(hsl_src.z - ce_lit);
        let lw = 1.0 - smoothstep(s1.z / 100.0, s1.z / 100.0 + max(ce_ls * 0.25, 0.005), dlit);
        // 饱和度维度（色轮扇形是色相×饱和度二维的）：
        // - 饱和差 >12% 开始衰减，>35% 不选中（防止高饱和选区带上低饱和像素）
        // - 高饱和选区中，近灰像素（S<14%）强制衰减（灰地面 hue 落窗内也不选中）
        // - 低饱和选区（编辑灰色本身）时，近灰像素只按亮度带选中
        var w = hw * lw;
        if (hsl_src.y < 0.04) {
            w = lw * (1.0 - smoothstep(0.15, 0.25, ce_sat));
        } else {
            let dsat = abs(hsl_src.y - ce_sat);
            var sw = 1.0 - smoothstep(0.12, 0.35, dsat);
            if (ce_sat > 0.25) {
                sw = min(sw, smoothstep(0.04, 0.14, hsl_src.y));
            }
            w = w * sw;
        }
        ce_w_max = max(ce_w_max, w);
        if (params.ce_mask.x < 0.5 && w > 0.001) {
            var ce = rgb2hsl(clamp(c, vec3f(0.0), vec3f(1.0)));
            // 均匀度：选中区域的色相/饱和度拉向拾取中心（Capture One uniformity）
            let uni = s2.w / 100.0 * w;
            if (uni > 0.001) {
                var dh2 = ce_hue / 360.0 - ce.x;
                dh2 = dh2 - floor(dh2 + 0.5);
                ce.x = fract(ce.x + dh2 * uni);
                ce.y = mix(ce.y, ce_sat, uni);
            }
            // 偏移：色相 ±100=±35°（同 HSL 语义）；饱和倍增；明度中点加权防爆端点
            ce.x = fract(ce.x + w * s2.x * 0.35 / 360.0);
            ce.y = clamp(ce.y * (1.0 + w * s2.y / 100.0), 0.0, 1.0);
            ce.z = clamp(ce.z + w * s2.z / 200.0 * (1.0 - abs(ce.z * 2.0 - 1.0)), 0.0, 1.0);
            c = hsl2rgb(ce);
        }
    }
    if (params.ce_mask.x > 0.5) {
        // 蒙版预览（所有选区并集）：未选中区域压暗成灰。
        // ce_w_max=0 也必须进入这里，否则完全未选中的像素会错误保留原色。
        let lum = dot(c, LUMA);
        c = mix(vec3f(lum) * 0.25, c, ce_w_max);
    }

    // tone curves: per-channel first (LUT .g/.b/.a = R/G/B), then master (.x)
    if (params.b6b.z > 0.5) {
    c = vec3f(
        textureSample(curve_lut, src_sampler, vec2f(clamp(c.r, 0.0, 1.0), 0.5)).g,
        textureSample(curve_lut, src_sampler, vec2f(clamp(c.g, 0.0, 1.0), 0.5)).b,
        textureSample(curve_lut, src_sampler, vec2f(clamp(c.b, 0.0, 1.0), 0.5)).a,
    );
    c = vec3f(
        textureSample(curve_lut, src_sampler, vec2f(clamp(c.r, 0.0, 1.0), 0.5)).r,
        textureSample(curve_lut, src_sampler, vec2f(clamp(c.g, 0.0, 1.0), 0.5)).r,
        textureSample(curve_lut, src_sampler, vec2f(clamp(c.b, 0.0, 1.0), 0.5)).r,
    );
    }

    // 颜色分级（LR Color Grading）：阴影/中间调/高光三轮染色 + 明度偏移。
    // 高斯权重分区（σ 由「混合」控制重叠度），「平衡」偏移中间调轴心。
    let cg_on = abs(params.b16.y) + abs(params.b17.x) + abs(params.b17.w)
        + abs(params.b16.z) + abs(params.b17.y) + abs(params.b18.x) > 0.01;
    if (cg_on) {
        let lumg = clamp(dot(c, LUMA), 0.0, 1.0);
        let pivot = clamp(0.5 + params.b18.z / 100.0 * 0.25, 0.2, 0.8);
        let blend = params.b18.y / 100.0;
        let sig_e = 0.18 + blend * 0.25; // 阴影/高光 σ
        let sig_m = 0.22 + blend * 0.30; // 中间调 σ
        let sh_w = exp(-lumg * lumg / (2.0 * sig_e * sig_e));
        let hi_w = exp(-(1.0 - lumg) * (1.0 - lumg) / (2.0 * sig_e * sig_e));
        let mid_w = exp(-(lumg - pivot) * (lumg - pivot) / (2.0 * sig_m * sig_m));
        // 染色向量 = 色轮颜色 − 中灰，按饱和度和区域权重缩放
        var tint_v = (hsl2rgb(vec3f(params.b16.x / 360.0, 1.0, 0.5)) - vec3f(0.5)) * (params.b16.y / 100.0) * sh_w;
        tint_v = tint_v + (hsl2rgb(vec3f(params.b16.w / 360.0, 1.0, 0.5)) - vec3f(0.5)) * (params.b17.x / 100.0) * mid_w;
        tint_v = tint_v + (hsl2rgb(vec3f(params.b17.z / 360.0, 1.0, 0.5)) - vec3f(0.5)) * (params.b17.w / 100.0) * hi_w;
        c = c + tint_v * 0.4;
        // 明度偏移：中点加权，不推动黑白端点
        let lumw = 1.0 - abs(lumg * 2.0 - 1.0);
        let lshift = (params.b16.z * sh_w + params.b17.y * mid_w + params.b18.x * hi_w) / 100.0;
        c = clamp(c + vec3f(lshift * 0.3 * lumw), vec3f(0.0), vec3f(1.0));
    }

    // unsharp mask（LR 语义）：半径选频段（mip+1 细 ↔ mip+2 粗），
    // 细节阈值抑制弱纹理——低细节只锐化强边缘（抑光晕/噪点），高细节保留全频段
    // unsharp mask（darktable sharpen / RT USM 语义）：只对亮度做，色度不动——
    // 逐通道锐化会放大色度高频产生彩色镶边。高斯宽基底（mip+1/+2 混合）高通，
    // amount 上限 2.0（darktable 同）；「细节」阈值抑制弱纹理防噪点放大。
    let sharp_amt = params.b4.x / 150.0 * params.b18.w;
    let rad_t = clamp((params.b19.x - 0.5) / 2.5, 0.0, 1.0);
    let wide_blur = mix(blur_c, blur2_c, 0.35 + rad_t * 0.45);
    let sharp_detail = (dot(src_c, LUMA) - dot(wide_blur, LUMA)) * (1.0 - inpainted.a);
    let dthr = (1.0 - params.b19.y / 100.0) * 0.02;
    let keep = smoothstep(dthr, dthr * 2.5 + 1e-4, abs(sharp_detail));
    c = c + vec3f(sharp_detail * keep * sharp_amt * 2.0);

    // vignette (negative darkens corners, positive lightens)
    let vr = length((uv - vec2f(0.5)) * vec2f(1.2, 1.0)) * 2.0;
    let vmid = 0.2 + params.b5.y / 100.0 * 0.5;
    let vamt = smoothstep(vmid, 1.5, vr) * (params.b5.x / 100.0);
    c = c * (1.0 - vamt * 0.7);

    // film grain
    let gluma = dot(c, LUMA);
    // Film grain is generated in output-pixel space. UV-frequency noise aliases at
    // preview mips and produces a visible grid/moire pattern. Size <= 1 is independent
    // per-pixel noise; larger sizes use smoothly interpolated value noise.
    let grain_size = max(params.b4.w, 0.2);
    let grain_noise = select(
        hash12(floor(in.pos.xy)),
        value_noise(in.pos.xy / grain_size),
        grain_size > 1.0,
    );
    let g = (grain_noise - 0.5) * (params.b4.z / 100.0) * 0.35 * (1.0 - gluma * 0.6);
    c = c + g;

    return vec4f(clamp(c, vec3f(0.0), vec3f(1.0)), 1.0);
}
"#;

/// 2x box downsample for the mipmap pyramid (bilinear tap suffices for f16).
pub const DOWNSAMPLE: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var out: VsOut;
    let xy = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u));
    out.pos = vec4f(xy * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2f(xy.x, 1.0 - xy.y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return textureSample(src_tex, src_sampler, in.uv);
}
"#;
