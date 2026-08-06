//! WGSL shaders for the PixelMaster pipeline.

/// Full grading pass:
///   UV transform (distortion/keystone/rotate/zoom) -> chromatic aberration ->
///   NR prefilter (mip+1 blur) -> exposure -> WB (Kelvin for RAW / relative for raster) ->
///   4-zone tone (highlights/shadows/whites/blacks, overlapping masks) ->
///   contrast -> vibrance -> saturation -> levels -> HSL -> curve LUT ->
///   sharpen (unsharp via mip+1) -> vignette -> grain.
///
/// Operates in display (gamma) space.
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
    b10: vec4f, // face_bright, face_skin_uniform, body_skin_uniform, body_mask_enabled
    hsl: array<vec4f, 8>, // per hue sector: x=hue shift, y=saturation, z=luminance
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
};
@group(0) @binding(6) var<storage, read> faces: array<FaceData, 8>;
@group(0) @binding(7) var mask_tex: texture_2d<f32>; // semantic mask (R=skin G=teeth B=eyes A=lips)
@group(0) @binding(8) var<storage, read> anchors: array<vec4f, 512>; // liquify (ox,oy,tx,ty) x64/face
@group(0) @binding(9) var body_mask_tex: texture_2d<f32>; // SCHP exposed body skin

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

// Kelvin -> white-point RGB (linear sRGB), normalized to G=1.
// Blackbody locus (Krystek polynomials) below 4000K, CIE D-illuminant
// daylight locus above (polynomials per RawTherapee colortemp.cc).
fn kelvin2rgb(k_in: f32) -> vec3f {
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
    let X = x / y;
    let Z = (1.0 - x - y) / y;
    // XYZ -> linear sRGB (D65 matrix)
    let r =  3.2404542 * X - 1.5371385 - 0.4985314 * Z;
    let g = -0.9692660 * X + 1.8760108 + 0.0415560 * Z;
    let b =  0.0556434 * X - 0.2040259 + 1.0572252 * Z;
    return vec3f(r, g, b) / g;
}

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

fn hash12(p: vec2f) -> f32 {
    return fract(sin(dot(p, vec2f(127.1, 311.7))) * 43758.5453);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    let uv0 = transform_uv(in.uv);
    var uv = uv0;
    // --- liquify warp (IDW over per-face anchor pairs, source-uv space) ---
    if (params.b9.w > 0.5) {
        var disp = vec2f(0.0);
        var wsum = 0.0;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let fb = faces[i].bbox;
            if (fb.z <= fb.x) { continue; }
            if (params.b6c.x >= -0.5 && f32(i) != params.b6c.x) { continue; }
            if (uv0.x < fb.x - 0.08 || uv0.x > fb.z + 0.08 || uv0.y < fb.y - 0.08 || uv0.y > fb.w + 0.08) { continue; }
            for (var a = 0u; a < 64u; a = a + 1u) {
                let an = anchors[i * 64u + a];
                let dd = an.zw - an.xy;
                if (abs(dd.x) + abs(dd.y) < 1e-6) { continue; }
                let dist2 = dot(uv0 - an.xy, uv0 - an.xy);
                let w = 1.0 / (dist2 * 800.0 + 0.0005);
                disp += w * dd;
                wsum += w;
            }
        }
        if (wsum > 1e-6) {
            let d = clamp(disp / wsum, vec2f(-0.08), vec2f(0.08));
            uv = uv0 - d;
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
    let blur_c = textureSample(blur_tex, src_sampler, uv).rgb;

    // noise reduction: prefilter toward blur (before tone ops)
    let nr = clamp(params.b4.y / 100.0, 0.0, 1.0) * 0.7;
    let detail_keep = src_c - blur_c;
    src_c = mix(src_c, blur_c, nr);

    var c = src_c;

    // --- skin suite (face+skin-color masked): 磨皮/祛痘/祛油光/纹理/光泽/美白/红润 ---
    let has_skin = params.b6b.w > 0.01 || params.b6c.y > 0.01 || params.b6c.w > 0.01
        || abs(params.b6d.x) > 0.01 || params.b6d.y > 0.01 || params.b6d.z > 0.01 || params.b6d.w > 0.01
        || params.b10.x > 0.01 || params.b10.y > 0.01;
    if (has_skin) {
        var smask = 0.0;
        var member = 0.0;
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
            member = max(member, m);
            if (m <= 0.0) { continue; }
            // 五官避让：眼/鼻/嘴角关键点圆形区域不磨
            let r_eye = bw * 0.14;
            let r_nose = bw * 0.10;
            let r_mouth = bw * 0.12;
            let pts = array<vec2f, 5>(f.k01.xy, f.k01.zw, f.k23.xy, f.k23.zw, f.k4.xy);
            let rs = array<f32, 5>(r_eye, r_eye, r_nose, r_mouth, r_mouth);
            for (var k = 0; k < 5; k = k + 1) {
                let dd = distance(uv, pts[k]);
                m = m * smoothstep(rs[k] * 0.6, rs[k] * 1.3, dd);
            }
            // 肤色门控（YCbCr 范围，soft）
            let yy = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b;
            let cb = 0.564 * (c.b - yy) + 0.5;
            let cr = 0.713 * (c.r - yy) + 0.5;
            m = m * smoothstep(0.28, 0.34, cb) * (1.0 - smoothstep(0.46, 0.52, cb));
            m = m * smoothstep(0.50, 0.55, cr) * (1.0 - smoothstep(0.66, 0.72, cr));
            smask = max(smask, m);
        }
        if (params.b7.x > 0.5) {
            // 语义分割皮肤（逐像素，已排除五官），椭圆 member 只负责人脸选择过滤
            let ms = textureSampleLevel(mask_tex, src_sampler, uv0, 0.0).r;
            smask = ms * member;
        }
        if (smask > 0.001) {
            let smoothed = textureSampleLevel(blur2_tex, src_sampler, uv, 0.0).rgb;
            let lum0 = dot(c, LUMA);
            var dc = c - smoothed; // 高频细节
            // 磨皮：整体压缩细节
            dc = dc * (1.0 - min(params.b6b.w, 100.0) / 100.0 * 0.85);
            // 祛斑祛痘：负向（暗）细节抑制；质感保留=暗部保护
            let blem = min(params.b6c.y, 100.0) / 100.0;
            let neg_protect = (params.b6c.z / 100.0) * smoothstep(0.45, 0.15, lum0);
            let beff = blem * (1.0 - neg_protect);
            dc = select(dc, dc * (1.0 - beff), dc < vec3f(0.0));
            // 祛油光：正向细节抑制 + 高光收敛
            let deo = min(params.b6c.w, 100.0) / 100.0;
            dc = select(dc, dc * (1.0 - 0.7 * deo), dc > vec3f(0.0));
            // 纹理度：高频增益
            dc = dc * (1.0 + params.b6d.x / 100.0 * 0.8);
            var ps = smoothed + dc;
            // 祛油光：高光向邻域收敛（保立体感）
            let hl = smoothstep(0.70, 0.95, lum0);
            ps = ps - hl * deo * 0.18;
            // 光泽度：高光区提亮
            ps = ps + params.b6d.y / 100.0 * smoothstep(0.60, 0.90, lum0) * 0.18;
            // 面部肤色统一：色度较强、低频亮度较弱地向邻域肤色收敛，保留自然光影。
            let fu = clamp(params.b10.y / 100.0, 0.0, 1.0);
            let py = dot(ps, LUMA);
            let sy = dot(smoothed, LUMA);
            let pch = ps - vec3f(py);
            let sch = smoothed - vec3f(sy);
            ps = vec3f(py + (sy - py) * fu * 0.20) + mix(pch, sch, fu * 0.62);
            // 面部提亮：曝光式抬升，中高光滚降避免额头/鼻梁过曝。
            let fb = clamp(params.b10.x / 100.0, 0.0, 1.0);
            let roll = 1.0 - smoothstep(0.68, 0.98, dot(ps, LUMA));
            ps = ps * mix(1.0, exp2(fb * 0.55), roll);
            // 美白：明度抬升 + 微冷（冷白皮方向）
            let wh = params.b6d.z / 100.0;
            ps = ps + wh * vec3f(0.085, 0.09, 0.105) * (1.0 - lum0);
            // 红润：中间调偏暖红
            let ru = params.b6d.w / 100.0;
            let mid = smoothstep(0.15, 0.45, lum0) * (1.0 - smoothstep(0.75, 0.95, lum0));
            ps = ps + ru * mid * vec3f(0.06, -0.005, -0.015);
            c = mix(c, clamp(ps, vec3f(0.0), vec3f(1.0)), smask);
        }
    }

    // 身体肤色统一：SCHP 裸露身体皮肤内，压低局部色差并轻收敛低频明暗。
    if (params.b10.z > 0.01 && params.b10.w > 0.5) {
        var face_member = 0.0;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let f = faces[i];
            let bw = f.bbox.z - f.bbox.x;
            let bh = f.bbox.w - f.bbox.y;
            if (bw <= 0.001 || bh <= 0.001) { continue; }
            let center = vec2f((f.bbox.x + f.bbox.z) * 0.5, (f.bbox.y + f.bbox.w) * 0.5);
            let d = length(vec2f((uv0.x - center.x) / (bw * 0.68), (uv0.y - center.y) / (bh * 0.78)));
            face_member = max(face_member, 1.0 - smoothstep(0.88, 1.08, d));
        }
        let bm = textureSampleLevel(body_mask_tex, src_sampler, uv0, 0.0).r * (1.0 - face_member);
        if (bm > 0.001) {
            let lo = textureSampleLevel(blur2_tex, src_sampler, uv, 0.0).rgb;
            let u = clamp(params.b10.z / 100.0, 0.0, 1.0);
            let cy = dot(c, LUMA);
            let ly = dot(lo, LUMA);
            let cc = c - vec3f(cy);
            let lc = lo - vec3f(ly);
            let unified = vec3f(cy + (ly - cy) * u * 0.24) + mix(cc, lc, u * 0.65);
            c = mix(c, clamp(unified, vec3f(0.0), vec3f(1.0)), bm);
        }
    }

    // --- 祛黑眼圈 / 牙齿美白 / 亮眼（106 关键点聚类区域） ---
    if (params.b6e.x > 0.01 || params.b6e.y > 0.01 || params.b6e.z > 0.01 || params.b6e.w > 0.01) {
        for (var i = 0u; i < 8u; i = i + 1u) {
            let f = faces[i];
            let bw = f.bbox.z - f.bbox.x;
            if (bw <= 0.001) { continue; }
            if (params.b6c.x >= -0.5 && f32(i) != params.b6c.x) { continue; }
            let m4 = textureSampleLevel(mask_tex, src_sampler, uv0, 0.0);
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

    // exposure
    c = c * exp2(params.b0.x);

    // white balance: Kelvin (RAW, editing semantics — lower K = bluer,
    // i.e. divide by the blackbody color, 5250K neutral) or relative (raster)
    if (params.b2.x > 0.0) {
        let krgb = kelvin2rgb(5250.0) / kelvin2rgb(params.b2.x);
        c = c * krgb;
        // tint: + = magenta (r+b up / g down), - = green（Lightroom 语义）
        let m = params.b2.z / 100.0;
        c = c * vec3f(1.0 + 0.025 * m, 1.0 - 0.05 * m, 1.0 + 0.025 * m);
    } else {
        let t = params.b2.y / 100.0;
        let m = params.b2.z / 100.0;
        c = c * vec3f(1.0 + 0.1 * t + 0.025 * m, 1.0 - 0.05 * m, 1.0 - 0.1 * t + 0.025 * m);
    }

    // 4-zone tone (overlapping smooth masks, Lightroom-style linkage)
    let luma0 = dot(c, LUMA);
    let blacks_m = 1.0 - smoothstep(0.0, 0.25, luma0);
    let shadows_m = smoothstep(0.02, 0.18, luma0) * (1.0 - smoothstep(0.35, 0.65, luma0));
    let hi_m = smoothstep(0.35, 0.62, luma0) * (1.0 - smoothstep(0.82, 0.98, luma0));
    let whites_m = smoothstep(0.72, 1.0, luma0);
    c = c * (1.0 + params.b1.w / 100.0 * blacks_m * 1.0);
    c = c * (1.0 + params.b1.y / 100.0 * shadows_m * 0.55);
    c = c * (1.0 + params.b1.x / 100.0 * hi_m * 0.55);
    c = c * (1.0 + params.b1.z / 100.0 * whites_m * 1.0);

    // contrast around mid grey
    let k = 1.0 + params.b0.y / 100.0;
    c = (c - 0.18) * k + 0.18;

    // vibrance (protects already-saturated pixels), then global saturation
    let luma1 = dot(c, LUMA);
    let mx = max(c.r, max(c.g, c.b));
    let mn = min(c.r, min(c.g, c.b));
    let cur_sat = clamp((mx - mn) / max(mx, 0.001), 0.0, 1.0);
    let vib = params.b0.w / 100.0 * (1.0 - cur_sat);
    c = mix(vec3f(luma1), c, 1.0 + vib);
    let luma2 = dot(c, LUMA);
    c = mix(vec3f(luma2), c, 1.0 + params.b0.z / 100.0);

    // levels (input/output points + mid gamma)
    let in_b = params.b2.w;
    let in_w = max(params.b3.x, in_b + 0.01);
    c = clamp((c - in_b) / (in_w - in_b), vec3f(0.0), vec3f(1.0));
    let inv_g = 1.0 / max(params.b3.y, 0.05);
    c = pow(c, vec3f(inv_g));
    c = params.b3.z + c * (params.b3.w - params.b3.z);

    // HSL: 8 hue sectors
    var hsl = rgb2hsl(clamp(c, vec3f(0.0), vec3f(1.0)));
    if (hsl.y > 0.001) {
        let hue_deg = hsl.x * 360.0;
        for (var i = 0u; i < 8u; i++) {
            let center = f32(i) * 45.0;
            var dist = abs(hue_deg - center);
            dist = min(dist, 360.0 - dist);
            let w = clamp(1.0 - dist / 45.0, 0.0, 1.0);
            if (w > 0.0) {
                // hue shift: ±100 maps to ±35° (Lightroom 语义，红拉满到橙而非绿)
                hsl.x = fract(hsl.x + w * params.hsl[i].x * 0.35 / 360.0);
                hsl.y = clamp(hsl.y * (1.0 + w * params.hsl[i].y / 100.0), 0.0, 1.0);
                hsl.z = clamp(hsl.z + w * params.hsl[i].z / 200.0, 0.0, 1.0);
            }
        }
        c = hsl2rgb(hsl);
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

    // unsharp mask: re-add high-frequency detail (amount-scaled)
    let sharp_amt = params.b4.x / 100.0;
    c = c + detail_keep * sharp_amt * 1.5;

    // vignette (negative darkens corners, positive lightens)
    let vr = length((uv - vec2f(0.5)) * vec2f(1.2, 1.0)) * 2.0;
    let vmid = 0.2 + params.b5.y / 100.0 * 0.5;
    let vamt = smoothstep(vmid, 1.5, vr) * (params.b5.x / 100.0);
    c = c * (1.0 - vamt * 0.7);

    // film grain
    let gluma = dot(c, LUMA);
    let g = (hash12(uv * (800.0 * max(params.b4.w, 0.2))) - 0.5) * (params.b4.z / 100.0) * 0.35 * (1.0 - gluma * 0.6);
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
