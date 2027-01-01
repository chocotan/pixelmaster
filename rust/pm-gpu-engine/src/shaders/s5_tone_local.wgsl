// Apply global and local tone controls in linear sRGB for SDR.
/*@tone-boundary*/
fn native_hdr() -> bool { return false; }
fn write_display(xy: vec2<i32>, display: vec3<f32>, detailed: vec3<f32>, alpha: f32) {
    textureStore(output_image,xy,vec4(clamp(display,vec3(0.0),vec3(1.0)),alpha));
}
/*@end*/
override STRUCTURE_ENABLED: bool = true;
struct ToneParams {
    basic: vec4<f32>, endpoints: vec4<f32>, white_balance: vec4<f32>,
    wb_matrix: array<vec4<f32>, 3>, calibration: array<vec4<f32>, 3>,
    statistics: vec4<f32>, detail: vec4<f32>, sharpen: vec4<f32>,
    source: vec4<f32>, resources: vec4<u32>,
}
@group(0) @binding(0) var source_image: texture_2d<f32>;
@group(0) @binding(1) var output_image: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> p: ToneParams;
@group(0) @binding(3) var detail_image: texture_2d<f32>;
@group(0) @binding(4) var support_image: texture_2d<f32>;
@group(0) @binding(5) var local_image: texture_2d_array<f32>;
@group(0) @binding(6) var local_coordinates: texture_2d<f32>;

@group(0) @binding(7) var<storage, read> tone_luts: array<f32>;

fn clean(v: f32) -> f32 { return select(0.0, v, v == v && abs(v) <= 65504.0); }
fn clean3(v: vec3<f32>) -> vec3<f32> { return max(vec3(clean(v.x), clean(v.y), clean(v.z)), vec3(0.0)); }
fn clean4(v: vec4<f32>) -> vec4<f32> { return vec4(clean(v.x), clean(v.y), clean(v.z), clean(v.w)); }
fn lum(v: vec3<f32>) -> f32 { return v.x * 0.2126 + v.y * 0.7152 + v.z * 0.0722; }
fn smooth_unit(v: f32) -> f32 { let t = clamp(v, 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }
fn srgb(v: f32) -> f32 { let x = max(v, 0.0); return select(1.055 * pow(x, 1.0 / 2.4) - 0.055, x * 12.92, x <= 0.0031308); }
fn linear(v: f32) -> f32 { let x = clamp(v, 0.0, 1.0); return select(pow(max((x + 0.055) / 1.055, 0.0), 2.4), x / 12.92, x <= 0.04045); }
fn log_positive(v: f32) -> f32 { return log(max(clean(v), 1.0 / 65536.0)) * 1.4426950408889634; }
fn response(v: f32) -> f32 { let x = clamp(v / 100.0, -1.0, 1.0); return x * (0.65 + 0.35 * abs(x)); }
fn white_x(kelvin: f32) -> f32 {
    let k = clamp(kelvin, 1667.0, 25000.0);
    if k < 4000.0 { return -0.2661239e9 / (k*k*k) - 0.2343589e6 / (k*k) + 0.8776956e3 / k + 0.179910; }
    if k <= 7000.0 { return -4.6070e9 / (k*k*k) + 2.9678e6 / (k*k) + 0.09911e3 / k + 0.244063; }
    return -2.0064e9 / (k*k*k) + 1.9018e6 / (k*k) + 0.24748e3 / k + 0.237040;
}
fn white_y(kelvin: f32, x: f32) -> f32 {
    if clamp(kelvin, 1667.0, 25000.0) < 4000.0 { return -1.1063814*x*x*x - 1.34811020*x*x + 2.18555832*x - 0.20219683; }
    return -3.0*x*x + 2.87*x - 0.275;
}
fn wb_dot(v: vec3<f32>, w: vec3<f32>) -> f32 {
    // Match native_wb_dot's reduction order. Implicit multiply/add
    // contraction can change a half-float tie on a source reload.
    let products = fma(v, w, vec3(0.0));
    return fma(1.0, fma(1.0, products.x, products.y), products.z);
}
fn cat_cone(v: vec3<f32>) -> vec3<f32> {
    return vec3(wb_dot(v,vec3(0.401288,0.650173,-0.051461)),
        wb_dot(v,vec3(-0.250268,1.204414,0.045854)),
        wb_dot(v,vec3(-0.002079,0.048952,0.953127)));
}
const WB_INV_CAT = array<vec3<f32>,3>(vec3(1.8620679,-1.0112546,0.1491868),vec3(0.3875265,0.6214474,-0.0089740),vec3(-0.0158415,-0.0341229,1.0499644));
const WB_RGB = array<vec3<f32>,3>(vec3(3.2404542,-1.5371385,-0.4985314),vec3(-0.9692660,1.8760108,0.0415560),vec3(0.0556434,-0.2040259,1.0572252));
/*@wb-from-cone*/
fn wb_from_cone(cone: vec3<f32>) -> vec3<f32> {
    let a=vec3(wb_dot(cone,WB_INV_CAT[0]),wb_dot(cone,WB_INV_CAT[1]),wb_dot(cone,WB_INV_CAT[2]));
    return clean3(vec3(wb_dot(a,WB_RGB[0]),wb_dot(a,WB_RGB[1]),wb_dot(a,WB_RGB[2])));
}
/*@end*/
fn raw_wb(rgb: vec3<f32>) -> vec3<f32> {
    let raw = p.white_balance.x > 0.0;
    let reference_k = select(5250.0, 6500.0, raw);
    let relative_k = 1000000.0 / (1000000.0 / 5250.0 - 80.0 * clamp(p.white_balance.y / 100.0, -1.0, 1.0));
    let k = select(relative_k, clamp(p.white_balance.x, 1667.0, 25000.0), raw);
    let tint = clamp(p.white_balance.z / 100.0, -1.0, 1.0);
    var sx = white_x(k) - tint * 0.02;
    var sy = white_y(k, white_x(k)) + tint * 0.05;
    var dx = white_x(reference_k);
    var dy = white_y(reference_k, dx);
    if p.sharpen.w > 0.5 && p.calibration[1].w > 1e-4 && p.calibration[2].w > 1e-4 {
        sx = p.calibration[1].w;
        sy = p.calibration[2].w;
        if !raw && p.wb_matrix[0].w > 1e-4 && p.wb_matrix[1].w > 1e-4 {
            dx = p.wb_matrix[0].w;
            dy = p.wb_matrix[1].w;
        }
    }
    // At identity a CAT round trip can push individual channels of raster
    // white across 1.0 into the linear HDR branch at negative EV. The optional
    // native matrix still runs separately after exposure.
    if !raw && abs(sx-dx) < 1e-6 && abs(sy-dy) < 1e-6 {
        return clean3(rgb);
    }
    let xyz = vec3(wb_dot(rgb,vec3(0.4124564,0.3575761,0.1804375)),
        wb_dot(rgb,vec3(0.2126729,0.7151522,0.0721750)),
        wb_dot(rgb,vec3(0.0193339,0.1191920,0.9503041)));
    let cone = cat_cone(xyz) * (cat_cone(vec3(dx/dy, 1.0, (1.0-dx-dy)/dy)) / cat_cone(vec3(sx/sy, 1.0, (1.0-sx-sy)/sy)));
    let balanced = wb_from_cone(cone);
    // Prevent hard-clipped sensor white [1,1,1] in RAW from shifting electric cyan/magenta under extreme WB.
    if raw {
        let min_c = min(rgb.x, min(rgb.y, rgb.z));
        if min_c > 0.96 {
            let clip_t = smooth_unit((min_c - 0.96) / 0.035);
            return mix(balanced, vec3(min_c), clip_t);
        }
    }
    return balanced;
}
fn wb_uv_to_xy(u: f32, v: f32) -> vec2<f32> {
    let den = max(u - 4.0 * v + 2.0, 1e-5);
    return vec2<f32>(1.5 * u / den, v / den);
}
fn wb_xy_to_uv(x: f32, y: f32) -> vec2<f32> {
    let den = max(-x + 6.0 * y + 1.5, 1e-5);
    return vec2<f32>(2.0 * x / den, 3.0 * y / den);
}
fn local_wb(rgb: vec3<f32>, temp_in: f32, tint_in: f32) -> vec3<f32> {
    let t = clamp(temp_in / 100.0, -1.0, 1.0);
    let g = clamp(tint_in / 100.0, -1.0, 1.0);
    if abs(t) <= 1e-5 && abs(g) <= 1e-5 { return rgb; }
    let reference_k = 5250.0;
    let k = 1000000.0 / (1000000.0 / reference_k - 80.0 * t);
    let wx = white_x(k);
    var sx = wx - g * 0.02;
    var sy = white_y(k, wx) + g * 0.05;
    if p.sharpen.w > 0.5 {
        // CIE 1960 UCS orthogonal locus normal step for local WB brushes/masks.
        let dk = max(k * 0.002, 2.0);
        let wx_lo = white_x(k - dk);
        let wx_hi = white_x(k + dk);
        let uv_c = wb_xy_to_uv(wx, white_y(k, wx));
        let uv_lo = wb_xy_to_uv(wx_lo, white_y(k - dk, wx_lo));
        let uv_hi = wb_xy_to_uv(wx_hi, white_y(k + dk, wx_hi));
        let tang = uv_hi - uv_lo;
        let tlen = max(length(tang), 1e-6);
        let perp = vec2<f32>(-tang.y / tlen, tang.x / tlen);
        let duv = (clamp(tint_in, -100.0, 100.0) / 3000.0);
        let xy = wb_uv_to_xy(uv_c.x - perp.x * duv, uv_c.y - perp.y * duv);
        sx = xy.x;
        sy = max(xy.y, 1e-4);
    }
    let dx = white_x(reference_k);
    let dy = white_y(reference_k, dx);
    let xyz = vec3(wb_dot(rgb,vec3(0.4124564,0.3575761,0.1804375)),
        wb_dot(rgb,vec3(0.2126729,0.7151522,0.0721750)),
        wb_dot(rgb,vec3(0.0193339,0.1191920,0.9503041)));
    let src_w = cat_cone(vec3(sx/sy, 1.0, (1.0-sx-sy)/sy));
    let dst_w = cat_cone(vec3(dx/dy, 1.0, (1.0-dx-dy)/dy));
    let cone = cat_cone(xyz) * (dst_w / max(src_w, vec3(1e-5)));
    return wb_from_cone(cone);
}
fn prophoto(v: vec3<f32>) -> vec3<f32> {
    let c = max(v, vec3(0.0));
    return vec3(c.x*0.52925831+c.y*0.33015621+c.z*0.14058548,
        c.x*0.098386407+c.y*0.87345207+c.z*0.028161526,
        c.x*0.016864598+c.y*0.11764175+c.z*0.86549366);
}
fn from_prophoto(v: vec3<f32>) -> vec3<f32> {
    return max(vec3(v.x*2.03448720-v.y*0.72769541-v.z*0.30679179,
        -v.x*0.22889137+v.y*1.23179183-v.z*0.00290047,
        -v.x*0.00853112-v.y*0.15325110+v.z*1.16178221), vec3(0.0));
}
fn preserve(rgb: vec3<f32>, lo_out: f32, hi_out: f32) -> vec3<f32> {
    let c = clean3(rgb); let lo = min(c.x, min(c.y,c.z)); let hi = max(c.x,max(c.y,c.z));
    if hi-lo <= 1e-6 { return clean3(vec3(hi_out)); }
    return clean3(vec3(lo_out) + (c-vec3(lo))*((hi_out-lo_out)/max(hi-lo,1e-6)));
}
fn lut_scalar(v: f32, inverse: bool) -> f32 {
    let position = clamp(v,0.0,1.0)*256.0; let index = min(u32(floor(position)),255u); let t = position-f32(index);
    let offset = select(257u,0u,inverse);
    return tone_luts[offset+index]*(1.0-t) + tone_luts[offset+index+1u]*t;
}
fn lut_rgb(rgb: vec3<f32>, inverse: bool) -> vec3<f32> {
    let c = clamp(clean3(rgb),vec3(0.0),vec3(1.0));
    return clamp(preserve(c,lut_scalar(min(c.x,min(c.y,c.z)),inverse),lut_scalar(max(c.x,max(c.y,c.z)),inverse)),vec3(0.0),vec3(1.0));
}
fn hermite(x: f32, segment_ev: f32) -> f32 {
    let xc = clamp(clean(x),0.0,1.0); let ev = clamp(segment_ev,0.0,2.0);
    if ev <= 1e-5 { return xc; }
    let g = pow(1.37035096,ev); let xk = 0.5/max(g,1.0); let dx = max(1.0-xk,1e-4);
    let slope = max(0.10,1.0/(1.0+12.0*(g-1.0))); let u = pow(xc,0.45454544);
    let t = clamp((u-xk)/dx,0.0,1.0); let omt = 1.0-t;
    let h = omt*omt*(0.5*(1.0+2.0*t)+g*dx*t) + t*t*((3.0-2.0*t)-slope*dx*omt);
    return pow(clamp(select(h,g*u,u<=xk),0.0,1.0),2.2);
}
fn exposure(x: f32, ev_in: f32) -> f32 {
    let x_in = max(clean(x),0.0); let xc = clamp(x_in,0.0,1.0); let ev = clamp(ev_in,-5.0,5.0);
    if abs(ev) <= 1e-5 { return x_in; }
    if ev > 0.0 { var y = hermite(xc,clamp(ev,0.0,2.0));
        if ev > 2.0+1e-5 { y = hermite(y,clamp(ev-2.0,0.0,2.0)); }
        if ev > 4.0+1e-5 { y = hermite(y,clamp(ev-4.0,0.0,2.0)); } return y;
    }
    let inv_seg = min(-ev,1.0); let gain = pow(1.37035096,inv_seg);
    var y = clamp(xc/max(pow(gain,2.2),1.0),0.0,1.0);
    for (var it = 0; it < 4; it++) { let fy = hermite(y,inv_seg); let yh = min(y+1e-4,1.0);
        let df = max((hermite(yh,inv_seg)-fy)/max(yh-y,1e-6),0.05); y = clamp(y-(fy-xc)/df,0.0,1.0);
    }
    return y*pow(2.0,-max(-ev-1.0,0.0));
}
fn whites(x: f32, amount: f32) -> f32 {
    let x_in = max(clean(x),0.0); let w = clamp(amount/100.0,-1.0,1.0); let xc = clamp(x_in,0.0,1.0);
    if abs(w) <= 1e-5 || x_in > 1.0 { return x_in; }
    if w < 0.0 { return xc+(pow(max(xc,1e-7),pow(1.7320508,max(-2.0*w,0.0)))-xc)*xc; }
    return clamp(xc*(1.0+1.25*max(w,0.0)*pow(max(xc,1e-7),0.80)),0.0,1.0);
}
fn blacks(x: f32, amount: f32) -> f32 {
    let x_in = max(clean(x),0.0); let b = clamp(amount/100.0,-1.0,1.0); let xc = clamp(x_in,0.0,1.0);
    if abs(b) <= 1e-5 || x_in > 1.0 { return x_in; }
    if b > 0.0 { let bp = min(3.0,4.0-2.0*b); let a = pow(2.0,-bp); let q = pow(2.0,-(4.0*b+bp));
        let r = ((xc+a)/(1.0+a))/max((xc+q)/(1.0+q),1e-6)*xc; return clamp(r+(xc-r)*xc,0.0,1.0);
    }
    let t = 0.04*max(-b,0.0); let m = min(t,0.05); let s = max(1.0-t,1e-4);
    if xc >= 2.0*m { return clamp(max((xc-t)/s,0.0),0.0,1.0); }
    return clamp(xc*xc/(4.0*max(m,0.0004)*s),0.0,1.0);
}
fn contrast(x: f32, amount: f32) -> f32 {
    let c = clamp(amount/100.0,-1.0,1.0); if abs(c) <= 1e-5 || x > 1.0 { return x; }
    let u = pow(max(clamp(x,0.0,1.0),0.0),0.40421566); let lo = u <= 0.5;
    let d = select(4.0*(u-0.75),4.0*(u-0.25),lo); let shape = select(1.0-d*d,d*d-1.0,lo);
    let positive = u+0.095*c*shape; let a = exp(min(c,0.0)); let du = select(u-0.5,u,lo);
    let numerator = select(0.5*a,0.5,lo)*du;
    let denominator = select((a-1.0)*du+0.5,0.5*a-(a-1.0)*du,lo);
    let negative = select(0.5,0.0,lo)+numerator/max(denominator,1e-5);
    return pow(clamp(select(negative,positive,c>0.0),0.0,1.0),2.4739269);
}
fn map_rgb(rgb: vec3<f32>, operation: u32, amount: f32) -> vec3<f32> {
    let c = clean3(rgb); let lo = min(c.x,min(c.y,c.z)); let hi = max(c.x,max(c.y,c.z));
    if operation == 0u { return preserve(c,exposure(lo,amount),exposure(hi,amount)); }
    if operation == 1u { return preserve(c,blacks(lo,amount),blacks(hi,amount)); }
    return preserve(c,contrast(lo,amount),contrast(hi,amount));
}
fn keep_headroom() -> bool { return native_hdr() || p.source.x > 0.5 || p.endpoints.w > 0.5; }
fn aldrt_soft_cap32(x: vec3<f32>, limit: f32) -> vec3<f32> {
    let r = max(x, vec3<f32>(0.0)) / limit;
    let s = min(r, 1.0 / max(r, vec3<f32>(1e-10)));
    let s2 = s * s; let s4 = s2 * s2; let s8 = s4 * s4; let s16 = s8 * s8; let s32 = s16 * s16;
    return limit * min(r, vec3<f32>(1.0)) / exp2(log2(vec3<f32>(1.0) + s32) * (1.0 / 32.0));
}
fn aldrt_soft_cap16(x: vec3<f32>) -> vec3<f32> {
    let r = max(x, vec3<f32>(0.0));
    let s = min(r, 1.0 / max(r, vec3<f32>(1e-10)));
    let s2 = s * s; let s4 = s2 * s2; let s8 = s4 * s4; let s16 = s8 * s8;
    return min(r, vec3<f32>(1.0)) / exp2(log2(vec3<f32>(1.0) + s16) * (1.0 / 16.0));
}
fn aldrt_soft_cap4(x: f32) -> f32 {
    let r = max(x, 0.0);
    let s = min(r, 1.0 / max(r, 1e-10));
    let s2 = s * s;
    return min(r, 1.0) / sqrt(sqrt(1.0 + s2 * s2));
}
fn aldrt_brilliance(render: vec3<f32>) -> f32 {
    // kRenderToBt2020
    let b = vec3<f32>(
        dot(render, vec3<f32>(1.2433575, -0.2273127, -0.0160447)),
        dot(render, vec3<f32>(-0.0606734, 1.3261724, -0.2654991)),
        dot(render, vec3<f32>(-0.0779225, -0.1805095, 1.2584320)),
    );
    let m = max(max(b.x, max(b.y, b.z)), 1e-10);
    let v = max(b, vec3<f32>(0.0)) / m;
    let v2 = v * v; let v4 = v2 * v2; let v8 = v4 * v4; let v16 = v8 * v8;
    return m * exp2(log2((v16.x + v16.y + v16.z) * (1.0 / 3.0)) * (1.0 / 16.0));
}
fn aldrt_smooth_min(v: vec3<f32>) -> f32 {
    let m = max(min(v.x, min(v.y, v.z)), 1e-10);
    let q = m / max(v, vec3<f32>(1e-10));
    let q2 = q * q; let q4 = q2 * q2; let q8 = q4 * q4;
    return m * exp2(log2((q8.x + q8.y + q8.z) * (1.0 / 3.0)) * (-1.0 / 8.0));
}
fn aldrt_norm64(v: vec3<f32>) -> f32 {
    let m = max(max(v.x, max(v.y, v.z)), 1e-10);
    let q = v / m;
    let q2 = q * q; let q4 = q2 * q2; let q8 = q4 * q4; let q16 = q8 * q8; let q32 = q16 * q16; let q64 = q32 * q32;
    return m * exp2(log2(q64.x + q64.y + q64.z) * (1.0 / 64.0));
}
fn aldrt_render_to_rec709(r: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        dot(r, vec3<f32>(2.1059147, -1.1436142, 0.0376995)),
        dot(r, vec3<f32>(-0.2229470, 1.5322397, -0.3092927)),
        dot(r, vec3<f32>(-0.1036396, -0.3312004, 1.4348400)),
    );
}
fn aldrt_display_rec709(rgb_lin: vec3<f32>) -> vec3<f32> {
    // Inverse of kRenderToRec709 maps linear sRGB (D65) directly to ALDRT rendering basis.
    let input = vec3<f32>(
        dot(rgb_lin, vec3<f32>(0.5213554, 0.4050341, 0.0736105)),
        dot(rgb_lin, vec3<f32>(0.0875396, 0.7525430, 0.1599174)),
        dot(rgb_lin, vec3<f32>(0.0578645, 0.2029635, 0.7391721)),
    );
    let top_raw = max(input.x, max(input.y, input.z));
    let top = max(top_raw, 1e-10);
    let r_reach = top * (vec3<f32>(1.0) - aldrt_soft_cap32((vec3<f32>(top) - input) / top, 0.995));
    let n_brill = aldrt_brilliance(r_reach);
    if top_raw <= 0.0 || n_brill <= 1e-10 { return vec3<f32>(0.0); }
    let g_contrast = 1.16;
    let tone_a = 1.0;
    let tone_b = 1.0 / 0.18 - 1.0; // mid_grey_out = 0.18, headroom = 1.0
    let tone_off = -g_contrast * log2(0.18);
    let l_u = g_contrast * log2(max(n_brill, 1e-10)) + tone_off;
    let u = exp2(l_u);
    let ub = u + tone_b;
    let n_out = tone_a * u / ub;
    let t = u / ub;
    let one_minus_t2 = (tone_b / ub) * (1.0 + t);
    let l_r = log2(max(r_reach, vec3<f32>(1e-10)));
    let low = aldrt_smooth_min(r_reach);
    let depth = max(log2(max(n_brill, 1e-10)) - log2(max(low, 1e-10)), 1.442695e-4);
    let g_depth = g_contrast * depth;
    let u_low = exp2(l_u - g_depth);
    let secant = 1.0 - (log2(ub) - log2(u_low + tone_b)) / g_depth;
    let coupled = 1.0 - 0.65 * (1.0 - secant);
    let k = exp2(1.25 * log2(max(coupled, 1e-20)));
    let yellow = vec3<f32>(0.5652485, 0.2276410, -0.7928895);
    let green = vec3<f32>(-0.5892036, 0.7841213, -0.1949177);
    let cp = l_r - (l_r.x + l_r.y + l_r.z) * (1.0 / 3.0);
    let pa = dot(cp, yellow);
    let pb = dot(cp, green);
    let radius2 = pa * pa + pb * pb;
    let radius = sqrt(radius2);
    let half_v = select(vec2<f32>(pb, radius - pa), vec2<f32>(radius + pa, pb), pa >= 0.0);
    let half_u = half_v / max(length(half_v), 1e-20);
    // Half-angles of kHueFlowZerosDegrees = {0, 70, 138, 222}
    let hz_cos = array<f32, 4>(1.0, 0.8191520, 0.3583679, -0.3583679);
    let hz_sin = array<f32, 4>(0.0, 0.5735764, 0.9335804, 0.9335804);
    var field = 3.14159265;
    for (var i = 0u; i < 4u; i++) {
        field *= half_u.y * hz_cos[i] - half_u.x * hz_sin[i];
    }
    let c0 = k * cp;
    let r0 = exp2(c0 - vec3<f32>(max(c0.x, max(c0.y, c0.z))));
    let d0 = aldrt_render_to_rec709(r0 * (n_out / max(aldrt_brilliance(r0), 1e-10)));
    let g0 = max(n_out, 1e-10);
    let cap_d0 = aldrt_norm64(max((vec3<f32>(g0) - d0) / g0, vec3<f32>(0.0)));
    let q = aldrt_soft_cap16(vec3<f32>(cap_d0)).x / max(cap_d0, 1e-10);
    let keep = exp2(1.0 * log2(max(one_minus_t2, 1e-20)) + 0.5 * log2(max(q, 1e-20)));
    let shift = (1.0 - keep) * field * radius2 / (radius2 + 0.0468308);
    let cs = cos(shift);
    let sn = sin(shift);
    let c2 = k * ((pa * cs - pb * sn) * yellow + (pa * sn + pb * cs) * green);
    let rho2 = exp2(c2 - vec3<f32>(max(c2.x, max(c2.y, c2.z))));
    let r2 = rho2 * (n_out / max(aldrt_brilliance(rho2), 1e-10));
    let d_in = aldrt_render_to_rec709(r2);
    let grey = max(n_out, 1e-10);
    let d = grey * (vec3<f32>(1.0) - aldrt_soft_cap16(max((vec3<f32>(grey) - d_in) / grey, vec3<f32>(0.0)))) + max(d_in - vec3<f32>(grey), vec3<f32>(0.0));
    let e_norm = aldrt_norm64(max((d - vec3<f32>(grey)) / grey, vec3<f32>(0.0)));
    let room = max(1.0 / grey - 1.0, 0.0);
    let phi = aldrt_soft_cap4(room / max(e_norm, 1e-10));
    return clamp(d * ((1.0 + e_norm * phi) / (1.0 + e_norm)), vec3<f32>(0.0), vec3<f32>(1.0));
}
fn local_exposure(rgb_in: vec3<f32>, ev_in: f32) -> vec3<f32> {
    let rgb = clean3(rgb_in);
    let ev = clamp(ev_in, -5.0, 5.0);
    if abs(ev) <= 1e-5 { return rgb; }
    // Preserve scene-linear RAW (>1.0) and native HDR headroom so locally darkening bright
    // overexposed sky recovers true highlight detail instead of pre-clamping to flat gray.
    if ev < 0.0 && keep_headroom() {
        return clean3(rgb * pow(2.0, ev));
    }
    let sdr_ev = map_rgb(rgb, 0u, ev);
    let max_c = max(rgb.x, max(rgb.y, rgb.z));
    if max_c > 1.0 {
        let scale = pow(2.0, ev);
        if ev < 0.0 {
            let anchor = exposure(1.0, ev);
            let hi_cont = clean3(vec3(anchor) + max(rgb - vec3(1.0), vec3(0.0)) * scale);
            return select(sdr_ev, hi_cont, rgb > vec3(1.0));
        }
        let linear_ev = clean3(rgb * scale);
        return select(sdr_ev, linear_ev, vec3(keep_headroom()) && rgb > vec3(1.0));
    }
    return sdr_ev;
}
fn hl_sh(luma: f32, guide: f32, highlights: f32, shadows: f32) -> f32 {
    let h = clamp(highlights/100.0,-1.0,1.0); let s = clamp(shadows/100.0,-1.0,1.0);
    if abs(h)<=1e-5 && abs(s)<=1e-5 { return luma; }
    let ll = log(max(clean(luma),0.0)+1.0/4096.0); let lg = log(max(clean(guide),0.0)+1.0/4096.0);
    let low = min(p.statistics.x,p.statistics.y-2.0)*0.69314718056;
    let median = p.statistics.y*0.69314718056; let high = max(p.statistics.z,p.statistics.y+2.0)*0.69314718056;
    let u = select(0.5+0.5*clamp((lg-median)/max(high-median,1e-4),0.0,1.0),0.5*clamp((lg-low)/max(median-low,1e-4),0.0,1.0),lg<=median);
    let u2 = u*u; let u4 = u2*u2; let u8 = u4*u4; let iu = 1.0-u; let i2 = iu*iu; let i4 = i2*i2; let i8 = i4*i4;
    let wh = select(u2,u2*(1.0-0.35*u8),h<0.0); let ws = select(iu*i2,iu*i2*(1.0-0.5*i8),s>0.0);
    let delta = h*0.95*wh+s*1.35*ws; var damped = delta;
    if delta>0.0 && ll> -1.35*delta { let t = clamp((ll+1.35*delta)/max(1.35*delta,1e-5),0.0,1.0); damped = delta*(1.0-t*t); }
    if delta<0.0 && ll< -12.0-1.35*delta { let t = clamp((-12.0-1.35*delta-ll)/max(-1.35*delta,1e-5),0.0,1.0); damped = delta*(1.0-t*t); }
    return max(exp(ll+damped)-1.0/4096.0,0.0);
}
fn brightness(rgb: vec3<f32>, amount: f32) -> vec3<f32> {
    let normalized = clamp(amount/100.0,-1.0,1.0); if abs(normalized)<=1e-5 { return rgb; }
    let k = exp(normalized*1.8); let s = vec3(srgb(clamp(rgb.x,0.0,1.0)),srgb(clamp(rgb.y,0.0,1.0)),srgb(clamp(rgb.z,0.0,1.0)));
    let mapped = k*s/max((k-1.0)*s+vec3(1.0),vec3(1e-5));
    let mx0 = max(s.x,max(s.y,s.z)); let mn0 = min(s.x,min(s.y,s.z)); let mx1 = max(mapped.x,max(mapped.y,mapped.z)); let mn1 = min(mapped.x,min(mapped.y,mapped.z));
    let saturation = 0.75*(1.0-mn1/(mx1+1e-6))+0.25*(1.0-mn0/(mx0+1e-6));
    let os = clamp(select(vec3(mx1),mx1*(vec3(1.0)-saturation*(vec3(mx0)-s)/max(mx0-mn0,1e-6)),vec3(mx0-mn0>1e-6)),vec3(0.0),vec3(1.0));
    let out = clean3(vec3(linear(os.x),linear(os.y),linear(os.z)));
    return select(out,rgb,vec3(keep_headroom()) && rgb>vec3(1.0));
}
fn tone(rgb_in: vec3<f32>, guide: f32, c: f32, h: f32, s: f32, w: f32, b: f32, bright: f32) -> vec3<f32> {
    let rgb = clean3(rgb_in); let luma = rgb.x*0.30+rgb.y*0.59+rgb.z*0.11; let mapped = hl_sh(luma,guide,h,s);
    var out = select(vec3(mapped),rgb*(mapped/max(luma,1.0/65536.0)),vec3(luma>1.0/65536.0));
    out = clean3(out);
    if abs(w)>1e-4 || abs(b)>1e-4 || abs(c)>1e-4 {
        var pp = lut_rgb(prophoto(out),true); let wl = pp.x*0.25+pp.y*0.50+pp.z*0.25;
        if abs(w)>1e-4 { pp = clamp(clean3(pp*select(1.0,whites(wl,w)/max(wl,1e-6),wl>1e-6)),vec3(0.0),vec3(1.0)); }
        pp = map_rgb(pp,1u,b); pp = map_rgb(pp,2u,c);
        out = select(from_prophoto(lut_rgb(pp,false)),out,vec3(keep_headroom()) && out>vec3(1.0));
    }
    return brightness(out,bright);
}
fn structure(d: vec4<f32>, post_luma: f32, texture_amount: f32, clarity_amount: f32, gradient: f32) -> f32 {
    let fine = log_positive(d.x)-log_positive(d.y); let medium = log_positive(d.z)-log_positive(d.w); let micro = log_positive(d.x)-log_positive(d.z);
    let texture_ev = fine*texture_amount*1.25/(1.0+abs(medium)*2.5);
    let u = srgb(clamp(clean(post_luma),0.0,1.0)); let u2 = u*u; let u4 = u2*u2; let iu = 1.0-u; let i2 = iu*iu; let i4 = i2*i2;
    let band = medium*0.72+micro*0.28; let clarity_ev = band*clarity_amount*1.45*(1.0-u4*u4)*(1.0-i4*i4)/(1.0+abs(band)*1.8);
    let y = srgb(clamp(clean(d.x),0.0,1.0)); let b1 = srgb(clamp(clean(d.y),0.0,1.0)); let b2 = srgb(clamp(clean(d.z),0.0,1.0));
    let d1 = y-b1; let d2 = y-b2; let radius = clamp((p.sharpen.x-0.5)/2.5,0.0,1.0);
    let detail = select(-1.0,1.0,d1>=0.0)*(min(abs(d1),0.06)/0.06)*(0.08*clamp(p.sharpen.y/100.0,0.0,1.0));
    let raw = (d1*mix(3.4,2.2,radius)+d2*mix(0.8,2.2,radius)+detail)*0.25;
    let sharpen = p.detail.z*select(smooth_unit(gradient/(0.004+p.sharpen.z*0.0015)),1.0,p.sharpen.z<=0.0);
    let delta = clamp(raw,-0.20,0.20)*clamp(sharpen/100.0,0.0,1.5)*1.6;
    let sh_lin = linear(clamp(y+delta,0.0,1.0)); let sh_ev = select(0.0,log_positive(sh_lin)-log_positive(d.x),sharpen>1e-4);
    return clamp(clean(texture_ev+clarity_ev+sh_ev),-2.0,2.0);
}
fn matrix(rgb: vec3<f32>, rows: array<vec4<f32>,3>) -> vec3<f32> {
    return vec3(rgb.x*rows[0].x+rgb.y*rows[0].y+rgb.z*rows[0].z,
        rgb.x*rows[1].x+rgb.y*rows[1].y+rgb.z*rows[1].z,
        rgb.x*rows[2].x+rgb.y*rows[2].y+rgb.z*rows[2].z);
}
fn local_at(point: vec2<i32>, layer: i32) -> vec4<f32> {
    let size = vec2<i32>(textureDimensions(local_image));
    return textureLoad(local_image, clamp(point,vec2<i32>(0),size-1), layer, 0);
}
fn local_sample(xy: vec2<i32>, layer: i32) -> vec4<f32> {
    if p.resources.w == 0u { return clean4(local_at(xy,layer)); }
    let uv = textureLoad(local_coordinates,xy,0).rg;
    if any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) { return vec4<f32>(0.0); }
    let size = vec2<i32>(textureDimensions(local_image));
    let pos = clamp(uv * vec2f(size) - 0.5, vec2f(0.0), vec2f(size - 1));
    let lo = vec2<i32>(floor(pos));
    let hi = min(lo + vec2<i32>(1), size - vec2<i32>(1));
    let t = fract(pos);
    let top = mix(clean4(local_at(lo,layer)), clean4(local_at(vec2<i32>(hi.x,lo.y),layer)), t.x);
    let bottom = mix(clean4(local_at(vec2<i32>(lo.x,hi.y),layer)), clean4(local_at(hi,layer)), t.x);
    return clean4(mix(top, bottom, t.y));
}
@compute @workgroup_size(8,8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(output_image); if any(id.xy>=size) { return; } let xy = vec2<i32>(id.xy);
    let original = textureLoad(source_image,xy,0); var rgb = raw_wb(original.rgb);
    let ev = clamp(p.basic.x,-5.0,5.0);
    if p.white_balance.w>0.5 || abs(ev)>1e-5 {
        let max_rgb = max(rgb.x, max(rgb.y, rgb.z));
        if max_rgb > 1.0 {
            // Preserve above-1.0 RAW/WB highlight headroom before negative exposure instead of pre-clamping [0,1].
            var hdr_rgb = rgb;
            if p.white_balance.w>0.5 {
                let pp_lin = max(matrix(prophoto(hdr_rgb), p.wb_matrix), vec3(0.0));
                hdr_rgb = from_prophoto(pp_lin);
            }
            let linear_ev = hdr_rgb * pow(2.0, ev);
            var pp = lut_rgb(prophoto(rgb),true);
            if abs(ev)>1e-5 { pp = map_rgb(pp,0u,ev); }
            if p.white_balance.w>0.5 { pp = clamp(matrix(pp,p.wb_matrix),vec3(0.0),vec3(1.0)); }
            let sdr_ev = from_prophoto(lut_rgb(pp,false));
            rgb = select(sdr_ev, linear_ev, vec3(keep_headroom() || ev < -1e-5) && rgb > vec3(1.0));
        } else {
            var pp = lut_rgb(prophoto(rgb),true); if abs(ev)>1e-5 { pp = map_rgb(pp,0u,ev); }
            if p.white_balance.w>0.5 { pp = clamp(matrix(pp,p.wb_matrix),vec3(0.0),vec3(1.0)); }
            rgb = from_prophoto(lut_rgb(pp,false));
        }
    }
    if p.calibration[0].w>0.5 { rgb = matrix(rgb,p.calibration); } rgb = clean3(rgb);
    let d = clean4(textureLoad(detail_image,min(xy,vec2<i32>(textureDimensions(detail_image))-vec2(1)),0));
    let support = clean4(textureLoad(support_image,min(xy,vec2<i32>(textureDimensions(support_image))-vec2(1)),0));
    let a = local_sample(xy,0); let b = local_sample(xy,1); let c = local_sample(xy,2); let d_wb = local_sample(xy,3);
    rgb = tone(rgb,d.z,clamp(p.basic.y,-100.0,100.0),clamp(p.basic.z,-100.0,100.0),clamp(p.basic.w,-100.0,100.0),clamp(p.endpoints.x,-100.0,100.0),p.endpoints.y,p.endpoints.z);
    rgb = local_wb(rgb,d_wb.x,d_wb.y);
    rgb = local_exposure(rgb,a.x); rgb = tone(rgb,d.z,a.y,a.w,b.x,b.y,b.z,a.z);
    let local_luma = lum(rgb); let chroma = max(rgb.x,max(rgb.y,rgb.z))-min(rgb.x,min(rgb.y,rgb.z));
    let factor = max(0.0,1.0+clamp(c.w/100.0,-1.0,1.0)+clamp(c.z/100.0,-1.0,1.0)*(1.0-chroma)); rgb = vec3(local_luma)+(rgb-vec3(local_luma))*factor;
    if STRUCTURE_ENABLED && p.resources.x!=0u {
        let texture_amount = response(clamp(p.detail.x+b.w,-100.0,100.0))+response(p.detail.x)*2.0;
        let clarity_amount = response(clamp(p.detail.y+c.x,-100.0,100.0))+response(p.detail.y)*0.35;
        // A guide is also present for highlights; zero detail controls have exactly zero EV.
        if texture_amount!=0.0 || clarity_amount!=0.0 || p.detail.z!=0.0 {
            let ev = structure(d,lum(rgb),texture_amount,clarity_amount,support.x)*(1.0-clamp(p.detail.w/100.0,0.0,1.0)*0.70)*(1.0-support.y);
            rgb = max(rgb*pow(2.0,ev),vec3(0.0));
        }
    }
    let detailed_luma = lum(rgb); let display_luma = clamp(max(detailed_luma,0.0),0.0,1.0);
    var display = select(vec3(display_luma),rgb*(display_luma/max(detailed_luma,1.0/65536.0)),vec3(detailed_luma>1.0/65536.0));
    if p.endpoints.w > 0.5 {
        display = aldrt_display_rec709(rgb);
    } else if p.source.x>0.5 {
        let film_in = max(clean(detailed_luma),0.0);
        let scene = (film_in+0.000244140625)/max(p.source.y+0.000244140625,1.0/65536.0);
        let film = pow(0.0014263709+scene,1.5); let mapped = clamp(film/(0.35435542+film),0.0,1.0);
        display = select(vec3(mapped),rgb*(mapped/max(detailed_luma,1.0/65536.0)),vec3(detailed_luma>1.0/65536.0));
    }
    write_display(xy,display,rgb,original.a);
}
