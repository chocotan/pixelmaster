#ifdef GL_ES
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
#else
#define highp
#define mediump
#define lowp
#endif

varying vec2 v_texcoord;
uniform sampler2D s_texture;

uniform float u_pcv_amount;
uniform float u_pcv_midpoint;
uniform float u_pcv_roundness;
uniform float u_pcv_feather;
uniform float u_pcv_highlights;
uniform float u_pcv_aspect;
uniform float u_pcv_landscape;
uniform float u_pcv_use_roi;   // 0.0 / 1.0
uniform vec4  u_pcv_roi_p01;   // (p0.x, p0.y, p1.x, p1.y) 归一化到 [0,1], LT/RT
uniform vec4  u_pcv_roi_p23;   // (p2.x, p2.y, p3.x, p3.y) 归一化到 [0,1], RB/LB

// 129 个 float 按 vec4 打包成 33 个 (末尾补齐), 避免 float 数组每元素占用
// 一个完整 uniform vec4 槽位导致超出设备 GL_MAX_FRAGMENT_UNIFORM_VECTORS.
uniform vec4 u_acr3_inv[33];
uniform vec4 u_acr3_fwd[33];

const float C_CONST = 0.25989318568658965;
const float E_CONST = 0.7071067811865476;

vec3 srgb_to_linear(vec3 c)
{
    vec3 lo = c / 12.92;
    vec3 hi = pow((c + 0.055) / 1.055, vec3(2.4));
    return mix(hi, lo, step(c, vec3(0.04045)));
}
float srgb_to_linear(float c)
{
    return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4);
}
vec3 linear_to_srgb(vec3 c)
{
    c = max(c, vec3(0.0));
    vec3 lo = c * 12.92;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(hi, lo, step(c, vec3(0.0031308)));
}

float acr3_fetch_inv(int i)
{
    int q = i / 4;
    int r = i - q * 4;
    vec4 v = u_acr3_inv[q];
    if (r == 0) return v.x;
    if (r == 1) return v.y;
    if (r == 2) return v.z;
    return v.w;
}
float acr3_fetch_fwd(int i)
{
    int q = i / 4;
    int r = i - q * 4;
    vec4 v = u_acr3_fwd[q];
    if (r == 0) return v.x;
    if (r == 1) return v.y;
    if (r == 2) return v.z;
    return v.w;
}
float acr3_inv(float x)
{
    float t = clamp(x, 0.0, 1.0) * 128.0;
    int i = int(t);
    if (i > 127) i = 127;
    float f = t - float(i);
    return acr3_fetch_inv(i) * (1.0 - f) + acr3_fetch_inv(i + 1) * f;
}
float acr3_fwd(float x)
{
    float t = clamp(x, 0.0, 1.0) * 128.0;
    int i = int(t);
    if (i > 127) i = 127;
    float f = t - float(i);
    return acr3_fetch_fwd(i) * (1.0 - f) + acr3_fetch_fwd(i + 1) * f;
}
vec3 acr3_inv(vec3 c) { return vec3(acr3_inv(c.r), acr3_inv(c.g), acr3_inv(c.b)); }
vec3 acr3_fwd(vec3 c) { return vec3(acr3_fwd(c.r), acr3_fwd(c.g), acr3_fwd(c.b)); }

const mat3 M_sRGB_to_ProPhoto = mat3(
    0.529360, 0.098388, 0.016851,
    0.330103, 0.873463, 0.117711,
    0.140661, 0.028098, 0.865681
);
const mat3 M_ProPhoto_to_sRGB = mat3(
     2.034030, -0.228844, -0.008475,
    -0.727352,  1.231730, -0.153327,
    -0.306893, -0.002795,  1.161514
);

float pcv_lut_value(float d2_clamped, float mN, float fN, float amount)
{
    float v15 = (mN * 0.25 + 0.75) * (2.0 * mN - 1.0) * C_CONST + E_CONST;
    float v15_sq = v15 * v15;
    float tau = (1.0 - v15_sq) / max(v15_sq, 1e-9);

    float v12 = 1.5 * fN / (0.5 * fN + 1.0);
    float v13 = 8.0;
    float alpha = (1.0 - v12) / v13 + v12;
    float v14 = 1.0 / (alpha * alpha);

    float denom = max((tau - 1.0) * d2_clamped + 1.0, 1e-9);
    float d2w = tau * d2_clamped / denom;
    float t = 2.0 * d2w - 1.0;
    float raw;
    if (t <= 0.0) {
        raw = pow(max(1.0 + t, 1e-9), v14) * 0.5;
    } else if (t < 1.0) {
        raw = 1.0 - pow(max(1.0 - t, 1e-9), v14) * 0.5;
    } else {
        raw = 1.0;
    }

    if (amount >= 0.0) {
        return 1.0 - srgb_to_linear(amount) * srgb_to_linear(raw);
    } else {
        float v34 = srgb_to_linear(1.0 - raw);
        float v22 = 1.0 - srgb_to_linear(amount + 1.0);
        return 1.0 - (1.0 - v34) * v22;
    }
}

void main()
{
    vec4 color = texture2D(s_texture, v_texcoord);

    if (abs(u_pcv_amount) > 0.0001)
    {
        // ROI 模式: 仅在凸四边形 P0/P1/P2/P3 (LT/RT/RB/LB, 顺时针) 内生效,
        // 其余像素原样输出. nuv / aspect / landscape 用 ROI 内部 [0,1] 空间.
        vec2 uv_norm = v_texcoord;
        if (u_pcv_use_roi > 0.5)
        {
            vec2 p0 = u_pcv_roi_p01.xy;
            vec2 p1 = u_pcv_roi_p01.zw;
            vec2 p2 = u_pcv_roi_p23.xy;
            vec2 p3 = u_pcv_roi_p23.zw;

            // inside 测试: 凸四边形顺时针, 4 条边的 cross 同号即在内部.
            vec2 f = v_texcoord;
            float c0 = (p1.x - p0.x) * (f.y - p0.y) - (p1.y - p0.y) * (f.x - p0.x);
            float c1 = (p2.x - p1.x) * (f.y - p1.y) - (p2.y - p1.y) * (f.x - p1.x);
            float c2 = (p3.x - p2.x) * (f.y - p2.y) - (p3.y - p2.y) * (f.x - p2.x);
            float c3 = (p0.x - p3.x) * (f.y - p3.y) - (p0.y - p3.y) * (f.x - p3.x);
            bool all_neg = (c0 <= 0.0) && (c1 <= 0.0) && (c2 <= 0.0) && (c3 <= 0.0);
            bool all_pos = (c0 >= 0.0) && (c1 >= 0.0) && (c2 >= 0.0) && (c3 >= 0.0);
            if (!all_neg && !all_pos)
            {
                gl_FragColor = color;
                return;
            }

            // 把 quad 内的 frag 反映射回单位 [0,1]^2:
            // P(s,t) = (1-s)(1-t)P0 + s(1-t)P1 + s*t*P2 + (1-s)*t*P3
            //        = P0 + s*(P1-P0) + t*(P3-P0) + s*t*(P0 - P1 + P2 - P3)
            vec2 va = p1 - p0;
            vec2 vb = p3 - p0;
            vec2 vc = p0 - p1 + p2 - p3;
            vec2 vq = f - p0;
            // 由 s·va + t·vb + s·t·vc = vq 消去 t 得 A·s²+B·s+C=0:
            float A = va.x * vc.y - va.y * vc.x;
            float B = (va.x * vb.y - va.y * vb.x) + (vc.x * vq.y - vc.y * vq.x);
            float C = vb.x * vq.y - vb.y * vq.x;

            float s;
            if (abs(A) < 1e-7)
            {
                s = (abs(B) < 1e-7) ? 0.0 : (-C / B);
            }
            else
            {
                float disc = max(B * B - 4.0 * A * C, 0.0);
                float sq = sqrt(disc);
                float s_a = (-B + sq) / (2.0 * A);
                float s_b = (-B - sq) / (2.0 * A);
                // 取 [0,1] 范围内的根; 都越界时取离 [0,1] 更近的.
                bool ok_a = (s_a >= -1e-4) && (s_a <= 1.0 + 1e-4);
                s = ok_a ? s_a : s_b;
            }
            s = clamp(s, 0.0, 1.0);

            vec2 denom = vb + s * vc;
            float t = (abs(denom.x) > abs(denom.y))
                ? (vq.x - s * va.x) / (abs(denom.x) < 1e-7 ? 1e-7 : denom.x)
                : (vq.y - s * va.y) / (abs(denom.y) < 1e-7 ? 1e-7 : denom.y);
            t = clamp(t, 0.0, 1.0);

            uv_norm = vec2(s, t);
        }

        float mN = u_pcv_midpoint;
        float fN = u_pcv_feather;
        float rN = u_pcv_roundness;
        float aspect = max(u_pcv_aspect, 1.0);

        vec2 nuv = uv_norm * 2.0 - 1.0;

        float d2;
        float Cx, Cy;
        float k = pow(aspect, -2.0 * rN);
        if (u_pcv_landscape > 0.5) {
            Cx = 1.0 / (1.0 + k);
            Cy = k / (1.0 + k);
        } else {
            Cy = 1.0 / (1.0 + k);
            Cx = k / (1.0 + k);
        }

        if (rN >= 0.0) {
            d2 = nuv.x * nuv.x * Cx + nuv.y * nuv.y * Cy;
        } else {
            float v12 = 0.5 + 0.45 * rN;
            float inset_long  = max(0.0, 0.5 - v12 * aspect);
            float inset_short = -0.45 * rN;
            float inset_x = (u_pcv_landscape > 0.5) ? inset_short : inset_long;
            float inset_y = (u_pcv_landscape > 0.5) ? inset_long  : inset_short;
            float denom_x = max(0.5 - inset_x, 1e-6);
            float denom_y = max(0.5 - inset_y, 1e-6);
            float fx = max(0.0, abs(nuv.x) * 0.5 - inset_x) / denom_x;
            float fy = max(0.0, abs(nuv.y) * 0.5 - inset_y) / denom_y;
            d2 = 0.5 * (fx * fx + fy * fy);
        }
        d2 = clamp(d2, 0.0, 1.0);

        float LUT = pcv_lut_value(d2, mN, fN, u_pcv_amount);

        float hl = u_pcv_highlights;
        vec3 src_lin = srgb_to_linear(color.rgb);
        vec3 src_pp = M_sRGB_to_ProPhoto * src_lin;
        vec3 src_scene = acr3_inv(src_pp);
        vec3 out_scene;
        if (u_pcv_amount >= 0.0) {
            out_scene = vec3(1.0) - (vec3(1.0) - src_scene) * LUT;
        } else {
            float maxRGB = max(src_scene.r, max(src_scene.g, src_scene.b));
            float t_hl = clamp((maxRGB - 0.18) / 0.82, 0.0, 1.0);
            float gain = LUT + hl * t_hl * (1.0 - LUT);
            out_scene = src_scene * gain;
        }
        vec3 out_pp = acr3_fwd(clamp(out_scene, 0.0, 1.0));
        vec3 out_lin = M_ProPhoto_to_sRGB * out_pp;
        color.rgb = linear_to_srgb(clamp(out_lin, 0.0, 1.0));
    }

    gl_FragColor = color;
}
