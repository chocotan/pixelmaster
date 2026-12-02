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
uniform sampler2D s_char_atlas;

uniform vec2 u_canvas_size;
uniform float u_font_size;
uniform float u_char_count;
uniform float u_edge_emphasis;
uniform float u_invert;
uniform float u_coverage;
uniform float u_char_brightness;
uniform float u_char_contrast;
uniform float u_char_opacity;
uniform vec3 u_bg_color;
uniform float u_bg_opacity;
uniform float u_bg_blur;
uniform vec3 u_color_tint;
uniform float u_color_tint_opacity;
uniform float u_color_tint_blend;
uniform float u_char_hue;
uniform float u_degree;

const vec3 LUMA_COEF = vec3(0.299, 0.587, 0.114);

float sampleLuma(vec2 uv)
{
    return dot(texture2D(s_texture, clamp(uv, vec2(0.0), vec2(1.0))).rgb, LUMA_COEF);
}

vec3 sampleBlurred(vec2 uv, float radiusPx)
{
    if (radiusPx < 0.5)
    {
        return texture2D(s_texture, uv).rgb;
    }
    vec2 texel = radiusPx / u_canvas_size;
    vec3 c = vec3(0.0);
    float wSum = 0.0;
    for (int iy = -2; iy <= 2; ++iy)
    {
        for (int ix = -2; ix <= 2; ++ix)
        {
            vec2 off = vec2(float(ix), float(iy)) * 0.5;
            float w = exp(-0.5 * dot(off, off));
            c += texture2D(s_texture, clamp(uv + off * texel, vec2(0.0), vec2(1.0))).rgb * w;
            wSum += w;
        }
    }
    return c / wSum;
}

// 与 nano colorTintBlend 选项对齐(0~9): Normal/Multiply/Screen/Overlay/SoftLight/HardLight/Color/Hue/Saturation/Luminosity.
// HSL 系四种(Color/Hue/Saturation/Luminosity)按 W3C compositing-1 规范计算.

vec3 rgbToHsl(vec3 c)
{
    float mx = max(max(c.r, c.g), c.b);
    float mn = min(min(c.r, c.g), c.b);
    float l = (mx + mn) * 0.5;
    float h = 0.0;
    float s = 0.0;
    float d = mx - mn;
    if (d > 1e-5)
    {
        s = l > 0.5 ? d / (2.0 - mx - mn) : d / (mx + mn);
        if (mx == c.r) h = (c.g - c.b) / d + (c.g < c.b ? 6.0 : 0.0);
        else if (mx == c.g) h = (c.b - c.r) / d + 2.0;
        else h = (c.r - c.g) / d + 4.0;
        h /= 6.0;
    }
    return vec3(h, s, l);
}

float hueToRgb(float p, float q, float t)
{
    if (t < 0.0) t += 1.0;
    if (t > 1.0) t -= 1.0;
    if (t < 1.0 / 6.0) return p + (q - p) * 6.0 * t;
    if (t < 0.5) return q;
    if (t < 2.0 / 3.0) return p + (q - p) * (2.0 / 3.0 - t) * 6.0;
    return p;
}

vec3 hslToRgb(vec3 hsl)
{
    float h = hsl.x;
    float s = hsl.y;
    float l = hsl.z;
    if (s < 1e-5) return vec3(l);
    float q = l < 0.5 ? l * (1.0 + s) : l + s - l * s;
    float p = 2.0 * l - q;
    return vec3(
        hueToRgb(p, q, h + 1.0 / 3.0),
        hueToRgb(p, q, h),
        hueToRgb(p, q, h - 1.0 / 3.0));
}

vec3 blendOverlay(vec3 base, vec3 tint)
{
    vec3 mul = 2.0 * base * tint;
    vec3 scr = vec3(1.0) - 2.0 * (vec3(1.0) - base) * (vec3(1.0) - tint);
    return mix(mul, scr, step(vec3(0.5), base));
}

vec3 blendHardLight(vec3 base, vec3 tint)
{
    // hard-light(b, t) = overlay(t, b)
    return blendOverlay(tint, base);
}

vec3 blendSoftLight(vec3 base, vec3 tint)
{
    // W3C compositing-1 soft-light 公式
    vec3 d = mix(sqrt(base), ((16.0 * base - 12.0) * base + 4.0) * base, step(base, vec3(0.25)));
    vec3 lo = base - (1.0 - 2.0 * tint) * base * (1.0 - base);
    vec3 hi = base + (2.0 * tint - 1.0) * (d - base);
    return mix(lo, hi, step(vec3(0.5), tint));
}

vec3 applyTintBlend(vec3 base, vec3 tint, float mode)
{
    if (mode < 0.5) return tint;                                   // 0 Normal
    if (mode < 1.5) return base * tint;                            // 1 Multiply
    if (mode < 2.5) return vec3(1.0) - (vec3(1.0) - base) * (vec3(1.0) - tint); // 2 Screen
    if (mode < 3.5) return blendOverlay(base, tint);               // 3 Overlay
    if (mode < 4.5) return blendSoftLight(base, tint);             // 4 SoftLight
    if (mode < 5.5) return blendHardLight(base, tint);             // 5 HardLight

    vec3 baseHSL = rgbToHsl(base);
    vec3 tintHSL = rgbToHsl(tint);
    if (mode < 6.5) return hslToRgb(vec3(tintHSL.x, tintHSL.y, baseHSL.z));   // 6 Color
    if (mode < 7.5) return hslToRgb(vec3(tintHSL.x, baseHSL.y, baseHSL.z));   // 7 Hue
    if (mode < 8.5) return hslToRgb(vec3(baseHSL.x, tintHSL.y, baseHSL.z));   // 8 Saturation
    return hslToRgb(vec3(baseHSL.x, baseHSL.y, tintHSL.z));                   // 9 Luminosity
}

void main()
{
    vec4 origSample = texture2D(s_texture, v_texcoord);
    vec3 origRGB = origSample.rgb;

    float fontPx = max(5.0, u_font_size);
    vec2 cellSize = vec2(fontPx * 0.62, fontPx * 1.15);
    vec2 cellOrigin = floor(gl_FragCoord.xy / cellSize) * cellSize;
    vec2 cellCenter = cellOrigin + cellSize * 0.5;
    vec2 cellCenterUV = cellCenter / u_canvas_size;

    vec3 srcRGB = texture2D(s_texture, cellCenterUV).rgb;
    float luma = dot(srcRGB, LUMA_COEF);

    vec2 texStep = 1.0 / u_canvas_size;
    float l_tl = sampleLuma(cellCenterUV + vec2(-texStep.x, -texStep.y));
    float l_t  = sampleLuma(cellCenterUV + vec2(      0.0, -texStep.y));
    float l_tr = sampleLuma(cellCenterUV + vec2( texStep.x, -texStep.y));
    float l_l  = sampleLuma(cellCenterUV + vec2(-texStep.x,       0.0));
    float l_r  = sampleLuma(cellCenterUV + vec2( texStep.x,       0.0));
    float l_bl = sampleLuma(cellCenterUV + vec2(-texStep.x,  texStep.y));
    float l_b  = sampleLuma(cellCenterUV + vec2(      0.0,  texStep.y));
    float l_br = sampleLuma(cellCenterUV + vec2( texStep.x,  texStep.y));
    float gx = -l_tl - 2.0 * l_l - l_bl + l_tr + 2.0 * l_r + l_br;
    float gy = -l_tl - 2.0 * l_t - l_tr + l_bl + 2.0 * l_b + l_br;
    float edge = clamp(length(vec2(gx, gy)), 0.0, 1.0);

    float P = mix(luma, 1.0 - luma, u_invert);
    P = clamp(P * (1.0 - u_edge_emphasis * edge), 0.0, 1.0);

    float idx = floor(P * (u_char_count - 1.0));
    idx = clamp(idx, 0.0, u_char_count - 1.0);

    vec2 local = clamp((gl_FragCoord.xy - cellOrigin) / cellSize, vec2(0.0), vec2(1.0));
    vec2 atlasUV = vec2((idx + local.x) / u_char_count, local.y);
    float charMask = texture2D(s_char_atlas, atlasUV).r;

    float coverageGate = step(luma, u_coverage);
    charMask *= coverageGate;

    float cK = (u_char_contrast >= 0.0)
               ? (1.0 + u_char_contrast)
               : (1.0 / max(1.0 - u_char_contrast, 0.0001));
    vec3 charColor = (srcRGB + vec3(u_char_brightness * 0.5) - vec3(0.5)) * cK + vec3(0.5);
    charColor = clamp(charColor, 0.0, 1.0);

    // 字符颜色滑杆: hue=0 保留当前色; hue>0 按 HSV 色相覆盖, 保留原亮度(luma).
    if (u_char_hue > 0.0001)
    {
        float hueL = dot(charColor, LUMA_COEF);
        vec3 hp = abs(fract(vec3(u_char_hue) + vec3(0.0, 2.0/3.0, 1.0/3.0)) * 6.0 - 3.0);
        vec3 hueRGB = clamp(hp - 1.0, 0.0, 1.0);
        charColor = hueRGB * hueL * 2.0;            // *2 保持视觉亮度接近原样
        charColor = clamp(charColor, 0.0, 1.0);
    }

    vec3 blurredSrc = sampleBlurred(v_texcoord, u_bg_blur);
    vec3 baseBG = mix(u_bg_color, blurredSrc, u_bg_opacity);

    vec3 finalColor = mix(baseBG, charColor, clamp(charMask * u_char_opacity, 0.0, 1.0));

    vec3 tinted = applyTintBlend(finalColor, u_color_tint, u_color_tint_blend);
    finalColor = mix(finalColor, tinted, u_color_tint_opacity);

    gl_FragColor = vec4(mix(origRGB, finalColor, u_degree), origSample.a);
}