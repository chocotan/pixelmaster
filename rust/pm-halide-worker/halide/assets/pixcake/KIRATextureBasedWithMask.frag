#ifdef GL_ES//for discriminate GLES & GL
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
uniform sampler2D s_kiratexture;
uniform sampler2D s_dataTexture;  // 数据纹理
uniform sampler2D s_mask_texture;

uniform int u_stampCount;
uniform vec2 u_stampSizeInUV;
uniform float u_canvasAspect;
uniform float u_dataTextureWidth;  // 数据纹理宽度

/**
 * 从数据纹理中获取贴图参数
 * 数据布局:
 * - Row 0 (y=0): center.x, center.y, scale, rotation
 * - Row 1 (y=1): opacity, 0, 0, 0
 */
vec4 getStampData0(int index) {
    float u = (float(index) + 0.5) / u_dataTextureWidth;
    return texture2D(s_dataTexture, vec2(u, 0.25));  // y=0.25 采样第一行
}

float getStampOpacity(int index) {
    float u = (float(index) + 0.5) / u_dataTextureWidth;
    vec4 data = texture2D(s_dataTexture, vec2(u, 0.75));  // y=0.75 采样第二行
    return data.r;
}

vec4 Desaturate(vec3 color, float Desaturation)
{
    vec3 grayXfer = vec3(0.3, 0.59, 0.11);
    vec3 gray = vec3(dot(grayXfer, color));
    return vec4(mix(color, gray, Desaturation), 1.0);
}

vec3 RGBtoHCV(vec3 rgb)
{
    vec4 p = (rgb.g < rgb.b) ? vec4(rgb.bg, -1.0, 2.0/3.0) : vec4(rgb.gb, 0.0, -1.0/3.0);
    vec4 q = (rgb.r < p.x) ? vec4(p.xyw, rgb.r) : vec4(rgb.r, p.yzx);

    float c = q.x - min(q.w, q.y);
    float h = abs((q.w - q.y) / (6.0*c + 1e-7) + q.z);
    float v = q.x;

    return vec3(h, c, v);
}

vec3 RGBToHSL(vec3 rgb)
{
    vec3 hcv = RGBtoHCV(rgb);

    float lum = hcv.z - hcv.y * 0.5;
    float sat = hcv.y / (1.0 - abs(2.0*lum - 1.0) + 1e-7);

    return vec3(hcv.x, sat, lum);
}

vec3 HUEtoRGB(float hue)
{
    float r = abs(6.0*hue - 3.0) - 1.0;
    float g = 2.0 - abs(6.0*hue - 2.0);
    float b = 2.0 - abs(6.0*hue - 4.0);
    return clamp(vec3(r, g, b), 0.0, 1.0);
}

vec3 HSLToRGB(vec3 hsl)
{
    vec3 rgb = HUEtoRGB(hsl.x);
    float c = (1.0 - abs(2.0 * hsl.z - 1.0)) * hsl.y;
    rgb = (rgb - 0.5) * c + hsl.z;
    return rgb;
}

vec3 ContrastSaturationBrightness(vec3 color, float brt, float sat, float con)
{
    const float AvgLumR = 0.5;
    const float AvgLumG = 0.5;
    const float AvgLumB = 0.5;

    const vec3 LumCoeff = vec3(0.2125, 0.7154, 0.0721);

    vec3 AvgLumin = vec3(AvgLumR, AvgLumG, AvgLumB);
    vec3 brtColor = color * brt;
    vec3 intensity = vec3(dot(brtColor, LumCoeff));
    vec3 satColor = mix(intensity, brtColor, sat);
    vec3 conColor = mix(AvgLumin, satColor, con);
    return conColor;
}

#define BlendLinearDodgef 			BlendAddf
#define BlendLinearBurnf 			BlendSubstractf
#define BlendAddf(base, blend) 		min(base + blend, 1.0)
#define BlendSubstractf(base, blend) 	max(base + blend - 1.0, 0.0)
#define BlendLightenf(base, blend) 		max(blend, base)
#define BlendDarkenf(base, blend) 		min(blend, base)
#define BlendLinearLightf(base, blend) 	(blend < 0.5 ? BlendLinearBurnf(base, (2.0 * blend)) : BlendLinearDodgef(base, (2.0 * (blend - 0.5))))
#define BlendScreenf(base, blend) 		(1.0 - ((1.0 - base) * (1.0 - blend)))
#define BlendOverlayf(base, blend) 	(base < 0.5 ? (2.0 * base * blend) : (1.0 - 2.0 * (1.0 - base) * (1.0 - blend)))
#define BlendSoftLightf(base, blend) 	((blend < 0.5) ? (2.0 * base * blend + base * base * (1.0 - 2.0 * blend)) : (sqrt(base) * (2.0 * blend - 1.0) + 2.0 * base * (1.0 - blend)))
#define BlendColorDodgef(base, blend) 	((blend == 1.0) ? blend : min(base / (1.0 - blend), 1.0))
#define BlendColorBurnf(base, blend) 	((blend == 0.0) ? blend : max((1.0 - ((1.0 - base) / blend)), 0.0))
#define BlendVividLightf(base, blend) 	((blend < 0.5) ? BlendColorBurnf(base, (2.0 * blend)) : BlendColorDodgef(base, (2.0 * (blend - 0.5))))
#define BlendPinLightf(base, blend) 	((blend < 0.5) ? BlendDarkenf(base, (2.0 * blend)) : BlendLightenf(base, (2.0 *(blend - 0.5))))
#define BlendHardMixf(base, blend) 	((BlendVividLightf(base, blend) < 0.5) ? 0.0 : 1.0)
#define BlendReflectf(base, blend) 		((blend == 1.0) ? blend : min(base * base / (1.0 - blend), 1.0))

#define Blend(base, blend, funcf)            vec3(funcf(base.r, blend.r), funcf(base.g, blend.g), funcf(base.b, blend.b))

#define BlendNormal(base, blend)             (blend)
#define BlendLighten                         BlendLightenf
#define BlendDarken                          BlendDarkenf
#define BlendMultiply(base, blend)           (base * blend)
#define BlendAverage(base, blend)            ((base + blend) / 2.0)
#define BlendAdd(base, blend)                min(base + blend, vec3(1.0))
#define BlendSubtract(base, blend)           max(base + blend - vec3(1.0), vec3(0.0))
#define BlendDifference(base, blend)         abs(base - blend)
#define BlendNegation(base, blend)           (vec3(1.0) - abs(vec3(1.0) - base - blend))
#define BlendExclusion(base, blend)          (base + blend - 2.0 * base * blend)
#define BlendScreen(base, blend)             vec3(BlendScreenf(base.r, blend.r), BlendScreenf(base.g, blend.g), BlendScreenf(base.b, blend.b))
#define BlendOverlay(base, blend)            vec3(BlendOverlayf(base.r, blend.r), BlendOverlayf(base.g, blend.g), BlendOverlayf(base.b, blend.b))
#define BlendSoftLight(base, blend)          vec3(BlendSoftLightf(base.r, blend.r), BlendSoftLightf(base.g, blend.g), BlendSoftLightf(base.b, blend.b))
#define BlendHardLight(base, blend)          BlendOverlay(blend, base)
#define BlendColorDodge(base, blend)         vec3(BlendColorDodgef(base.r, blend.r), BlendColorDodgef(base.g, blend.g), BlendColorDodgef(base.b, blend.b))
#define BlendColorBurn(base, blend)          vec3(BlendColorBurnf(base.r, blend.r), BlendColorBurnf(base.g, blend.g), BlendColorBurnf(base.b, blend.b))
#define BlendLinearDodge                     BlendAdd
#define BlendLinearBurn                      BlendSubstract
#define BlendLinearLight(base, blend)        vec3(BlendLinearLightf(base.r, blend.r), BlendLinearLightf(base.g, blend.g), BlendLinearLightf(base.b, blend.b))
#define BlendVividLight(base, blend)         vec3(BlendVividLightf(base.r, blend.r), BlendVividLightf(base.g, blend.g), BlendVividLightf(base.b, blend.b))
#define BlendPinLight(base, blend)           vec3(BlendPinLightf(base.r, blend.r), BlendPinLightf(base.g, blend.g), BlendPinLightf(base.b, blend.b))
#define BlendHardMix(base, blend)            vec3(BlendHardMixf(base.r, blend.r), BlendHardMixf(base.g, blend.g), BlendHardMixf(base.b, blend.b))
#define BlendReflect(base, blend)            vec3(BlendReflectf(base.r, blend.r), BlendReflectf(base.g, blend.g), BlendReflectf(base.b, blend.b))
#define BlendGlow(base, blend)               BlendReflect(blend, base)
#define BlendPhoenix(base, blend)           (min(base, blend) - max(base, blend) + vec3(1.0))
#define BlendOpacity(base, blend, F, O)     (F(base, blend) * O + blend * (1.0 - O))


float GetMaskWeight()
{
    vec4 mask_color = texture2D(s_mask_texture, v_texcoord);
#if defined MASK_R
    return mask_color.r;
#elif defined MASK_G
    return mask_color.g;
#elif defined MASK_B
    return mask_color.b;
#elif defined MASK_A
    return mask_color.a;
#elif defined MASK_RG
    return clamp(mask_color.r + mask_color.g, 0.0, 1.0);
#elif defined MASK_RB
    return clamp(mask_color.r + mask_color.b, 0.0, 1.0);
#elif defined MASK_RA
    return clamp(mask_color.r + mask_color.a, 0.0, 1.0);
#elif defined MASK_GB
    return clamp(mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined MASK_GA
    return clamp(mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined MASK_BA
    return clamp(mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_RGB
    return clamp(mask_color.r + mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined MASK_RGA
    return clamp(mask_color.r + mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined MASK_RBA
    return clamp(mask_color.r + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_GBA
    return clamp(mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_RGBA
    return clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#else
    return mask_color.r;
#endif
}

void main() {
    vec4 src_color = texture2D(s_texture, v_texcoord);
    vec4 ref_color = src_color;
    float mask_weight = GetMaskWeight();
#ifndef FLIPMASK
    mask_weight = 1.0 - mask_weight;
#endif
    float factor = clamp(getStampOpacity(0), 0.0, 1.0) * mask_weight;
    float opa = 0.0;

    for (int i = 0; i < 1000; ++i) {  // 使用较大的循环上限，通过 u_stampCount 控制实际迭代次数
        if (i >= u_stampCount) break;

        // 从数据纹理获取参数
        vec4 data0 = getStampData0(i);
        vec2 center = data0.xy;
        float scale = data0.z;
        float rot = data0.w;

        // 以 center 为中心，计算片段到 stamp 局部坐标（以 stamp 的中心为 (0,0)）
        vec2 local = v_texcoord - center; // UV 偏移

        // 旋转（围绕中心）
        float c = cos(-rot);
        float s = sin(-rot);
        mat2 R = mat2(c, -s, s, c);

        // 在物理坐标系（以 canvasHeight 为基准）下旋转，避免 UV 非均匀缩放导致 stamp 形变
        vec2 localPhys = vec2(local.x * u_canvasAspect, local.y);
        vec2 rotatedPhys = R * localPhys;
        vec2 rotatedUV = vec2(rotatedPhys.x / u_canvasAspect, rotatedPhys.y);

        // 把 rotatedUV 除以 scale 和 stampSizeInUV，得到相对于贴图的 -0.5..0.5 范围（中心在0）
        vec2 rotated = rotatedUV / (u_stampSizeInUV * scale);

        // 转换到 stamp uv（0..1），假设 stamp 的中心对应 (0.5,0.5)
        vec2 stampUV = rotated + vec2(0.5);
#if defined LEFTTOP
        stampUV = rotated;
#elif defined RIGHTTOP
        stampUV = rotated + vec2(1.0,.0);
#elif defined LEFTBOTTOM
        stampUV = rotated + vec2(0.0,1.0);
#elif defined RIGHTBOTTOM
        stampUV = rotated + vec2(1.0,1.0);
#endif
        // 只在 stampUV 在 [0,1] 内时采样
        if (stampUV.x >= 0.0 && stampUV.x <= 1.0 && stampUV.y >= 0.0 && stampUV.y <= 1.0) {
            vec4 blend_color = texture2D(s_kiratexture, stampUV);
#if defined STICKER_PREMULT
            // 贴纸纹理为预乘 alpha 存储(双线性在预乘域插值不会产生白边), 采样后除以 alpha 还原直通颜色
            blend_color.rgb = clamp(blend_color.rgb / max(blend_color.a, 1e-4), 0.0, 1.0);
#endif
            // 取当前 stamp 自身的 alpha, 并记录混合前颜色, 用于按 alpha 合成(透明背景不污染相邻贴纸)
            opa = clamp(blend_color.a, 0.0, 1.0);
            vec3 baseRGB = ref_color.rgb;
#if defined NORMAL
            ref_color.rgb = BlendNormal(ref_color.rgb, blend_color.rgb);

#elif defined DARKEN
            ref_color.rgb = BlendDarken(ref_color.rgb, blend_color.rgb);

#elif defined MULTIPLY
            ref_color.rgb = BlendMultiply(ref_color.rgb, blend_color.rgb);

#elif defined COLOR_BURN
            ref_color.rgb = BlendColorBurn(ref_color.rgb, blend_color.rgb);

#elif defined LINEAR_BURN
            ref_color.rgb = BlendLinearBurn(ref_color.rgb, blend_color.rgb);

#elif defined LIGHTEN
            ref_color.rgb = BlendLighten(ref_color.rgb, blend_color.rgb);

#elif defined SCREEN
            ref_color.rgb = BlendScreen(ref_color.rgb, blend_color.rgb);

#elif defined COLOR_DODGE
            ref_color.rgb = BlendColorDodge(ref_color.rgb, blend_color.rgb);

#elif defined LINEAR_DODGE
            ref_color.rgb = BlendAdd(ref_color.rgb, blend_color.rgb);

#elif defined ADD
            ref_color.rgb = BlendAdd(ref_color.rgb, blend_color.rgb);

#elif defined OVERLAY
            ref_color.rgb = BlendOverlay(ref_color.rgb, blend_color.rgb);

#elif defined SOFT_LIGHT
            ref_color.rgb = BlendSoftLight(ref_color.rgb, blend_color.rgb);

#elif defined HARD_LIGHT
            ref_color.rgb = BlendHardLight(ref_color.rgb, blend_color.rgb);

#elif defined VIVID_LIGHT
            ref_color.rgb = BlendVividLight(ref_color.rgb, blend_color.rgb);

#elif defined LINEAR_LIGHT
            ref_color.rgb = BlendLinearLight(ref_color.rgb, blend_color.rgb);

#elif defined PIN_LIGHT
            ref_color.rgb = BlendPinLight(ref_color.rgb, blend_color.rgb);

#elif defined HARD_MIX
            ref_color.rgb = BlendHardMix(ref_color.rgb, blend_color.rgb);

#elif defined DIFFERENCE
            ref_color.rgb = BlendDifference(ref_color.rgb, blend_color.rgb);

#elif defined EXCLUSION
            ref_color.rgb = BlendExclusion(ref_color.rgb, blend_color.rgb);

#elif defined SUBTRACT
            ref_color.rgb = BlendSubtract(ref_color.rgb, blend_color.rgb);

#elif defined HUE
            ref_color.rgb = BlendHue(ref_color.rgb, blend_color.rgb);

#elif defined SATURATION
            ref_color.rgb = BlendSaturation(ref_color.rgb, blend_color.rgb);

#elif defined COLOR
            ref_color.rgb = BlendColor(ref_color.rgb, blend_color.rgb);

#elif defined LUMINOSITY
            ref_color.rgb = BlendLuminosity(ref_color.rgb, blend_color.rgb);

#elif defined AVERAGE
            ref_color.rgb = BlendAverage(ref_color.rgb, blend_color.rgb);

#elif defined NEGATION
            ref_color.rgb = BlendNegation(ref_color.rgb, blend_color.rgb);

#elif defined HARD_REFLECT
            ref_color.rgb = BlendReflect(ref_color.rgb, blend_color.rgb);

#elif defined HARD_GLOW
            ref_color.rgb = BlendGlow(ref_color.rgb, blend_color.rgb);

#elif defined HARD_PHOENIX
            ref_color.rgb = BlendPhoenix(ref_color.rgb, blend_color.rgb);

#else
            ref_color.rgb = blend_color.rgb;
#endif
            // 用 stamp 自身 alpha 做 over 合成: alpha=0 的透明背景区保持 baseRGB 不变, 不覆盖其他贴纸
            ref_color.rgb = mix(baseRGB, ref_color.rgb, opa);
        }
    }
    ref_color = vec4(mix(src_color.rgb, ref_color.rgb, factor), src_color.a);
    gl_FragColor = ref_color;
}
