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

uniform sampler2D s_texture;
uniform sampler2D s_material_texture;
uniform sampler2D s_mask_texture;
uniform sampler2D s_extra_mask_texture;

varying vec2 v_material_texcoord_out;
#ifdef ENABLE_MASK_TEXCOORD
varying vec2 v_mask_texcoord_out;
varying vec2 v_extra_mask_texcoord_out;
#endif
uniform float u_alpha;
varying vec2 v_src_texcoord;
#ifdef NOWARPMASK
varying vec2 v_extra_nowarp_mask_texcoord_out;
#endif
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

#define BlendLinearDodgef           BlendAddf
#define BlendLinearBurnf            BlendSubstractf
#define BlendAddf(base, blend)      min(base + blend, 1.0)
#define BlendSubstractf(base, blend)    max(base + blend - 1.0, 0.0)
#define BlendLightenf(base, blend)      max(blend, base)
#define BlendDarkenf(base, blend)       min(blend, base)
#define BlendLinearLightf(base, blend)  (blend < 0.5 ? BlendLinearBurnf(base, (2.0 * blend)) : BlendLinearDodgef(base, (2.0 * (blend - 0.5))))
#define BlendScreenf(base, blend)       (1.0 - ((1.0 - base) * (1.0 - blend)))
#define BlendOverlayf(base, blend)  (base < 0.5 ? (2.0 * base * blend) : (1.0 - 2.0 * (1.0 - base) * (1.0 - blend)))
#define BlendSoftLightf(base, blend)    ((blend < 0.5) ? (2.0 * base * blend + base * base * (1.0 - 2.0 * blend)) : (sqrt(base) * (2.0 * blend - 1.0) + 2.0 * base * (1.0 - blend)))
#define BlendColorDodgef(base, blend)   ((blend == 1.0) ? blend : min(base / (1.0 - blend), 1.0))
#define BlendColorBurnf(base, blend)    ((blend == 0.0) ? blend : max((1.0 - ((1.0 - base) / blend)), 0.0))
#define BlendVividLightf(base, blend)   ((blend < 0.5) ? BlendColorBurnf(base, (2.0 * blend)) : BlendColorDodgef(base, (2.0 * (blend - 0.5))))
#define BlendPinLightf(base, blend)     ((blend < 0.5) ? BlendDarkenf(base, (2.0 * blend)) : BlendLightenf(base, (2.0 *(blend - 0.5))))
#define BlendHardMixf(base, blend)  ((BlendVividLightf(base, blend) < 0.5) ? 0.0 : 1.0)
#define BlendReflectf(base, blend)      ((blend == 1.0) ? blend : min(base * base / (1.0 - blend), 1.0))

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

vec3 BlendHue(vec3 base, vec3 blend)
{
    vec3 baseHSL = RGBToHSL(base);
    return HSLToRGB(vec3(RGBToHSL(blend).r, baseHSL.g, baseHSL.b));
}

vec3 BlendSaturation(vec3 base, vec3 blend)
{
    vec3 baseHSL = RGBToHSL(base);
    return HSLToRGB(vec3(baseHSL.r, RGBToHSL(blend).g, baseHSL.b));
}

vec3 BlendColor(vec3 base, vec3 blend)
{
    vec3 blendHSL = RGBToHSL(blend);
    return HSLToRGB(vec3(blendHSL.r, blendHSL.g, RGBToHSL(base).b));
}

vec3 BlendLuminosity(vec3 base, vec3 blend)
{
    vec3 baseHSL = RGBToHSL(base);
    return HSLToRGB(vec3(baseHSL.r, baseHSL.g, RGBToHSL(blend).b));
}

float GetMaskWeight(vec4 mask_color)
{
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

float GetExtralMaskWeight(vec4 mask_color)
{
#if defined EXTRA_MASK_R
    return mask_color.r;
#elif defined EXTRA_MASK_G
    return mask_color.g;
#elif defined EXTRA_MASK_B
    return mask_color.b;
#elif defined EXTRA_MASK_A
    return mask_color.a;
#elif defined EXTRA_MASK_RG
    return clamp(mask_color.r + mask_color.g, 0.0, 1.0);
#elif defined EXTRA_MASK_RB
    return clamp(mask_color.r + mask_color.b, 0.0, 1.0);
#elif defined EXTRA_MASK_RA
    return clamp(mask_color.r + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_GB
    return clamp(mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined EXTRA_MASK_GA
    return clamp(mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_BA
    return clamp(mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_RGB
    return clamp(mask_color.r + mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined EXTRA_MASK_RGA
    return clamp(mask_color.r + mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_RBA
    return clamp(mask_color.r + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_GBA
    return clamp(mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_RGBA
    return clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#else
    return mask_color.r;
#endif
}

void main()
{
    vec4 src_color = texture2D(s_texture, v_src_texcoord);
    
    vec4 blend_color = texture2D(s_material_texture, v_material_texcoord_out);

    float factor = blend_color.a * u_alpha;
    
    vec4 mask_color;
    vec4 extra_mask_color;
#ifdef ENABLE_MASK_TEXCOORD
    mask_color = texture2D(s_mask_texture, v_mask_texcoord_out);
    extra_mask_color = texture2D(s_extra_mask_texture, v_extra_mask_texcoord_out);
#else
    mask_color = texture2D(s_mask_texture, v_src_texcoord);
#ifdef NOWARPMASK
    extra_mask_color = texture2D(s_extra_mask_texture, v_extra_nowarp_mask_texcoord_out);
#else
    extra_mask_color = texture2D(s_extra_mask_texture, v_src_texcoord);
#endif
#endif

    float mask_weight = GetMaskWeight(mask_color);
    factor *= mask_weight;

    float extral_mask_weight = GetExtralMaskWeight(extra_mask_color);
    factor *= extral_mask_weight;

    vec4 res_color = src_color;
    if (factor > 0.01)
    {
        vec3 ref_color;

#if defined NORMAL
        ref_color.rgb = BlendNormal(src_color.rgb, blend_color.rgb);

#elif defined DARKEN
        ref_color.rgb = BlendDarken(src_color.rgb, blend_color.rgb);

#elif defined MULTIPLY
        ref_color.rgb = BlendMultiply(src_color.rgb, blend_color.rgb);

#elif defined COLOR_BURN
        ref_color.rgb = BlendColorBurn(src_color.rgb, blend_color.rgb);

#elif defined LINEAR_BURN
        ref_color.rgb = BlendLinearBurn(src_color.rgb, blend_color.rgb);

#elif defined LIGHTEN
        ref_color.rgb = BlendLighten(src_color.rgb, blend_color.rgb);

#elif defined SCREEN
        ref_color.rgb = BlendScreen(src_color.rgb, blend_color.rgb);

#elif defined COLOR_DODGE
        ref_color.rgb = BlendColorDodge(src_color.rgb, blend_color.rgb);

#elif defined LINEAR_DODGE
        ref_color.rgb = BlendAdd(src_color.rgb, blend_color.rgb);

#elif defined ADD
        ref_color.rgb = BlendAdd(src_color.rgb, blend_color.rgb);

#elif defined OVERLAY
        ref_color.rgb = BlendOverlay(src_color.rgb, blend_color.rgb);

#elif defined SOFT_LIGHT
        ref_color.rgb = BlendSoftLight(src_color.rgb, blend_color.rgb);

#elif defined HARD_LIGHT
        ref_color.rgb = BlendHardLight(src_color.rgb, blend_color.rgb);

#elif defined VIVID_LIGHT
        ref_color.rgb = BlendVividLight(src_color.rgb, blend_color.rgb);

#elif defined LINEAR_LIGHT
        ref_color.rgb = BlendLinearLight(src_color.rgb, blend_color.rgb);

#elif defined PIN_LIGHT
        ref_color.rgb = BlendPinLight(src_color.rgb, blend_color.rgb);

#elif defined HARD_MIX
        ref_color.rgb = BlendHardMix(src_color.rgb, blend_color.rgb);

#elif defined DIFFERENCE
        ref_color.rgb = BlendDifference(src_color.rgb, blend_color.rgb);

#elif defined EXCLUSION
        ref_color.rgb = BlendExclusion(src_color.rgb, blend_color.rgb);

#elif defined SUBTRACT
        ref_color.rgb = BlendSubtract(src_color.rgb, blend_color.rgb);

#elif defined HUE
        ref_color.rgb = BlendHue(src_color.rgb, blend_color.rgb);

#elif defined SATURATION
        ref_color.rgb = BlendSaturation(src_color.rgb, blend_color.rgb);

#elif defined COLOR
        ref_color.rgb = BlendColor(src_color.rgb, blend_color.rgb);

#elif defined LUMINOSITY
        ref_color.rgb = BlendLuminosity(src_color.rgb, blend_color.rgb);

#elif defined AVERAGE
        ref_color.rgb = BlendAverage(src_color.rgb, blend_color.rgb);

#elif defined NEGATION
        ref_color.rgb = BlendNegation(src_color.rgb, blend_color.rgb);

#elif defined HARD_REFLECT
        ref_color.rgb = BlendReflect(src_color.rgb, blend_color.rgb);

#elif defined HARD_GLOW
        ref_color.rgb = BlendGlow(src_color.rgb, blend_color.rgb);

#elif defined HARD_PHOENIX
        ref_color.rgb = BlendPhoenix(src_color.rgb, blend_color.rgb);

#else
        ref_color.rgb = blend_color.rgb;
#endif

#if defined(BLEND_ALPHA)
        res_color = vec4(ref_color.rgb, factor * src_color.a);
#else
        res_color = vec4(mix(src_color.rgb, ref_color.rgb, factor), src_color.a);
#endif
    }
    gl_FragColor = res_color;
}
