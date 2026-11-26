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
uniform sampler2D sucaiTexture;

varying vec2 sucaiUV;
uniform float circleSize;

// ===== 图层混合函数库(复用自 OverLay/BlendImageLayerNormal.frag,叠加方式由编译期宏选择)=====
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

void main() {

    vec4 resultCol = texture2D(s_texture, v_texcoord);

    // 素材随圆圈(鱼眼)缩放
    vec2 newSucaiUV = (sucaiUV - 0.5) / circleSize + 0.5;
    vec4 sucaiCol = texture2D(sucaiTexture, newSucaiUV);

    vec3 baseColor = resultCol.rgb;
    vec3 blendColor = sucaiCol.rgb;
    vec3 refColor;

#if defined NORMAL
    refColor = BlendNormal(baseColor, blendColor);
#elif defined DARKEN
    refColor = BlendDarken(baseColor, blendColor);
#elif defined MULTIPLY
    refColor = BlendMultiply(baseColor, blendColor);
#elif defined COLOR_BURN
    refColor = BlendColorBurn(baseColor, blendColor);
#elif defined LINEAR_BURN
    refColor = BlendLinearBurn(baseColor, blendColor);
#elif defined LIGHTEN
    refColor = BlendLighten(baseColor, blendColor);
#elif defined SCREEN
    refColor = BlendScreen(baseColor, blendColor);
#elif defined COLOR_DODGE
    refColor = BlendColorDodge(baseColor, blendColor);
#elif defined LINEAR_DODGE
    refColor = BlendAdd(baseColor, blendColor);
#elif defined ADD
    refColor = BlendAdd(baseColor, blendColor);
#elif defined OVERLAY
    refColor = BlendOverlay(baseColor, blendColor);
#elif defined SOFT_LIGHT
    refColor = BlendSoftLight(baseColor, blendColor);
#elif defined HARD_LIGHT
    refColor = BlendHardLight(baseColor, blendColor);
#elif defined VIVID_LIGHT
    refColor = BlendVividLight(baseColor, blendColor);
#elif defined LINEAR_LIGHT
    refColor = BlendLinearLight(baseColor, blendColor);
#elif defined PIN_LIGHT
    refColor = BlendPinLight(baseColor, blendColor);
#elif defined HARD_MIX
    refColor = BlendHardMix(baseColor, blendColor);
#elif defined DIFFERENCE
    refColor = BlendDifference(baseColor, blendColor);
#elif defined EXCLUSION
    refColor = BlendExclusion(baseColor, blendColor);
#elif defined SUBTRACT
    refColor = BlendSubtract(baseColor, blendColor);
#elif defined HUE
    refColor = BlendHue(baseColor, blendColor);
#elif defined SATURATION
    refColor = BlendSaturation(baseColor, blendColor);
#elif defined COLOR
    refColor = BlendColor(baseColor, blendColor);
#elif defined LUMINOSITY
    refColor = BlendLuminosity(baseColor, blendColor);
#elif defined AVERAGE
    refColor = BlendAverage(baseColor, blendColor);
#elif defined NEGATION
    refColor = BlendNegation(baseColor, blendColor);
#elif defined HARD_REFLECT
    refColor = BlendReflect(baseColor, blendColor);
#elif defined HARD_GLOW
    refColor = BlendGlow(baseColor, blendColor);
#elif defined HARD_PHOENIX
    refColor = BlendPhoenix(baseColor, blendColor);
#else
    refColor = blendColor;
#endif

    resultCol.rgb = mix(resultCol.rgb, refColor, sucaiCol.a);
    gl_FragColor = resultCol;
}
