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

#ifdef EXT_FRAMEBUFFER_FETCH
#extension GL_EXT_shader_framebuffer_fetch : require
#else
uniform sampler2D s_src_texture;
varying vec2 v_src_texcoord_out;
#endif
// texture coordinates of Source image and Mask image
varying vec2 v_mask_texcoord_out;

uniform sampler2D s_mask_texture_1;

#ifdef SKIN_WHITEN
uniform sampler2D s_skin_whiten_lut;
uniform float u_skin_whiten_alpha;
#endif

#ifdef SKIN_RUDDY
uniform sampler2D s_skin_ruddy_lut;
uniform float u_skin_ruddy_alpha;
#endif

#ifdef SKIN_TEMP
uniform sampler2D s_skin_temp_lut;
uniform float u_skin_temp_alpha;
#endif

#ifdef SKIN_TINT
uniform sampler2D s_skin_tint_lut;
uniform float u_skin_tint_alpha;
#endif

#ifdef SKIN_CHOOSE
uniform sampler2D s_skin_choose_lut;
uniform float u_skin_choose_alpha;
uniform sampler2D s_mask_texture_2;
varying vec2 v_mask_texture_2_coord;
uniform sampler2D s_mask_instance;
#endif

#ifdef SKIN_LIGHTNESS
uniform sampler2D s_skin_lightness_lut;
uniform float u_skin_lightness_alpha;
#ifndef SKIN_CHOOSE
uniform sampler2D s_mask_texture_2;
varying vec2 v_mask_texture_2_coord;
uniform sampler2D s_mask_instance;
#endif
uniform float u_ifRemoveTooth;
#endif



uniform float u_toothalpha;

highp vec3 Lut3D(highp vec3 textureColor, sampler2D s_LutTex)
{
    highp float blueColor = textureColor.b * 63.0;
highp vec2 quad1;
    quad1.y = floor(floor(blueColor) / 8.0);
    quad1.x = floor(blueColor) - (quad1.y * 8.0);
    highp vec2 quad2;
    quad2.y = floor(ceil(blueColor) / 8.0);
    quad2.x = ceil(blueColor) - (quad2.y * 8.0);
    highp vec2 texPos1;
    texPos1.x = (quad1.x * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.r);
    texPos1.y = (quad1.y * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.g);
    highp vec2 texPos2;
    texPos2.x = (quad2.x * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.r);
    texPos2.y = (quad2.y * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.g);
    highp vec3 newColor1 = texture2D(s_LutTex, texPos1).rgb;
highp vec3 newColor2 = texture2D(s_LutTex, texPos2).rgb;
highp vec3 newColor = mix(newColor1, newColor2, fract(blueColor));
    return newColor;
}

const lowp float flt_epsilon=0.001;

vec3 RGBtoHCV(vec3 rgb)
{
    vec4 p = (rgb.g < rgb.b) ? vec4(rgb.bg, -1.0, 0.66666667) : vec4(rgb.gb, 0.0, -0.33333333);
    vec4 q = (rgb.r < p.x) ? vec4(p.xyw, rgb.r) : vec4(rgb.r, p.yzx);
    float c = q.x - min(q.w, q.y);
    float h = abs((q.w - q.y) / (6.0 * c + flt_epsilon) + q.z);
    return vec3(h, c, q.x);
}

vec3 RGBtoHSL(vec3 rgb)
{
    vec3 hcv = RGBtoHCV(rgb);
    float l = hcv.z - hcv.y * 0.5;
    float s = hcv.y / (1.0 - abs(l * 2.0 - 1.0) + flt_epsilon);
    return vec3(hcv.x, s, l);
}

vec3 HSLtoRGB(vec3 hsl)
{
    vec3 rgb;
    float x= hsl.x * 6.0;
    rgb.r = abs(x - 3.0) - 1.0;
    rgb.g = 2.0 - abs(x - 2.0);
    rgb.b = 2.0 - abs(x - 4.0);
    rgb = clamp(rgb, 0.0, 1.0);
    float c = (1.0 - abs(2.0 * hsl.z - 1.0)) * hsl.y;
    rgb = clamp((rgb - vec3(0.5)) * vec3(c) + vec3(hsl.z), 0.0, 1.0);
    return rgb;
}

float GetMaskWeight(sampler2D mask_texture)
{
    vec4 mask_color = texture2D(mask_texture, v_mask_texcoord_out);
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

void main()
{
    vec4 src_color = vec4(0.0);
    #ifdef EXT_FRAMEBUFFER_FETCH
    src_color = gl_LastFragData[0];
    #else
    src_color = texture2D(s_src_texture, v_src_texcoord_out);
    #endif

    float maskColor = GetMaskWeight(s_mask_texture_1);
    vec3 res_color = src_color.rgb;
    vec3 temp_color = res_color;
    vec3 skin_choose_src = res_color;

    #ifdef SKIN_WHITEN
    float f_skin_whiten_alpha = maskColor * u_skin_whiten_alpha;
    if (f_skin_whiten_alpha > 0.001) {
        temp_color = Lut3D(res_color, s_skin_whiten_lut);
        res_color = mix(res_color, temp_color, f_skin_whiten_alpha);
    }
    #endif

    #ifdef SKIN_RUDDY
    float f_skin_ruddy_alpha = maskColor * u_skin_ruddy_alpha;
    if (f_skin_ruddy_alpha > 0.001) {
        temp_color = Lut3D(res_color, s_skin_ruddy_lut);
        res_color = mix(res_color, temp_color, f_skin_ruddy_alpha);
    }
    #endif

    #ifdef SKIN_TEMP
    float f_skin_temp_alpha = maskColor * u_skin_temp_alpha;
    if (f_skin_temp_alpha > 0.001) {
        temp_color = Lut3D(res_color, s_skin_temp_lut);
        res_color = mix(res_color, temp_color, f_skin_temp_alpha);
    }
    #endif

    #ifdef SKIN_TINT
    float f_skin_tint_alpha = maskColor * u_skin_tint_alpha;
    if(f_skin_tint_alpha > 0.001){
        temp_color = Lut3D(res_color, s_skin_tint_lut);
        res_color = mix(res_color, temp_color, f_skin_tint_alpha);
    }
    #endif

    vec4 face = vec4(0.0);
    #if defined(SKIN_CHOOSE) || defined(SKIN_LIGHTNESS)
    face = texture2D(s_mask_texture_2, v_mask_texture_2_coord);
    if (u_toothalpha < 0.999) {
        face.r = face.r - face.g * (1.0 - u_toothalpha);
    }
    float ins = texture2D(s_mask_instance, v_mask_texcoord_out).r;
    face.r = face.r * ins;
    #endif

    #ifdef SKIN_CHOOSE
    float f_skin_choose_alpha = max(maskColor, face.r) * u_skin_choose_alpha;
    if (f_skin_choose_alpha > 0.001) {
        temp_color = Lut3D(res_color, s_skin_choose_lut);
        res_color = mix(res_color, temp_color, f_skin_choose_alpha);
    }
    #endif

    #ifdef SKIN_LIGHTNESS
    float f_skin_lightness_alpha = max(maskColor, face.r) * u_skin_lightness_alpha;
    if (f_skin_lightness_alpha > 0.001) {
        temp_color = Lut3D(res_color, s_skin_lightness_lut);
        res_color = mix(res_color, temp_color, f_skin_lightness_alpha);
    }
    #endif

    #ifdef SKIN_GREY
    vec3 hslSrc = RGBtoHSL(skin_choose_src.rgb);
    vec3 hslDst = RGBtoHSL(res_color.rgb);
    res_color.rgb = HSLtoRGB(vec3(hslSrc.rg,hslDst.b));
    #endif

    gl_FragColor = vec4(res_color, src_color.a);
}
