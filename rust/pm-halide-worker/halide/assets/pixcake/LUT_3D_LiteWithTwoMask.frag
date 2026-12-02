#if defined(FRAMEBUFFER_FETCH_ADRENO)
#extension GL_EXT_shader_framebuffer_fetch : require
#define FRAMEBUFFER_FETCH
#elif defined(FRAMEBUFFER_FETCH_MALI)
#extension GL_ARM_shader_framebuffer_fetch : enable
#define FRAMEBUFFER_FETCH
#endif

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

#ifndef FRAMEBUFFER_FETCH
uniform sampler2D s_src_texture;
varying vec2 v_src_texcoord_out;
#endif

uniform sampler2D s_mask_texture;
uniform sampler2D s_extra_mask_texture;
uniform sampler2D s_lut_texture;

varying vec2 v_mask_texcoord_out;
varying vec2 v_extra_mask_texcoord_out;
uniform float u_alpha;

lowp vec4 Lut3DLite(highp vec3 textureColor, sampler2D s_LutTex)
{
    mediump float blueColor = textureColor.b * 15.0;
    mediump vec2 quad1;
    quad1.y = max(min(4.0,floor(floor(blueColor) * 0.25)),0.0);
    quad1.x = max(min(4.0,floor(blueColor) - (quad1.y * 4.0)),0.0);

    mediump vec2 quad2;
    quad2.y = max(min(floor(ceil(blueColor) * 0.25),4.0),0.0);
    quad2.x = max(min(ceil(blueColor) - (quad2.y * 4.0),4.0),0.0);

    highp vec2 texPos1;
    texPos1.x = (quad1.x * 0.25) + 0.0078125 + ((0.234375) * textureColor.r);
    texPos1.y = (quad1.y * 0.25) + 0.0078125 + ((0.234375) * textureColor.g);

    highp vec2 texPos2;
    texPos2.x = (quad2.x * 0.25) + 0.0078125 + ((0.234375) * textureColor.r);
    texPos2.y = (quad2.y * 0.25) + 0.0078125 + ((0.234375) * textureColor.g);

    lowp vec4 newColor1 = texture2D(s_LutTex, texPos1);
    lowp vec4 newColor2 = texture2D(s_LutTex, texPos2);

    mediump vec4 newColor = mix(newColor1, newColor2, fract(blueColor));
    return newColor;
}

float GetMaskWeight()
{
    vec4 mask_color = texture2D(s_mask_texture, v_mask_texcoord_out);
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

float GetExtralMaskWeight()
{
    vec4 mask_color = texture2D(s_extra_mask_texture, v_extra_mask_texcoord_out);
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
#ifdef FRAMEBUFFER_FETCH

#if defined(FRAMEBUFFER_FETCH_ADRENO)
    vec4 src_color = gl_LastFragData[0];
#elif defined(FRAMEBUFFER_FETCH_MALI)
    vec4 src_color = gl_LastFragColorARM;
#endif

#else
    vec4 src_color = texture2D(s_src_texture, v_src_texcoord_out);
#endif

    vec3 ref_color = Lut3D(src_color.rgb, s_lut_texture).rgb;
    vec3 res_color = clamp(src_color.rgb + (ref_color - src_color.rgb) * u_alpha, 0.0, 1.0);

    float mask_weight = GetMaskWeight();
    float extral_mask_weight = GetExtralMaskWeight();
    mask_weight *= extral_mask_weight;
    gl_FragColor = vec4(mix(src_color.rgb, res_color.rgb, mask_weight), src_color.a);
}
