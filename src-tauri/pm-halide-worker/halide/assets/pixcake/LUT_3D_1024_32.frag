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

uniform sampler2D s_lut_texture;
uniform float u_alpha;

highp vec3 Lut3D(highp vec3 textureColor, sampler2D s_LutTex)
{
    highp float slice = textureColor.b * 31.0;
    highp float islice0 = floor(slice);
    highp float islice1 = min(31.0, islice0 + 1.0);
    highp float fslice = fract(slice);
    highp float x = textureColor.r * 31.0;
    highp float x1 = x + islice0*32.0 + 0.5;
    highp float x2 = x + islice1*32.0 + 0.5;
    highp float y = textureColor.g * 31.0 + 0.5;
    highp vec2 texPos1 = vec2(x1 / 1024.0, y/32.0);
    highp vec2 texPos2 = vec2(x2 / 1024.0, y/32.0);
    highp vec3 newColor1 = texture2D(s_LutTex, texPos1).rgb;
    highp vec3 newColor2 = texture2D(s_LutTex, texPos2).rgb;
    highp vec3 newColor = mix(newColor1, newColor2, fslice);
    
    return newColor;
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
    gl_FragColor = vec4(res_color.rgb, src_color.a);
}
