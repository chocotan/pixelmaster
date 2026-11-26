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

uniform sampler2D s_r_lut_texture;
uniform sampler2D s_g_lut_texture;
uniform sampler2D s_b_lut_texture;

uniform float u_alpha;

void main()
{
    vec4 src_color;
#ifdef FRAMEBUFFER_FETCH

#if defined(FRAMEBUFFER_FETCH_ADRENO)
    src_color = gl_LastFragData[0];
#elif defined(FRAMEBUFFER_FETCH_MALI)
    src_color = gl_LastFragColorARM;
#endif

#else
    vec4 src_color = texture2D(s_src_texture, v_src_texcoord_out);
#endif

	vec3 ref_color = src_color.rgb;
    ref_color.r = texture2D(s_r_lut_texture, vec2(src_color.r, 0.5)).r;
    ref_color.g = texture2D(s_g_lut_texture, vec2(src_color.g, 0.5)).g;
    ref_color.b = texture2D(s_b_lut_texture, vec2(src_color.b, 0.5)).b;

    vec3 res_color = clamp(src_color.rgb + (ref_color.rgb - src_color.rgb) * u_alpha, 0.0, 1.0);
    gl_FragColor = vec4(res_color.rgb, src_color.a);
}