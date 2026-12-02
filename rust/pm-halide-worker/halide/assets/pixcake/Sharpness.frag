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
uniform sampler2D s_texture;
#endif

varying vec2 v_texcoord;
uniform sampler2D s_base_texture;
uniform sampler2D s_blur_texture;

uniform float u_alpha;

uniform float u_threshold;
uniform float u_factor;
void main()
{
#ifdef FRAMEBUFFER_FETCH

#if defined(FRAMEBUFFER_FETCH_ADRENO)
    vec4 src_color = gl_LastFragData[0];
#elif defined(FRAMEBUFFER_FETCH_MALI)
    vec4 src_color = gl_LastFragColorARM;
#endif

#else
    vec4 src_color = texture2D(s_texture, v_texcoord);
#endif

    vec4 base_color = texture2D(s_base_texture, v_texcoord);
    vec4 blur_color = texture2D(s_blur_texture, v_texcoord);

    vec3 diff_color = (base_color.rgb - blur_color.rgb);
    vec3 neg_diff = max((-diff_color - u_threshold), 0.0);
    vec3 pos_diff = max((diff_color - u_threshold), 0.0);
    diff_color = pos_diff - neg_diff;

    vec3 res_color = clamp(src_color.rgb + u_factor * diff_color, 0.0, 1.0);
    res_color = mix(src_color.rgb, res_color.rgb, u_alpha);
    gl_FragColor = vec4(res_color, src_color.a);

}
