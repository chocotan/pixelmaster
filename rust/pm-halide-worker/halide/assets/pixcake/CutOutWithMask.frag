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

varying vec2 v_mask_texcoord_out;
uniform sampler2D s_mask_texture;


void main(void)
{
    vec4 src_color;
#ifdef FRAMEBUFFER_FETCH

#if defined(FRAMEBUFFER_FETCH_ADRENO)
    src_color = gl_LastFragData[0];
#elif defined(FRAMEBUFFER_FETCH_MALI)
    src_color = gl_LastFragColorARM;
#endif

#else
    src_color = texture2D(s_src_texture, v_src_texcoord_out);
#endif
    vec4 mask_color = texture2D(s_mask_texture, v_mask_texcoord_out);

    src_color = vec4(src_color.rgb,min(src_color.a,1.0-mask_color.g));

    gl_FragColor =  src_color;
}