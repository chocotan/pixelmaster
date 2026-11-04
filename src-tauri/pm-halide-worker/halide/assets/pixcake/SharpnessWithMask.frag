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
varying vec2 v_roi_texcoord;
varying vec2 v_mask_texcoord;

uniform sampler2D s_roi_base_texture;
uniform sampler2D s_roi_blur_texture;
uniform sampler2D s_mask_texture;

uniform float u_alpha;

uniform float u_threshold;
uniform float u_factor;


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

    vec3 res_color = src_color.rgb;
    vec4 mask_color = texture2D(s_mask_texture, v_mask_texcoord);
    float mask_val = GetMaskWeight(mask_color);
    float factor = u_alpha * mask_val;
    if (factor > 0.0)
    {
        vec4 base_color = texture2D(s_roi_base_texture, v_roi_texcoord);
        vec4 blur_color = texture2D(s_roi_blur_texture, v_roi_texcoord);

        vec3 diff_color = (base_color.rgb - blur_color.rgb);
        vec3 neg_diff = max((-diff_color - u_threshold), 0.0);
        vec3 pos_diff = max((diff_color - u_threshold), 0.0);
        diff_color = pos_diff - neg_diff;

        vec3 ref_color = clamp(src_color.rgb + u_factor * diff_color, 0.0, 1.0);
        res_color = mix(src_color.rgb, ref_color.rgb, factor);
    }

    gl_FragColor = vec4(res_color, src_color.a);

}
