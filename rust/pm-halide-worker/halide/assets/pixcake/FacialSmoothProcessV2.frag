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
varying vec2 v_texcoord_out;
#endif
uniform sampler2D s_roi_skinmask_texture;
uniform sampler2D s_roi_mask_texture;
uniform sampler2D s_roi_new_baselayer_texture;
uniform sampler2D s_roi_baselayer_texture;

varying vec2 v_roi_texcoord_out;

uniform lowp float u_legal_alpha;
uniform lowp float u_dark_circle_alpha;

uniform float u_diff_maxthreshold;
uniform float u_diff_minthreshold;

uniform float u_diff_factor;
uniform float u_diff_factor2;
uniform float u_color_thresh_factor;
uniform float u_mix_alpha;

uniform float u_high_freq_maxthreshold;
uniform float u_high_freq_minthreshold;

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
    src_color = texture2D(s_src_texture, v_texcoord_out);
#endif

    vec3 res_color = src_color.rgb;
    vec3 mask_color = texture2D(s_roi_mask_texture, v_roi_texcoord_out).rgb;
    float alpha = max(max(u_dark_circle_alpha * mask_color.r, u_legal_alpha * mask_color.b), 0.0);
    alpha = alpha * texture2D(s_roi_skinmask_texture, v_roi_texcoord_out).r;
    if (alpha > 0.0)
    {
        lowp vec3 base_color = texture2D(s_roi_baselayer_texture, v_roi_texcoord_out).rgb;
        lowp vec3 res_base_color = texture2D(s_roi_new_baselayer_texture, v_roi_texcoord_out).rgb;
        lowp vec3 high_color = src_color.rgb - base_color;

        vec3 diff_color = (res_base_color - base_color) * u_diff_factor + res_base_color * u_diff_factor2;
        diff_color = clamp(diff_color, u_diff_minthreshold, u_diff_maxthreshold);

        vec3 ref_color_threshold = mix(res_base_color * u_color_thresh_factor, res_base_color, u_mix_alpha);
        vec3 color_max_threshold = max(ref_color_threshold, src_color.rgb - high_color);

        vec3 ref_color = src_color.rgb + diff_color - high_color;
        ref_color = clamp(ref_color, vec3(0.0), color_max_threshold);
        ref_color += high_color;
        res_color = mix(src_color.rgb, ref_color, alpha);

        high_color = clamp(res_color - src_color.rgb, u_high_freq_minthreshold, u_high_freq_maxthreshold);
        res_color = src_color.rgb + high_color;
    }
    gl_FragColor = vec4(res_color, src_color.a);
}
