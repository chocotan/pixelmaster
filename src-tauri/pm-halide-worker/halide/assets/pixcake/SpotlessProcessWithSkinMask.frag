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

uniform sampler2D s_blur_texture;
uniform sampler2D s_facemask_texture;
uniform sampler2D s_skinmask_texture;

varying vec2 v_texcoordOut;

uniform float u_dist_factor;
uniform float u_dist_threshold;
uniform float u_degree;

uniform float u_dark_diff_min_threshold;
uniform float u_dark_diff_max_threshold;
uniform float u_white_diff_factor;

void main()
{
    mediump vec4 src_color;
#ifdef FRAMEBUFFER_FETCH
#if defined(FRAMEBUFFER_FETCH_ADRENO)
    src_color = gl_LastFragData[0];
#elif defined(FRAMEBUFFER_FETCH_MALI)
    src_color = gl_LastFragColorARM;
#endif

#else
    src_color = texture2D(s_texture, v_texcoordOut);
#endif
    vec3 res_color = src_color.rgb;

    float face_mask = texture2D(s_facemask_texture, v_texcoordOut).r;
    if (face_mask > 0.0)
    {
        float skin_mask_value = texture2D(s_skinmask_texture, v_texcoordOut).r;
        float factor = face_mask * skin_mask_value * u_degree;
        factor = min(1.0, max(0.0, factor));

        if (factor > 0.0)
        {
            lowp vec4 blur_color = texture2D(s_blur_texture, v_texcoordOut);
            lowp float dist_val = distance(vec3(0.0, 0.0, 0.0), max(blur_color.rgb - src_color.rgb, 0.0)) * u_dist_factor;

            if (dist_val > u_dist_threshold)
            {
                vec3 diff_color = clamp((blur_color.rgb - src_color.rgb), u_dark_diff_min_threshold, u_dark_diff_max_threshold);
                diff_color = min(src_color.rgb + diff_color.rgb, 1.0);
                res_color = mix(src_color.rgb, diff_color, factor);
            }
            else
            {
                lowp float inv_dist_val = distance(vec3(0.0, 0.0, 0.0), max(src_color.rgb - blur_color.rgb, 0.0)) * u_dist_factor;
                if (inv_dist_val > u_dist_threshold)
                {
                    vec3 diff_color = src_color.rgb - blur_color.rgb;
                    vec3 ref_color = blur_color.rgb + diff_color * u_white_diff_factor;
                    res_color = mix(src_color.rgb, ref_color, factor);
                }
            }
        }
    }
    gl_FragColor = vec4(res_color.rgb, src_color.a);
}
