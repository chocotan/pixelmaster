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
#endif

uniform sampler2D s_gauss_texture;
uniform sampler2D s_median_texture;
uniform sampler2D s_skinmask_texture;
uniform sampler2D s_adjust_lut_texture;

varying highp vec2 v_texcoord;
uniform lowp float u_spotless_degree;
uniform lowp float u_retouch_degree;

uniform lowp float u_spotless_acne_threshold;
uniform lowp float u_spotless_high_freq_factor;
uniform lowp float u_spotless_low_freq_alpha;

uniform lowp float u_retouch_high_freq_factor;

uniform lowp float u_diff_min_range;
uniform lowp float u_diff_max_range;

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
    src_color = texture2D(s_src_texture, v_texcoord);
#endif
    lowp vec3 res_color = src_color.rgb;

    float skinMask = texture2D(s_skinmask_texture, v_texcoord).r;
    if (skinMask > 0.001)
	{
        lowp vec3 base_color = texture2D(s_median_texture, v_texcoord).rgb;
        lowp vec3 new_base_color = texture2D(s_gauss_texture, v_texcoord).rgb;
        lowp vec3 high_color = src_color.rgb - base_color;

        lowp vec3 res_high_color = high_color;
        lowp vec3 ref_color = src_color.rgb;
        if (u_spotless_degree > 0.0)
        {
            lowp vec3 adjust_high_color = high_color * 0.5 + 0.5;
            adjust_high_color.r = texture2D(s_adjust_lut_texture, vec2(adjust_high_color.r, 0.5)).r;
            adjust_high_color.g = texture2D(s_adjust_lut_texture, vec2(adjust_high_color.r, 0.5)).g;
            adjust_high_color.b = texture2D(s_adjust_lut_texture, vec2(adjust_high_color.r, 0.5)).b;

            adjust_high_color = (adjust_high_color - 0.5) * 2.0;
            float ref_weight = sqrt(adjust_high_color.r * adjust_high_color.r + adjust_high_color.g * adjust_high_color.g + adjust_high_color.b * adjust_high_color.b) * 0.577350259;
            float ref_weight2 = min(src_color.r, min(src_color.g, src_color.b));
            if (ref_weight > u_spotless_acne_threshold || ref_weight2 < 0.01)
            {
                vec3 spotless_high_color = high_color * u_spotless_high_freq_factor;
                res_high_color = mix(high_color, spotless_high_color, u_spotless_degree * skinMask);

                float mix_alpha = u_spotless_low_freq_alpha + 0.2;
                mix_alpha = min(mix_alpha, 1.0);
                lowp vec3 res_base_color = mix(base_color, new_base_color, mix_alpha * u_spotless_degree * skinMask);
                ref_color = res_base_color + res_high_color;
            }
        }

        if (u_retouch_degree > 0.0)
        {
            vec3 var_color = res_high_color * 7.07;
            var_color = min(var_color * var_color, 1.0);

            float p = clamp((min(src_color.r, new_base_color.r - 0.1) - 0.2) * 4.0, 0.0, 1.0);
            float mean_var = (var_color.r + var_color.g + var_color.b) / 3.0;
            const float theta = 0.1;
            float weight_factor = (1.0 - mean_var / (mean_var + theta));
            weight_factor = mix(1.0, weight_factor, 0.9);
            float weight = weight_factor * p * u_retouch_degree;

            ref_color = mix(ref_color.rgb, new_base_color, weight) + res_high_color * u_retouch_high_freq_factor;
        }
        vec3 diff_color = clamp((ref_color - src_color.rgb), u_diff_min_range, u_diff_max_range);
        ref_color = src_color.rgb + diff_color;
        res_color = mix(src_color.rgb, ref_color, skinMask);
    }
    gl_FragColor = vec4(res_color, src_color.a);
}
