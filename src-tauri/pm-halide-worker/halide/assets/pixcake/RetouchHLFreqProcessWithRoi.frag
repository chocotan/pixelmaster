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

uniform sampler2D s_src_texture;
uniform sampler2D s_roi_facemask_texture;
uniform sampler2D s_roi_skinmask_texture;
uniform sampler2D s_roi_gauss_texture;
uniform sampler2D s_roi_median_texture;
uniform sampler2D s_adjust_lut_texture;

varying highp vec2 v_texcoordOut;
varying highp vec2 v_roi_texcoordOut;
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
	lowp vec4 src_rgba = texture2D(s_src_texture, v_texcoordOut);
	lowp vec3 src_color = src_rgba.rgb;
    lowp vec3 res_color = src_color;
    lowp vec3 face_mask = texture2D(s_roi_facemask_texture, v_roi_texcoordOut).rgb;
    if(face_mask.r > 0.001)
	{
        lowp float skinMask = texture2D(s_roi_skinmask_texture, v_roi_texcoordOut).r;
        lowp vec3 base_color = texture2D(s_roi_median_texture, v_roi_texcoordOut).rgb;
        lowp vec3 new_base_color = texture2D(s_roi_gauss_texture, v_roi_texcoordOut).rgb;
        lowp vec3 high_color = src_color - base_color;

        lowp vec3 res_high_color = high_color;
        lowp vec3 ref_color = src_color;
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
                res_high_color = mix(high_color, spotless_high_color, u_spotless_degree * face_mask.g);

                float mix_alpha = u_spotless_low_freq_alpha + 0.2;
                mix_alpha = min(mix_alpha, 1.0);
                lowp vec3 res_base_color = mix(base_color, new_base_color, mix_alpha * u_spotless_degree * face_mask.g);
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
        vec3 diff_color = clamp((ref_color - src_color), u_diff_min_range, u_diff_max_range);
        ref_color = src_color + diff_color;
        float weight = skinMask * face_mask.r;
        res_color = mix(src_color, ref_color, weight);
    }
    gl_FragColor = vec4(res_color, src_rgba.a);
}
