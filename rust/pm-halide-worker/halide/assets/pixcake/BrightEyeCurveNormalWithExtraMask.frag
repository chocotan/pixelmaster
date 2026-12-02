#ifdef GL_ES//for discriminate GLES & GL
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
#else
#define highp
#define mediump
#endif

uniform sampler2D s_src_texture;
uniform sampler2D s_mask_texture;
uniform sampler2D s_lut_texture;
uniform sampler2D s_extra_mask_texture;

varying highp vec2 v_texcoordOut;
varying highp vec2 v_mask_texcoordOut;
varying vec2 v_extra_mask_texcoordOut;

uniform highp float u_alpha;

uniform float u_sharp_alpha;
uniform float u_sharp_threshold;
uniform float u_sharp_factor;
uniform float u_sharp_width_offset;
uniform float u_sharp_height_offset;

float GetExtraMaskWeight()
{
    vec4 mask_color = texture2D(s_extra_mask_texture, v_extra_mask_texcoordOut);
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
    highp vec4 src_color_alpha = texture2D(s_src_texture, v_texcoordOut);
    highp vec3 src_color = src_color_alpha.rgb;
    highp vec3 res_color = src_color;
    highp vec3 mask_color = texture2D(s_mask_texture, v_mask_texcoordOut).rgb;

    if(mask_color.r > 0.0500)
    {
        float extra_mask_weight = GetExtraMaskWeight();
        if (extra_mask_weight > 0.0)
        {
            highp vec3 lut_color;
            lut_color.r = texture2D(s_lut_texture, vec2(src_color.r, 0.5)).r;
            lut_color.g = texture2D(s_lut_texture, vec2(src_color.g, 0.5)).g;
            lut_color.b = texture2D(s_lut_texture, vec2(src_color.b, 0.5)).b;

            float gray = dot(src_color.rgb, vec3(0.298912, 0.586611, 0.114478));
            res_color = mix(src_color, lut_color, gray);

            if (u_sharp_alpha > 0.0)
            {
                vec3 blur_color = 0.25 * src_color.rgb;
                blur_color += 0.1250 * texture2D(s_src_texture, v_texcoordOut + vec2(-u_sharp_width_offset, 0.0)).rgb;
                blur_color += 0.1250 * texture2D(s_src_texture, v_texcoordOut + vec2(u_sharp_width_offset, 0.0)).rgb;
                blur_color += 0.1250 * texture2D(s_src_texture, v_texcoordOut + vec2(0.0, -u_sharp_height_offset)).rgb;
                blur_color += 0.1250 * texture2D(s_src_texture, v_texcoordOut + vec2(0.0, u_sharp_height_offset)).rgb;
                blur_color += 0.0625 * texture2D(s_src_texture, v_texcoordOut + vec2(u_sharp_width_offset, u_sharp_height_offset)).rgb;
                blur_color += 0.0625 * texture2D(s_src_texture, v_texcoordOut + vec2(-u_sharp_width_offset, -u_sharp_height_offset)).rgb;
                blur_color += 0.0625 * texture2D(s_src_texture, v_texcoordOut + vec2(-u_sharp_width_offset, u_sharp_height_offset)).rgb;
                blur_color += 0.0625 * texture2D(s_src_texture, v_texcoordOut + vec2(u_sharp_width_offset, -u_sharp_height_offset)).rgb;

                vec3 diff_color = (src_color.rgb - blur_color.rgb);
                vec3 neg_diff = max((-diff_color - u_sharp_threshold), 0.0);
                vec3 pos_diff = max((diff_color - u_sharp_threshold), 0.0);
                diff_color = pos_diff - neg_diff;

                float weight = u_sharp_alpha * extra_mask_weight * mask_color.r;

                vec3 sharpness_color = clamp(res_color.rgb + u_sharp_factor * diff_color, 0.0, 1.0);
                res_color = mix(res_color.rgb, sharpness_color.rgb, weight);
            }
            res_color = mix(src_color, res_color, u_alpha * extra_mask_weight * mask_color.r);
        }
    }
    gl_FragColor = vec4(res_color, src_color_alpha.a);

}
