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
uniform sampler2D s_white_area_lut_texture;
uniform sampler2D s_pupil_mask_texture;
uniform sampler2D s_pupil_highlight_mask_texture;
uniform sampler2D s_pupil_other_lut_texture;
uniform sampler2D s_pupil_highlight_lut_texture;
uniform sampler2D s_extra_mask_texture;
uniform sampler2D s_pupil_sat_lut_texture;

#ifdef HIGHLIGHT_SCREEN
uniform sampler2D s_pupil_highlight_screen_texture;
#endif

varying highp vec2 v_texcoordOut;
varying highp vec2 v_mask_texcoordOut;
varying vec2 v_extra_mask_texcoordOut;

uniform highp float u_alpha;
uniform highp float u_white_area_alpha;
uniform highp float u_pupil_other_alpha;
uniform highp float u_pupil_highlight_alpha;
uniform highp float u_pupil_sat_alpha;

uniform float u_pupil_other_sharp_alpha;
uniform float u_sharp_threshold;
uniform float u_sharp_factor;
uniform float u_sharp_width_offset;
uniform float u_sharp_height_offset;

highp vec3 Lut3D(highp vec3 textureColor, sampler2D s_LutTex)
{
    highp float blueColor = textureColor.b * 63.0;
    highp vec2 quad1;
    quad1.y = floor(floor(blueColor) / 8.0);
    quad1.x = floor(blueColor) - (quad1.y * 8.0);
    highp vec2 quad2;
    quad2.y = floor(ceil(blueColor) / 8.0);
    quad2.x = ceil(blueColor) - (quad2.y * 8.0);
    highp vec2 texPos1;
    texPos1.x = (quad1.x * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.r);
    texPos1.y = (quad1.y * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.g);
    highp vec2 texPos2;
    texPos2.x = (quad2.x * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.r);
    texPos2.y = (quad2.y * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.g);
    highp vec3 newColor1 = clamp(texture2D(s_LutTex, texPos1).rgb,0.0,1.0);
    highp vec3 newColor2 = clamp(texture2D(s_LutTex, texPos2).rgb,0.0,1.0);
    highp vec3 newColor = clamp(mix(newColor1, newColor2, fract(blueColor)),0.0,1.0);
    return newColor;
}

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
    // Use highp throughout to avoid Mali-G77 corruption across the extra-mask branch.
    highp vec4 src_color_alpha = texture2D(s_src_texture, v_texcoordOut);
    highp vec3 src_color = src_color_alpha.rgb;
    highp vec3 res_color = src_color;
    highp vec3 mask_color = texture2D(s_mask_texture, v_mask_texcoordOut).rgb;
    if (mask_color.r > 0.0500)
    {
        float extra_mask_weight = GetExtraMaskWeight();
        if (extra_mask_weight > 0.0)
        {
            highp vec3 pupil_mask_color = texture2D(s_pupil_mask_texture, v_mask_texcoordOut).rgb;
//            float gray = dot(src_color.rgb, vec3(0.298912, 0.586611, 0.114478));
            vec3 white_area_res_color = src_color.rgb;
            if (u_white_area_alpha > 0.0)
            {
                highp vec3 eye_lut_color = src_color.rgb;
                eye_lut_color.r = texture2D(s_white_area_lut_texture, vec2(src_color.r, 0.5)).r;
                eye_lut_color.g = texture2D(s_white_area_lut_texture, vec2(src_color.g, 0.5)).g;
                eye_lut_color.b = texture2D(s_white_area_lut_texture, vec2(src_color.b, 0.5)).b;

                white_area_res_color = mix(src_color, eye_lut_color, u_white_area_alpha);
            }

            vec3 pupil_res_color = src_color;
            if (pupil_mask_color.r > 0.0 && (u_pupil_other_alpha > 0.0 || u_pupil_highlight_alpha > 0.0))
            {
                vec3 pupil_other_color = src_color;
                vec3 pupil_highlight_color = src_color;
                if (u_pupil_other_alpha > 0.0)
                {
                    pupil_other_color.r = texture2D(s_pupil_other_lut_texture, vec2(src_color.r, 0.5)).r;
                    pupil_other_color.g = texture2D(s_pupil_other_lut_texture, vec2(src_color.g, 0.5)).g;
                    pupil_other_color.b = texture2D(s_pupil_other_lut_texture, vec2(src_color.b, 0.5)).b;

                    if (u_pupil_other_sharp_alpha > 0.0)
                    {
                        vec3 blur_color = 0.25 * src_color;
                        blur_color += 0.1250 * texture2D(s_src_texture, v_texcoordOut + vec2(-u_sharp_width_offset, 0.0)).rgb;
                        blur_color += 0.1250 * texture2D(s_src_texture, v_texcoordOut + vec2(u_sharp_width_offset, 0.0)).rgb;
                        blur_color += 0.1250 * texture2D(s_src_texture, v_texcoordOut + vec2(0.0, -u_sharp_height_offset)).rgb;
                        blur_color += 0.1250 * texture2D(s_src_texture, v_texcoordOut + vec2(0.0, u_sharp_height_offset)).rgb;
                        blur_color += 0.0625 * texture2D(s_src_texture, v_texcoordOut + vec2(u_sharp_width_offset, u_sharp_height_offset)).rgb;
                        blur_color += 0.0625 * texture2D(s_src_texture, v_texcoordOut + vec2(-u_sharp_width_offset, -u_sharp_height_offset)).rgb;
                        blur_color += 0.0625 * texture2D(s_src_texture, v_texcoordOut + vec2(-u_sharp_width_offset, u_sharp_height_offset)).rgb;
                        blur_color += 0.0625 * texture2D(s_src_texture, v_texcoordOut + vec2(u_sharp_width_offset, -u_sharp_height_offset)).rgb;

                        vec3 diff_color = (src_color - blur_color.rgb);
                        vec3 neg_diff = max((-diff_color - u_sharp_threshold), 0.0);
                        vec3 pos_diff = max((diff_color - u_sharp_threshold), 0.0);
                        diff_color = pos_diff - neg_diff;

                        vec3 sharpness_color = clamp(pupil_other_color.rgb + u_sharp_factor * diff_color, 0.0, 1.0);
                        pupil_other_color = mix(pupil_other_color.rgb, sharpness_color.rgb, u_pupil_other_sharp_alpha);
                    }

                    pupil_other_color = mix(src_color, pupil_other_color, u_pupil_other_alpha);
                }

                float pupil_highlight_mask_val = texture2D(s_pupil_highlight_mask_texture, v_mask_texcoordOut).r;
#ifdef HIGHLIGHT_SCREEN
                float pupil_highlight_screen_val = texture2D(s_pupil_highlight_screen_texture, v_mask_texcoordOut).r;
                pupil_highlight_mask_val *= pupil_highlight_screen_val;
#else
                if (pupil_mask_color.r < 0.5)
                {
                    pupil_highlight_mask_val = 0.0;
                }
#endif
                if (pupil_highlight_mask_val > 0.0 && u_pupil_highlight_alpha > 0.0)
                {
                    pupil_highlight_color.r = texture2D(s_pupil_highlight_lut_texture, vec2(src_color.r, 0.5)).r;
                    pupil_highlight_color.g = texture2D(s_pupil_highlight_lut_texture, vec2(src_color.g, 0.5)).g;
                    pupil_highlight_color.b = texture2D(s_pupil_highlight_lut_texture, vec2(src_color.b, 0.5)).b;

                    pupil_highlight_color = mix(src_color, pupil_highlight_color, u_pupil_highlight_alpha);
                    pupil_highlight_color = clamp(pupil_highlight_color, 0.0, 1.0);
                }
                pupil_res_color = mix(pupil_other_color, pupil_highlight_color, pupil_highlight_mask_val);

                if (u_pupil_sat_alpha > 0.0)
                {
                    vec3 lut_color = Lut3D(pupil_res_color.rgb, s_pupil_sat_lut_texture);
                    pupil_res_color = mix(pupil_res_color.rgb, lut_color.rgb, u_pupil_sat_alpha);
                }
            }
            res_color = mix(white_area_res_color, pupil_res_color, pupil_mask_color.r);
            res_color = mix(src_color, res_color, u_alpha * extra_mask_weight * mask_color.g);
        }
    }
    gl_FragColor = vec4(res_color, src_color_alpha.a);
}
