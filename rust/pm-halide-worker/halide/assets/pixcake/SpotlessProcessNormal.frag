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

varying vec2 v_texcoordOut;

uniform float u_dist_factor;
uniform float u_dist_threshold;
uniform float u_degree;

uniform float u_dark_diff_min_threshold;
uniform float u_dark_diff_max_threshold;
uniform float u_white_diff_factor;

vec3 rgb2hsv(lowp vec3 c)
{
    lowp vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    highp vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    highp vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    highp float d = q.x - min(q.w, q.y);
    highp float e = 1.0e-10;
    float s = 0.0; //for optimization, set0.0 right result: d / (q.x + e)
    lowp vec3 hsv = vec3(abs(q.z + (q.w - q.y) / (6.0 * d + e)),s , q.x);
    return hsv;
}

float GetSkinValue(lowp vec3 input_color)
{
    vec3 hsv_color = rgb2hsv(input_color.rgb);
    float hue = hsv_color.x;
    float value = hsv_color.z;    //brightness
    float skin_value = 1.0;

    if ((0.18 <= hue && hue <= 0.89) || value <= 0.2)
    {
        skin_value = 0.0;
    }
    else
    {
        if (0.16 < hue && hue < 0.18)
        {
            skin_value = min(skin_value, (0.18 - hue)*50.0);    // 1.0/0.02
        }
        else if (0.89 < hue && hue < 0.91)
        {
            skin_value = min(skin_value, 1.0 - (0.91 - hue)*50.0);  // 1.0/0.02
        }
        else if (0.2 < value && hue < 0.3)
        {
            skin_value = min(skin_value, 1.0 - (0.3 - value)*10.0);  //1.0/0.1
        }
    }
    return skin_value;
}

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
    if(face_mask > 0.0)
    {
        float skin_mask_value = GetSkinValue(src_color.rgb);
        float factor = face_mask * skin_mask_value * u_degree;
        factor = min(1.0, max(0.0, factor));

        if(factor > 0.0)
        {
            lowp vec4 blur_color = texture2D(s_blur_texture, v_texcoordOut);
            lowp float dist_val = distance(vec3(0.0, 0.0, 0.0), max(blur_color.rgb - src_color.rgb, 0.0)) * u_dist_factor;

            if(dist_val > u_dist_threshold)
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