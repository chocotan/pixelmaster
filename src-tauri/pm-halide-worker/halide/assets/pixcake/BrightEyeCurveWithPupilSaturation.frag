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
uniform sampler2D s_pupil_mask_texture;

varying highp vec2 v_texcoordOut;
varying highp vec2 v_mask_texcoordOut;

uniform highp float u_alpha;

uniform float u_sharp_alpha;
uniform float u_sharp_threshold;
uniform float u_sharp_factor;
uniform float u_sharp_width_offset;
uniform float u_sharp_height_offset;
uniform float u_saturation_factor;

vec3 rgb2hsv(vec3 c) {
    vec4 K = vec4(0.0, -1.0/3.0, 2.0/3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz),
                 vec4(c.gb, K.xy),
                 step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r),
                 vec4(c.r, p.yzx),
                 step(p.x, c.r));

    float d = q.x - min(q.w, q.y);
    float e = 1.0e-10;
    return vec3(
            abs(q.z + (q.w - q.y) / (6.0 * d + e)), // Hue
            d / (q.x + e),                           // Saturation
            q.x                                      // Value
    );
}

vec3 hsv2rgb(vec3 c) {
    vec3 rgb = clamp(
            abs(mod(c.x * 6.0 + vec3(0.0, 4.0, 2.0),
                    6.0) - 3.0) - 1.0,
            0.0,
            1.0);
    return c.z * mix(vec3(1.0), rgb, c.y);
}

vec3 adjustSaturationHSV(vec3 color, float sat) {
    vec3 hsv = rgb2hsv(color);
    hsv.y *= sat;          // 调节饱和度
    hsv.y = clamp(hsv.y, 0.0, 1.0);
    return hsv2rgb(hsv);
}

void main()
{
    highp vec4 src_color_alpha = texture2D(s_src_texture, v_texcoordOut);
    highp vec3 src_color = src_color_alpha.rgb;
    highp vec3 res_color = src_color;
    highp vec3 mask_color = texture2D(s_mask_texture, v_mask_texcoordOut).rgb;
    highp vec3 pupil_mask_color = texture2D(s_pupil_mask_texture, v_mask_texcoordOut).rgb;

    if(mask_color.r > 0.0500)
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

            float weight = u_sharp_alpha * mask_color.r;

            vec3 sharpness_color = clamp(res_color.rgb + u_sharp_factor * diff_color, 0.0, 1.0);
            res_color = mix(res_color.rgb, sharpness_color.rgb, weight);
        }
        res_color = mix(src_color, res_color, u_alpha * mask_color.r);
        res_color = adjustSaturationHSV(res_color,u_saturation_factor);
        res_color = mix(src_color,res_color,mask_color.r * pupil_mask_color.r);
    }
    gl_FragColor = vec4(res_color, src_color_alpha.a);

}
