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

uniform sampler2D s_texture;
uniform sampler2D s_mask_texture;
varying vec2 v_ref_coordinates[9];
uniform float u_weight[9];
uniform float u_color_dist_factor;

uniform float u_min_weight_threshold;
uniform float u_max_weight_threshold;
uniform float u_weight_expand_factor;

void main()
{
    mediump vec4 src_color = texture2D(s_texture, v_ref_coordinates[4]);
    lowp float mask = texture2D(s_mask_texture, v_ref_coordinates[4]).r;
    if (mask < 0.0005) 
    {
        gl_FragColor = src_color;
    }
    else
    {
        mediump float sum_weight;
        mediump vec4 sum_color;
        mediump vec4 ref_color;
        mediump float color_dist;
        mediump float ref_color_weight;
        
        sum_weight = u_weight[4] * mask;
        sum_color = src_color * u_weight[4];

        ref_color = texture2D(s_texture, v_ref_coordinates[0]);
        mask = texture2D(s_mask_texture, v_ref_coordinates[0]).r;
        color_dist = min(distance(src_color, ref_color) * u_color_dist_factor, 1.0);
        ref_color_weight = u_weight[0] * (1.0 - color_dist) * mask;
        sum_weight += ref_color_weight;
        sum_color += ref_color * ref_color_weight;

        ref_color = texture2D(s_texture, v_ref_coordinates[1]);
        mask = texture2D(s_mask_texture, v_ref_coordinates[1]).r;
        color_dist = min(distance(src_color, ref_color) * u_color_dist_factor, 1.0);
        ref_color_weight = u_weight[1] * (1.0 - color_dist) * mask;
        sum_weight += ref_color_weight;
        sum_color += ref_color * ref_color_weight;

        ref_color = texture2D(s_texture, v_ref_coordinates[2]);
        mask = texture2D(s_mask_texture, v_ref_coordinates[2]).r;
        color_dist = min(distance(src_color, ref_color) * u_color_dist_factor, 1.0);
        ref_color_weight = u_weight[2] * (1.0 - color_dist) * mask;
        sum_weight += ref_color_weight;
        sum_color += ref_color * ref_color_weight;

        ref_color = texture2D(s_texture, v_ref_coordinates[3]);
        mask = texture2D(s_mask_texture, v_ref_coordinates[3]).r;
        color_dist = min(distance(src_color, ref_color) * u_color_dist_factor, 1.0);
        ref_color_weight = u_weight[3] * (1.0 - color_dist) * mask;
        sum_weight += ref_color_weight;
        sum_color += ref_color * ref_color_weight;

        ref_color = texture2D(s_texture, v_ref_coordinates[5]);
        mask = texture2D(s_mask_texture, v_ref_coordinates[5]).r;
        color_dist = min(distance(src_color, ref_color) * u_color_dist_factor, 1.0);
        ref_color_weight = u_weight[5] * (1.0 - color_dist) * mask;
        sum_weight += ref_color_weight;
        sum_color += ref_color * ref_color_weight;

        ref_color = texture2D(s_texture, v_ref_coordinates[6]);
        mask = texture2D(s_mask_texture, v_ref_coordinates[6]).r;
        color_dist = min(distance(src_color, ref_color) * u_color_dist_factor, 1.0);
        ref_color_weight = u_weight[6] * (1.0 - color_dist) * mask;
        sum_weight += ref_color_weight;
        sum_color += ref_color * ref_color_weight;

        ref_color = texture2D(s_texture, v_ref_coordinates[7]);
        mask = texture2D(s_mask_texture, v_ref_coordinates[7]).r;
        color_dist = min(distance(src_color, ref_color) * u_color_dist_factor, 1.0);
        ref_color_weight = u_weight[7] * (1.0 - color_dist) * mask;
        sum_weight += ref_color_weight;
        sum_color += ref_color * ref_color_weight;

        ref_color = texture2D(s_texture, v_ref_coordinates[8]);
        mask = texture2D(s_mask_texture, v_ref_coordinates[8]).r;
        color_dist = min(distance(src_color, ref_color) * u_color_dist_factor, 1.0);
        ref_color_weight = u_weight[8] * (1.0 - color_dist) * mask;
        sum_weight += ref_color_weight;
        sum_color += ref_color * ref_color_weight;

        float ref_weight = clamp(sum_weight, u_min_weight_threshold, u_max_weight_threshold);
        float mix_alpha = (ref_weight - u_min_weight_threshold) * u_weight_expand_factor;
        gl_FragColor = mix(src_color, sum_color / sum_weight, mix_alpha);
    }
}
