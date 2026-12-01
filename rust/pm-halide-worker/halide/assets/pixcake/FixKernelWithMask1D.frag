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

varying highp vec4 v_blurCoordinates[9];
uniform float u_weight_list[9];

void main()
{
    mediump float cur_weight = texture2D(s_mask_texture, v_blurCoordinates[4].zw).r;
    highp float weight = cur_weight * u_weight_list[4];

    mediump vec3 cur_color = texture2D(s_texture, v_blurCoordinates[4].xy).rgb;
    mediump vec3 sum_color = cur_color * weight;
    highp float sum_weight = weight;

    weight = texture2D(s_mask_texture, v_blurCoordinates[0].zw).r * u_weight_list[0];
    sum_color += texture2D(s_texture, v_blurCoordinates[0].xy).rgb * weight;
    sum_weight += weight;

    weight = texture2D(s_mask_texture, v_blurCoordinates[1].zw).r * u_weight_list[1];
    sum_color += texture2D(s_texture, v_blurCoordinates[1].xy).rgb * weight;
    sum_weight += weight;

    weight = texture2D(s_mask_texture, v_blurCoordinates[2].zw).r * u_weight_list[2];
    sum_color += texture2D(s_texture, v_blurCoordinates[2].xy).rgb * weight;
    sum_weight += weight;

    weight = texture2D(s_mask_texture, v_blurCoordinates[3].zw).r * u_weight_list[3];
    sum_color += texture2D(s_texture, v_blurCoordinates[3].xy).rgb * weight;
    sum_weight += weight;

    weight = texture2D(s_mask_texture, v_blurCoordinates[5].zw).r * u_weight_list[5];
    sum_color += texture2D(s_texture, v_blurCoordinates[5].xy).rgb * weight;
    sum_weight += weight;

    weight = texture2D(s_mask_texture, v_blurCoordinates[6].zw).r * u_weight_list[6];
    sum_color += texture2D(s_texture, v_blurCoordinates[6].xy).rgb * weight;
    sum_weight += weight;

    weight = texture2D(s_mask_texture, v_blurCoordinates[7].zw).r * u_weight_list[7];
    sum_color += texture2D(s_texture, v_blurCoordinates[7].xy).rgb * weight;
    sum_weight += weight;

    weight = texture2D(s_mask_texture, v_blurCoordinates[8].zw).r * u_weight_list[8];
    sum_color += texture2D(s_texture, v_blurCoordinates[8].xy).rgb * weight;
    sum_weight += weight;

    sum_weight += 0.00001;

    mediump vec3 ref_color = clamp(sum_color / sum_weight, 0.0, 1.0);

    gl_FragColor = vec4(mix(cur_color, ref_color, cur_weight), 1.0);

}