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

varying vec2 v_texcoordOut;
uniform sampler2D s_texture;

varying highp vec4 v_textureShift_1;
varying highp vec4 v_textureShift_2;
varying highp vec4 v_textureShift_3;
varying highp vec4 v_textureShift_4;

uniform highp float u_threshold;

void main()
{
    highp vec4 center_rgba = texture2D(s_texture, v_texcoordOut);
    highp vec3 center_color = center_rgba.rgb;

    vec3 sum_color = center_color.rgb;
    float totalWeight = 1.0;

    vec3 cur_color = texture2D(s_texture, v_textureShift_1.xy).rgb;
    float difference = distance(cur_color, center_color);
    float weight = 1.0 - smoothstep(0.0, u_threshold, difference);
    sum_color += cur_color * weight;
    totalWeight += weight;

    cur_color = texture2D(s_texture, v_textureShift_1.zw).rgb;
    difference = distance(cur_color, center_color);
    weight = 1.0 - smoothstep(0.0, u_threshold, difference);
    sum_color += cur_color * weight;
    totalWeight += weight;

    cur_color = texture2D(s_texture, v_textureShift_2.xy).rgb;
    difference = distance(cur_color, center_color);
    weight = 1.0 - smoothstep(0.0, u_threshold, difference);
    sum_color += cur_color * weight;
    totalWeight += weight;

    cur_color = texture2D(s_texture, v_textureShift_2.zw).rgb;
    difference = distance(cur_color, center_color);
    weight = 1.0 - smoothstep(0.0, u_threshold, difference);
    sum_color += cur_color * weight;
    totalWeight += weight;

    cur_color = texture2D(s_texture, v_textureShift_3.xy).rgb;
    difference = distance(cur_color, center_color);
    weight = 1.0 - smoothstep(0.0, u_threshold, difference);
    sum_color += cur_color * weight;
    totalWeight += weight;

    cur_color = texture2D(s_texture, v_textureShift_3.zw).rgb;
    difference = distance(cur_color, center_color);
    weight = 1.0 - smoothstep(0.0, u_threshold, difference);
    sum_color += cur_color * weight;
    totalWeight += weight;

    cur_color = texture2D(s_texture, v_textureShift_4.xy).rgb;
    difference = distance(cur_color, center_color);
    weight = 1.0 - smoothstep(0.0, u_threshold, difference);
    sum_color += cur_color * weight;
    totalWeight += weight;

    cur_color = texture2D(s_texture, v_textureShift_4.zw).rgb;
    difference = distance(cur_color, center_color);
    weight = 1.0 - smoothstep(0.0, u_threshold, difference);
    sum_color += cur_color * weight;
    totalWeight += weight;

    vec3 res_color = sum_color / totalWeight;
    /// 保留原图 alpha
    gl_FragColor = vec4(res_color, center_rgba.a);
}

