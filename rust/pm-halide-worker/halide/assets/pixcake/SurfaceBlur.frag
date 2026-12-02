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
    highp vec3 sum_color = center_color;
    highp vec3 norm = vec3(1.0);

    mediump vec3 diff_color = vec3(0.0);
    highp vec3 cur_color = vec3(0.0);

    cur_color = texture2D(s_texture, v_textureShift_1.xy).rgb;
    diff_color = max(vec3(0.0), 1.0 - abs(center_color - cur_color) * u_threshold);
    sum_color += diff_color * cur_color;
    norm += diff_color;

    cur_color = texture2D(s_texture, v_textureShift_1.zw).rgb;
    diff_color = max(vec3(0.0), 1.0 - abs(center_color - cur_color) * u_threshold);
    sum_color += diff_color * cur_color;
    norm += diff_color;

    cur_color = texture2D(s_texture, v_textureShift_2.xy).rgb;
    diff_color = max(vec3(0.0), 1.0 - abs(center_color - cur_color) * u_threshold);
    sum_color += diff_color * cur_color;
    norm += diff_color;

    cur_color = texture2D(s_texture, v_textureShift_2.zw).rgb;
    diff_color = max(vec3(0.0), 1.0 - abs(center_color - cur_color) * u_threshold);
    sum_color += diff_color * cur_color;
    norm += diff_color;

    cur_color = texture2D(s_texture, v_textureShift_3.xy).rgb;
    diff_color = max(vec3(0.0), 1.0 - abs(center_color - cur_color) * u_threshold);
    sum_color += diff_color * cur_color;
    norm += diff_color;

    cur_color = texture2D(s_texture, v_textureShift_3.zw).rgb;
    diff_color = max(vec3(0.0), 1.0 - abs(center_color - cur_color) * u_threshold);
    sum_color += diff_color * cur_color;
    norm += diff_color;

    cur_color = texture2D(s_texture, v_textureShift_4.xy).rgb;
    diff_color = max(vec3(0.0), 1.0 - abs(center_color - cur_color) * u_threshold);
    sum_color += diff_color * cur_color;
    norm += diff_color;

    cur_color = texture2D(s_texture, v_textureShift_4.zw).rgb;
    diff_color = max(vec3(0.0), 1.0 - abs(center_color - cur_color) * u_threshold);
    sum_color += diff_color * cur_color;
    norm += diff_color;

    vec3 res_color = sum_color / norm;
    /// 保留原图 alpha
    gl_FragColor = vec4(res_color, center_rgba.a);
}

