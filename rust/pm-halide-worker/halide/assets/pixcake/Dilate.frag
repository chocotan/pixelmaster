#ifdef GL_ES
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

varying vec2 v_texcoord;
uniform sampler2D s_texture;

uniform lowp float u_hor_step;
uniform lowp float u_ver_step;

void main(void)
{
    vec3 res_color = vec3(0.0, 0.0, 0.0);
    highp vec2 hor_step = vec2(u_hor_step, 0.0);
    highp vec2 ver_step = vec2(0.0, u_ver_step);
    for (int r = -1; r <= 1; r++)
    {
        for (int c = -1; c <= 1; c++)
        {
            lowp vec3 cur_rgb = texture2D(s_texture, v_texcoord + float(c) * hor_step + float(r) * ver_step).rgb;
            res_color.r = max(res_color.r, cur_rgb.r);
            res_color.g = max(res_color.g, cur_rgb.g);
            res_color.b = max(res_color.b, cur_rgb.b);
        }
    }
    /// 保留原图 alpha：形态学只对 RGB 做膨胀
    gl_FragColor = vec4(res_color, texture2D(s_texture, v_texcoord).a);
}