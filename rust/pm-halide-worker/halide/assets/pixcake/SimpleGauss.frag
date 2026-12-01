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

varying vec2 v_texcoord;
uniform sampler2D s_texture;

uniform vec2 u_coord_offset;

uniform float u_cur_weight;
uniform float u_4con_weight;
uniform float u_8con_weight;

void main()
{
    vec4 center = texture2D(s_texture, v_texcoord);
    vec3 res_color = u_cur_weight * center.rgb;
    res_color += u_4con_weight * texture2D(s_texture, v_texcoord + vec2(-u_coord_offset.x, 0.0)).rgb;
    res_color += u_4con_weight * texture2D(s_texture, v_texcoord + vec2(u_coord_offset.x, 0.0)).rgb;
    res_color += u_4con_weight * texture2D(s_texture, v_texcoord + vec2(0.0, -u_coord_offset.y)).rgb;
    res_color += u_4con_weight * texture2D(s_texture, v_texcoord + vec2(0.0, u_coord_offset.y)).rgb;
    res_color += u_8con_weight * texture2D(s_texture, v_texcoord + vec2(u_coord_offset.x, u_coord_offset.y)).rgb;
    res_color += u_8con_weight * texture2D(s_texture, v_texcoord + vec2(-u_coord_offset.x, -u_coord_offset.y)).rgb;
    res_color += u_8con_weight * texture2D(s_texture, v_texcoord + vec2(-u_coord_offset.x, u_coord_offset.y)).rgb;
    res_color += u_8con_weight * texture2D(s_texture, v_texcoord + vec2(u_coord_offset.x, -u_coord_offset.y)).rgb;

    /// 保留原图 alpha，避免对带透明通道的输入把背景"补成"不透明
    gl_FragColor = vec4(res_color.rgb, center.a);

}
