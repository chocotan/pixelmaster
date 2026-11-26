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

void main()
{
	vec4 res_color;
    res_color  = texture2D(s_texture, v_texcoord + vec2(-u_coord_offset.x, -u_coord_offset.y));
    res_color += texture2D(s_texture, v_texcoord + vec2( u_coord_offset.x, -u_coord_offset.y));
    res_color += texture2D(s_texture, v_texcoord + vec2(-u_coord_offset.x,  u_coord_offset.y));
    res_color += texture2D(s_texture, v_texcoord + vec2( u_coord_offset.x,  u_coord_offset.y));
    gl_FragColor = (0.25 * res_color);
}