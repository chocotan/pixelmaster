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

varying vec3 v_dst_texcoord;
varying vec2 v_src_texcoord;

uniform sampler2D s_texture;


vec2 color2diff(vec4 color)
{
	vec2 res_diff;
	res_diff.x = (color.r - color.g) * 0.25;
	res_diff.y = (color.b - color.a) * 0.25;

	return res_diff;
}

vec4 diff2color(vec2 diff)
{
	vec4 res_color;
	res_color.r = max(0.0, diff.x);
	res_color.g = max(0.0, -diff.x);

	res_color.b = max(0.0, diff.y);
	res_color.a = max(0.0, -diff.y);

	res_color = res_color * 4.0;
	return res_color;
}

void main()
{
	vec4 offset = texture2D(s_texture, v_src_texcoord);
	vec2 org_diff = color2diff(offset);

	vec2 res_diff = org_diff.xy + (v_src_texcoord.xy - v_dst_texcoord.xy);
	gl_FragColor = diff2color(res_diff);
}
