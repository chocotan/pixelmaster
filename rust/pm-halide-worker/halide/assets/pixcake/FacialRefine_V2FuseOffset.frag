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

varying vec2 v_texcoord_out;
varying vec2 v_roi_texcoord_out;
uniform sampler2D s_src_texture;
uniform sampler2D s_roi_texture;
#if defined(USE_SPLIT)
uniform float u_degree2[2];
#else
uniform float u_degree;
#endif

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
	vec4 src_offset = texture2D(s_src_texture, v_texcoord_out);
	vec2 src_diff = color2diff(src_offset);

	vec4 roi_offset = texture2D(s_roi_texture, v_roi_texcoord_out);
	vec2 roi_diff = color2diff(roi_offset);
	
	float factorRes = 0.0;
#if defined(USE_SPLIT)
	float scale_factor1 = u_degree2[0];
	float tmp = step(0.50, v_roi_texcoord_out.x);
	scale_factor1 = tmp * u_degree2[1] + (1.0 - tmp) * u_degree2[0];
	factorRes = scale_factor1;
#else
	float scale_factor2 = u_degree;
	factorRes = scale_factor2;
#endif
	vec2 res_diff = src_diff + roi_diff * factorRes;
	gl_FragColor = diff2color(res_diff);
}