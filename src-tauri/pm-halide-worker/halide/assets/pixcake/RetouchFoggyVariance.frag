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
uniform sampler2D s_meanblur_texture;

uniform float u_diff_factor;

void main()
{
	vec3 org_color = texture2D(s_texture, v_texcoordOut).rgb; 
	vec3 mean_color = texture2D(s_meanblur_texture, v_texcoordOut).rgb; 
	vec3 diff_color = (org_color - mean_color) * u_diff_factor;
	diff_color = min(diff_color * diff_color, 1.0); 
	gl_FragColor = vec4(diff_color, 1.0); 
}