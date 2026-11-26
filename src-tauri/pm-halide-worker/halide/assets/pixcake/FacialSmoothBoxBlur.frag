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

uniform lowp float u_stepSize1;
uniform lowp float u_stepSize2; 

void main()
{
    lowp float src_alpha = texture2D(s_texture, v_texcoordOut).a;
    highp vec3 sum_color = vec3(0.0);
	lowp float count = 0.0;
	for (lowp float j = -1.0; j < 2.0; j += 1.0)
	{
		for (lowp float i = -1.0; i < 2.0; i += 1.0)
		{
			highp vec3 color = texture2D(s_texture, v_texcoordOut + vec2(u_stepSize1, u_stepSize2) * vec2(i, j)).rgb;
			sum_color += color;
			count += 1.0;
		}
	}
	/// 保留原图 alpha
	gl_FragColor = vec4(sum_color / count, src_alpha);
}