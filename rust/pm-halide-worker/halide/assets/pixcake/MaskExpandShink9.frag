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
varying vec2 v_texcoordOut;
varying vec2 v_texcoordOutOffset[8];

void main()
{
	float color_max = LIMIT(texture2D(s_texture, v_texcoordOut).r, 0.0);
	if (color_max > 0.9999999)
	{
		gl_FragColor = vec4(color_max);
		return;
	}
#if defined(FIRST)
	vec4 res;
	res.a = color_max;

	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[3]).r, color_max);
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[4]).r, color_max);
	res.b = color_max;
		
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[2]).r, color_max);
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[5]).r, color_max);
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[1]).r, color_max);
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[6]).r, color_max);
	res.g = color_max;
	
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[0]).r, color_max);
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[7]).r, color_max);
	res.r = color_max;
	gl_FragColor = res;
#else

	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[3]).g, color_max);
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[4]).g, color_max);

	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[2]).g, color_max);
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[5]).g, color_max);

	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[1]).b, color_max);
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[6]).b, color_max);

	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[0]).a, color_max);
	color_max = LIMIT(texture2D(s_texture, v_texcoordOutOffset[7]).a, color_max);
	gl_FragColor = vec4(color_max);
#endif
	

}
