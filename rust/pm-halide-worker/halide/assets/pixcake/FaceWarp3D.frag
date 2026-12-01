#ifdef GL_ES//for discriminate GLES & GL
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
#else
//precision highp float;
#endif

#ifdef SHOW_FACTOR
varying float v_factor;

#else

uniform sampler2D s_texture;
varying vec2 v_sample_uv_texcoord;
#if defined(ENABLE_UVMAP)
varying vec2 v_dst_uv_texcoord;
#endif

#endif
void main()
{
	vec4 res_color = vec4(0, 0, 0, 0);
#ifdef SHOW_FACTOR
	res_color = vec4(v_factor, v_factor, v_factor, 1.0);
#else

#if defined(ENABLE_UVMAP)
	/// fuse current texcoord's offset with sample texcoord's offset
	res_color = texture2D(s_texture, v_sample_uv_texcoord);
	res_color.xy = res_color.xy + (v_sample_uv_texcoord - v_dst_uv_texcoord);
#else
	res_color = texture2D(s_texture, v_sample_uv_texcoord);
#endif

#endif
	gl_FragColor = res_color;
}


