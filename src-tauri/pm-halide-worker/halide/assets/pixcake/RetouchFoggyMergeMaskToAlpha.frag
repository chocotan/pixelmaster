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
uniform sampler2D s_src_texture;
uniform sampler2D s_mask_texture;
void main()
{
	vec4 src_color = texture2D(s_src_texture,v_texcoordOut);
	vec4 mask_color = texture2D(s_mask_texture,v_texcoordOut);
	gl_FragColor = vec4(src_color.rgb, mask_color.r);
}