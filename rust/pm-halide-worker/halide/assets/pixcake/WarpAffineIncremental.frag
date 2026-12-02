#if defined(FRAMEBUFFER_FETCH_ADRENO)
#extension GL_EXT_shader_framebuffer_fetch : require
#define FRAMEBUFFER_FETCH
#elif defined(FRAMEBUFFER_FETCH_MALI)
#extension GL_ARM_shader_framebuffer_fetch : enable
#define FRAMEBUFFER_FETCH
#endif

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

#ifndef FRAMEBUFFER_FETCH
uniform sampler2D s_texture;
#endif

varying vec2 v_texcoordOut;
uniform sampler2D s_ref_texture;
uniform mat3 u_inv_trans;
uniform vec4 u_default_color;

void main()
{
	vec4 src_color;
#ifdef FRAMEBUFFER_FETCH

#if defined(FRAMEBUFFER_FETCH_ADRENO)
	src_color = gl_LastFragData[0];
#elif defined(FRAMEBUFFER_FETCH_MALI)
	src_color = gl_LastFragColorARM;
#endif

#else
	src_color = texture2D(s_texture, v_texcoordOut);
#endif

	vec3 pix = u_inv_trans * vec3(v_texcoordOut.x, v_texcoordOut.y, 1.0);
	vec2 sample_texcoord = vec2(pix.x / pix.z, pix.y / pix.z);

	vec4 ref_color = u_default_color;
	if (sample_texcoord.x >= 0.0 && sample_texcoord.x <= 1.0 && sample_texcoord.y >= 0.0 && sample_texcoord.y <= 1.0)
	{
	    ref_color = texture2D(s_ref_texture, sample_texcoord);
	}
	gl_FragColor = max(src_color, ref_color);
}
