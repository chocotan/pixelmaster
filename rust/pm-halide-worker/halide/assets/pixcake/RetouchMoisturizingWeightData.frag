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

uniform sampler2D s_blur_texture;
uniform sampler2D s_skin_map_texture;
uniform sampler2D s_hardlight_map_texture;

varying vec2 v_texcoord;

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
    src_color = texture2D(s_texture, v_texcoord);
#endif

	vec3 res_color = vec3(0.0);
	float skin_mask = texture2D(s_skin_map_texture, vec2(src_color.b, src_color.r)).r;
	res_color.r = skin_mask;

	if (skin_mask > 0.0)
	{
		float src_y = src_color.a;
		float blur_y = texture2D(s_blur_texture, v_texcoord).a;

		float q1 = 1.0 - blur_y;
		float ref = min(1.0, max(0.0, src_y + 2.0 * q1 - 1.0));
		ref = (ref + src_y) * 0.5;

		float res_weight = texture2D(s_hardlight_map_texture, vec2(ref, 0.5)).r;
		res_color.g = 1.0 - res_weight;
	}
    gl_FragColor = vec4(res_color.rgb, 1.0);
}
