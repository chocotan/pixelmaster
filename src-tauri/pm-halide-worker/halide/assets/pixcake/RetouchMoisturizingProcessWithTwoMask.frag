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

uniform sampler2D s_weight_texture;
uniform sampler2D s_beauty_map_texture;
uniform sampler2D s_mask_texture;
uniform sampler2D s_extra_mask_texture;

uniform float u_degree;
varying vec2 v_texcoord;


float GetMaskWeight()
{
	vec4 mask_color = texture2D(s_mask_texture, v_texcoord);
#if defined MASK_R
	return mask_color.r;
#elif defined MASK_G
	return mask_color.g;
#elif defined MASK_B
	return mask_color.b;
#elif defined MASK_A
	return mask_color.a;
#elif defined MASK_RG
	return clamp(mask_color.r + mask_color.g, 0.0, 1.0);
#elif defined MASK_RB
	return clamp(mask_color.r + mask_color.b, 0.0, 1.0);
#elif defined MASK_RA
	return clamp(mask_color.r + mask_color.a, 0.0, 1.0);
#elif defined MASK_GB
	return clamp(mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined MASK_GA
	return clamp(mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined MASK_BA
	return clamp(mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_RGB
	return clamp(mask_color.r + mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined MASK_RGA
	return clamp(mask_color.r + mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined MASK_RBA
	return clamp(mask_color.r + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_GBA
	return clamp(mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_RGBA
	return clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#else
	return mask_color.r;
#endif
}

float GetExtralMaskWeight()
{
	vec4 mask_color = texture2D(s_extra_mask_texture, v_texcoord);
#if defined EXTRA_MASK_R
	return mask_color.r;
#elif defined EXTRA_MASK_G
	return mask_color.g;
#elif defined EXTRA_MASK_B
	return mask_color.b;
#elif defined EXTRA_MASK_A
	return mask_color.a;
#elif defined EXTRA_MASK_RG
	return clamp(mask_color.r + mask_color.g, 0.0, 1.0);
#elif defined EXTRA_MASK_RB
	return clamp(mask_color.r + mask_color.b, 0.0, 1.0);
#elif defined EXTRA_MASK_RA
	return clamp(mask_color.r + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_GB
	return clamp(mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined EXTRA_MASK_GA
	return clamp(mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_BA
	return clamp(mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_RGB
	return clamp(mask_color.r + mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined EXTRA_MASK_RGA
	return clamp(mask_color.r + mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_RBA
	return clamp(mask_color.r + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_GBA
	return clamp(mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_RGBA
	return clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#else
	return mask_color.r;
#endif
}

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

	vec3 res_color = src_color.rgb;

	float mask_weight = GetMaskWeight();
	float extra_mask_weight = GetExtralMaskWeight();
	vec4 weight_color = texture2D(s_weight_texture, v_texcoord);
	float mix_alpha = weight_color.r * u_degree * mask_weight * extra_mask_weight;
	if (mix_alpha > 0.0)
	{
		float dog_weight = weight_color.g;
		vec3 src_yuv = mat3(0.299, -0.169, 0.5, 0.587, -0.331, -0.419, 0.114, 0.5, -0.081) * src_color.rgb;

		float ref_y = texture2D(s_beauty_map_texture, vec2(src_yuv.r, 0.5)).r;

		float res_y = mix(src_yuv.r, ref_y, dog_weight);
		res_y = mix(src_yuv.r, res_y, mix_alpha);

		vec3 res_yuv = src_yuv;
		res_yuv.r = res_y;
		res_color = mat3(1.0, 1.0, 1.0, -0.00093, -0.3437, 1.77216, 1.401687, -0.71417, 0.00099) * res_yuv;
	}
    gl_FragColor = vec4(res_color.rgb, src_color.a);
}
