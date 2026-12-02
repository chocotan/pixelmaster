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
uniform sampler2D s_src_texture;
#endif

uniform sampler2D s_guideblur_texture;
uniform sampler2D s_meanblur_texture;
uniform sampler2D s_mask_texture;
uniform sampler2D s_extra_mask_texture;

uniform float u_degree;
uniform float u_sharpen_degree;
uniform vec2 u_sharpen_coord_offset;
uniform float u_diff_factor;
uniform float u_diff_maxthreshold;
uniform float u_diff_minthreshold;

varying vec2 v_texcoord;

vec4 boxFilter2x2(sampler2D samp_tex, vec2 uv, vec2 uv_offset)
{
	vec4 color;
	color  = texture2D(samp_tex, uv + vec2(-uv_offset.x, -uv_offset.y));
	color += texture2D(samp_tex, uv + vec2( uv_offset.x, -uv_offset.y));
	color += texture2D(samp_tex, uv + vec2(-uv_offset.x,  uv_offset.y));
	color += texture2D(samp_tex, uv + vec2( uv_offset.x,  uv_offset.y));
	return 0.25 * color;
}

float GetMaskWeight(vec4 mask_color)
{
#if defined MASK_CHANNEL_TYPE_R
	return mask_color.r;
#elif defined MASK_CHANNEL_TYPE_G
	return mask_color.g;
#elif defined MASK_CHANNEL_TYPE_B
	return mask_color.b;
#elif defined MASK_CHANNEL_TYPE_A
	return mask_color.a;
#elif defined MASK_CHANNEL_TYPE_SUM_RG
	return clamp(mask_color.r + mask_color.g, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_SUM_RB
	return clamp(mask_color.r + mask_color.b, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_SUM_RA
	return clamp(mask_color.r + mask_color.a, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_SUM_GB
	return clamp(mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_SUM_GA
	return clamp(mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_SUM_BA
	return clamp(mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_SUM_RGB
	return clamp(mask_color.r + mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_SUM_RGA
	return clamp(mask_color.r + mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_SUM_RBA
	return clamp(mask_color.r + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_SUM_GBA
	return clamp(mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_SUM_RGBA
	return clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_RG
	return clamp(min(mask_color.r, mask_color.g), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_RB
	return clamp(min(mask_color.r, mask_color.b), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_RA
	return clamp(min(mask_color.r, mask_color.a), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_GB
	return clamp(min(mask_color.g, mask_color.b), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_GA
	return clamp(min(mask_color.g, mask_color.a), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_BA
	return clamp(min(mask_color.b, mask_color.a), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_RG
	return clamp(max(mask_color.r, mask_color.g), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_RB
	return clamp(max(mask_color.r, mask_color.b), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_RA
	return clamp(max(mask_color.r, mask_color.a), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_GB
	return clamp(max(mask_color.g, mask_color.b), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_GA
	return clamp(max(mask_color.g, mask_color.a), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_BA
	return clamp(max(mask_color.b, mask_color.a), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_RGB
	return clamp(min(mask_color.r, min(mask_color.g, mask_color.b)), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_RGA
	return clamp(min(mask_color.r, min(mask_color.g, mask_color.a)), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_RBA
	return clamp(min(mask_color.r, min(mask_color.b, mask_color.a)), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_GBA
	return clamp(min(mask_color.g, min(mask_color.b, mask_color.a)), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_RGB
	return clamp(min(mask_color.r, min(mask_color.g, mask_color.b)), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_RGA
	return clamp(max(mask_color.r, max(mask_color.g, mask_color.a)), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_RBA
	return clamp(max(mask_color.r, max(mask_color.b, mask_color.a)), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_GBA
	return clamp(max(mask_color.g, max(mask_color.b, mask_color.a)), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MIN_RGBA
	return clamp(min(min(mask_color.r, mask_color.g), min(mask_color.b, mask_color.a)), 0.0, 1.0);
#elif defined MASK_CHANNEL_TYPE_MAX_RGBA
	return clamp(max(max(mask_color.r, mask_color.g), max(mask_color.b, mask_color.a)), 0.0, 1.0);
#else
	return mask_color.r;
#endif
}

float GetExtraMaskWeight(vec4 mask_color)
{
#if defined EXTRA_MASK_CHANNEL_TYPE_R
	return mask_color.r;
#elif defined EXTRA_MASK_CHANNEL_TYPE_G
	return mask_color.g;
#elif defined EXTRA_MASK_CHANNEL_TYPE_B
	return mask_color.b;
#elif defined EXTRA_MASK_CHANNEL_TYPE_A
	return mask_color.a;
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_RG
	return clamp(mask_color.r + mask_color.g, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_RB
	return clamp(mask_color.r + mask_color.b, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_RA
	return clamp(mask_color.r + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_GB
	return clamp(mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_GA
	return clamp(mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_BA
	return clamp(mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_RGB
	return clamp(mask_color.r + mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_RGA
	return clamp(mask_color.r + mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_RBA
	return clamp(mask_color.r + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_GBA
	return clamp(mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_SUM_RGBA
	return clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_RG
	return clamp(min(mask_color.r, mask_color.g), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_RB
	return clamp(min(mask_color.r, mask_color.b), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_RA
	return clamp(min(mask_color.r, mask_color.a), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_GB
	return clamp(min(mask_color.g, mask_color.b), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_GA
	return clamp(min(mask_color.g, mask_color.a), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_BA
	return clamp(min(mask_color.b, mask_color.a), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_RG
	return clamp(max(mask_color.r, mask_color.g), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_RB
	return clamp(max(mask_color.r, mask_color.b), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_RA
	return clamp(max(mask_color.r, mask_color.a), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_GB
	return clamp(max(mask_color.g, mask_color.b), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_GA
	return clamp(max(mask_color.g, mask_color.a), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_BA
	return clamp(max(mask_color.b, mask_color.a), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_RGB
	return clamp(min(mask_color.r, min(mask_color.g, mask_color.b)), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_RGA
	return clamp(min(mask_color.r, min(mask_color.g, mask_color.a)), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_RBA
	return clamp(min(mask_color.r, min(mask_color.b, mask_color.a)), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_GBA
	return clamp(min(mask_color.g, min(mask_color.b, mask_color.a)), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_RGB
	return clamp(min(mask_color.r, min(mask_color.g, mask_color.b)), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_RGA
	return clamp(max(mask_color.r, max(mask_color.g, mask_color.a)), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_RBA
	return clamp(max(mask_color.r, max(mask_color.b, mask_color.a)), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_GBA
	return clamp(max(mask_color.g, max(mask_color.b, mask_color.a)), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MIN_RGBA
	return clamp(min(min(mask_color.r, mask_color.g), min(mask_color.b, mask_color.a)), 0.0, 1.0);
#elif defined EXTRA_MASK_CHANNEL_TYPE_MAX_RGBA
	return clamp(max(max(mask_color.r, mask_color.g), max(mask_color.b, mask_color.a)), 0.0, 1.0);
#else
	return mask_color.r;
#endif
}

void main()
{
    vec4 res_color;
#ifdef FRAMEBUFFER_FETCH

#if defined(FRAMEBUFFER_FETCH_ADRENO)
    res_color = gl_LastFragData[0];
#elif defined(FRAMEBUFFER_FETCH_MALI)
    res_color = gl_LastFragColorARM;
#endif

#else
    res_color = texture2D(s_src_texture, v_texcoord);
#endif

	vec4 mask_color = texture2D(s_mask_texture, v_texcoord);
	float mask_weight = GetMaskWeight(mask_color);

	vec4 extra_mask_color = texture2D(s_extra_mask_texture, v_texcoord);
	float extra_mask_weight = GetExtraMaskWeight(extra_mask_color);
	float factor = mask_weight * extra_mask_weight;

	if (factor > 0.0)
	{
		vec4 guide_blur_color = texture2D(s_guideblur_texture, v_texcoord);

		vec3 ref_color = guide_blur_color.a * res_color.rgb + guide_blur_color.rgb;

		res_color.rgb = mix(res_color.rgb, ref_color.rgb, u_degree * factor);

		if (u_sharpen_degree > 0.0)
		{
			vec4 mean_blur_color = boxFilter2x2(s_meanblur_texture, v_texcoord, u_sharpen_coord_offset);
			vec3 diff_color = u_sharpen_degree * factor * u_diff_factor * (res_color.rgb - mean_blur_color.rgb);
			diff_color = clamp(diff_color, u_diff_minthreshold, u_diff_maxthreshold);

			res_color.rgb += diff_color;
		}
	}
    gl_FragColor = vec4(res_color.rgb, res_color.a);
}
