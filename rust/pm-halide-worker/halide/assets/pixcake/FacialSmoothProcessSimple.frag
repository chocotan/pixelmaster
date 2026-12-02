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
varying vec2 v_texcoord_out;
#endif

uniform sampler2D s_roi_skinmask_texture;
uniform sampler2D s_roi_mask_texture;
uniform sampler2D s_roi_new_baselayer_texture;
uniform sampler2D s_roi_baselayer_texture;

varying vec2 v_roi_texcoord_out;

uniform lowp float u_degree;
uniform lowp float u_highfreq_factor;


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
    src_color = texture2D(s_src_texture, v_texcoord_out);
#endif

    lowp vec3 res_color = src_color.rgb;
	vec4 mask_color = texture2D(s_roi_mask_texture, v_roi_texcoord_out);
	float mask_weight = GetMaskWeight(mask_color);
    if(mask_weight > 0.01)
	{
		lowp float skin_mask_val = texture2D(s_roi_skinmask_texture, v_roi_texcoord_out).r;

		lowp vec3 base_color = texture2D(s_roi_baselayer_texture, v_roi_texcoord_out).rgb;
		lowp vec3 diff_color = (src_color.rgb - base_color) * u_highfreq_factor;
		lowp vec3 res_base_color = texture2D(s_roi_new_baselayer_texture, v_roi_texcoord_out).rgb;
		res_color = mix(res_color, clamp(res_base_color + diff_color, 0.0, 1.0), u_degree * mask_weight * skin_mask_val);
    }

    gl_FragColor = vec4(res_color, src_color.a);
}