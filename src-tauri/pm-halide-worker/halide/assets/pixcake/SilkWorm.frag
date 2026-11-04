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

varying vec2 v_texcoord;
varying vec2 v_maskcoord;
uniform sampler2D s_texture;
uniform sampler2D s_mask_texture;
uniform float u_normal_factor;
uniform vec3 u_gamma_factor;
uniform float u_alpha;

float GetNormalEnhanceWeight(vec4 mask_color)
{
#if defined NORMAL_ENHANCE_CHANNEL_R
	return mask_color.r;
#elif defined NORMAL_ENHANCE_CHANNEL_G
	return mask_color.g;
#elif defined NORMAL_ENHANCE_CHANNEL_B
	return mask_color.b;
#elif defined NORMAL_ENHANCE_CHANNEL_A
	return mask_color.a;
#elif defined NORMAL_ENHANCE_CHANNEL_RG
	return clamp(mask_color.r + mask_color.g, 0.0, 1.0);
#elif defined NORMAL_ENHANCE_CHANNEL_RB
	return clamp(mask_color.r + mask_color.b, 0.0, 1.0);
#elif defined NORMAL_ENHANCE_CHANNEL_RA
	return clamp(mask_color.r + mask_color.a, 0.0, 1.0);
#elif defined NORMAL_ENHANCE_CHANNEL_GB
	return clamp(mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined NORMAL_ENHANCE_CHANNEL_GA
	return clamp(mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined NORMAL_ENHANCE_CHANNEL_BA
	return clamp(mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined NORMAL_ENHANCE_CHANNEL_RGB
	return clamp(mask_color.r + mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined NORMAL_ENHANCE_CHANNEL_RGA
	return clamp(mask_color.r + mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined NORMAL_ENHANCE_CHANNEL_RBA
	return clamp(mask_color.r + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined NORMAL_ENHANCE_CHANNEL_GBA
	return clamp(mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined NORMAL_ENHANCE_CHANNEL_RGBA
	return clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#else
	return mask_color.r;
#endif
}

float GetGammaEnhanceWeight(vec4 mask_color)
{
#if defined GAMMA_ENHANCE_CHANNEL_R
	return mask_color.r;
#elif defined GAMMA_ENHANCE_CHANNEL_G
	return mask_color.g;
#elif defined GAMMA_ENHANCE_CHANNEL_B
	return mask_color.b;
#elif defined GAMMA_ENHANCE_CHANNEL_A
	return mask_color.a;
#elif defined GAMMA_ENHANCE_CHANNEL_RG
	return clamp(mask_color.r + mask_color.g, 0.0, 1.0);
#elif defined GAMMA_ENHANCE_CHANNEL_RB
	return clamp(mask_color.r + mask_color.b, 0.0, 1.0);
#elif defined GAMMA_ENHANCE_CHANNEL_RA
	return clamp(mask_color.r + mask_color.a, 0.0, 1.0);
#elif defined GAMMA_ENHANCE_CHANNEL_GB
	return clamp(mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined GAMMA_ENHANCE_CHANNEL_GA
	return clamp(mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined GAMMA_ENHANCE_CHANNEL_BA
	return clamp(mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined GAMMA_ENHANCE_CHANNEL_RGB
	return clamp(mask_color.r + mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined GAMMA_ENHANCE_CHANNEL_RGA
	return clamp(mask_color.r + mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined GAMMA_ENHANCE_CHANNEL_RBA
	return clamp(mask_color.r + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined GAMMA_ENHANCE_CHANNEL_GBA
	return clamp(mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined GAMMA_ENHANCE_CHANNEL_RGBA
	return clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#else
	return mask_color.r;
#endif
}

void main()
{
	vec4 src_color = texture2D(s_texture, v_texcoord);
	vec4 mask_color = texture2D(s_mask_texture, v_maskcoord);
	vec4 res_color = src_color;
	float normal_weight = GetNormalEnhanceWeight(mask_color) * u_alpha;
	float gamma_weight = GetGammaEnhanceWeight(mask_color) * u_alpha;

	if (normal_weight > 0.01)
	{
		res_color.rgb = mix(res_color.rgb, src_color.rgb * u_normal_factor, normal_weight);
	}
	if (gamma_weight > 0.01)
	{
		res_color.rgb = mix(res_color.rgb, pow(src_color.rgb, u_gamma_factor), gamma_weight);
	}
	gl_FragColor = res_color;
}