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

varying vec2 v_texcoordOut;
uniform sampler2D s_meanblur_texture;
uniform sampler2D s_var_texture;
uniform sampler2D s_skinmask_texture;
uniform sampler2D s_meanblur_withmask_texture;
uniform sampler2D s_facemask_texture;
uniform sampler2D s_degree_texture;

uniform float u_blur_padding_val;
uniform float u_padding_val;
uniform float u_expand_factor;

uniform float u_degree_factor;
uniform float u_degree_padding_val;
uniform float u_feature_region_factor;

uniform float u_var_padding_factor;
uniform float u_weight_mix_alpha;
uniform float u_sharpness_alpha;
uniform float u_sharpness_factor;
uniform float u_diff_maxthreshold;
uniform float u_diff_minthreshold;

float GetWeightFactor(vec4 color, vec4 blur_color, float blur_padding_val, float padding_val, float expand_factor)
{
	float ref_val;
#if defined CHANNEL_R
	ref_val = min(color.r, blur_color.r + blur_padding_val) + padding_val;
#elif defined CHANNEL_G
	ref_val = min(color.g, blur_color.g + blur_padding_val) + padding_val;
#elif defined CHANNEL_B
	ref_val = min(color.b, blur_color.b + blur_padding_val) + padding_val;
#else
	ref_val = min(color.r, blur_color.r + blur_padding_val) + padding_val;
#endif
	return clamp(ref_val * expand_factor, 0.0, 1.0);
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
    src_color = texture2D(s_src_texture, v_texcoordOut);
#endif

	vec3 res_color = src_color.rgb;
	float skin_weight = texture2D(s_skinmask_texture, v_texcoordOut).r;
	if (skin_weight > 0.0)
	{
		float degree = texture2D(s_degree_texture, v_texcoordOut).r;
		vec4 blur_color = texture2D(s_meanblur_texture, v_texcoordOut);
		if (degree > 0.0)
		{
			vec4 var_color = texture2D(s_var_texture, v_texcoordOut);
			vec4 blur_withmask_color = texture2D(s_meanblur_withmask_texture, v_texcoordOut);

			vec4 face_mask_color = texture2D(s_facemask_texture, v_texcoordOut);
			float face_weight = face_mask_color.g;
			face_weight = min(max(face_weight, skin_weight * (u_degree_factor * degree + u_degree_padding_val)), skin_weight);

			float face_protect_weight = 1.0 - face_mask_color.b;
			float feature_weight = face_mask_color.r * u_feature_region_factor;

			float weight_by_color = GetWeightFactor(src_color, blur_withmask_color, u_blur_padding_val, u_padding_val, u_expand_factor);
			weight_by_color = max(face_weight, weight_by_color);

			float mean_var = (var_color.r + var_color.g + var_color.b) * 0.3333;
			float weight_by_var = (1.0 - mean_var / (mean_var + u_var_padding_factor));

			float ref_weight = mix(face_weight, weight_by_var, u_weight_mix_alpha);
			float mix_weight = ref_weight * weight_by_color * degree;

			res_color = mix(src_color.rgb, blur_withmask_color.rgb, mix_weight * face_protect_weight);
			res_color = mix(res_color, blur_color.rgb, feature_weight * degree);
			res_color = mix(src_color.rgb, res_color, skin_weight);
		}

		float sharpness_alpha = u_sharpness_alpha * degree * skin_weight;
		if(sharpness_alpha > 0.0)
		{
			float diff_val = u_sharpness_factor * (src_color.g - blur_color.g);
			diff_val = clamp(diff_val, u_diff_minthreshold, u_diff_maxthreshold);
			vec3 sharpness_color = clamp(res_color.rgb + diff_val, 0.0, 1.0);
			res_color = mix(res_color.rgb, sharpness_color.rgb, sharpness_alpha);
		}
	}

	gl_FragColor = vec4(res_color.rgb, src_color.a);
}
