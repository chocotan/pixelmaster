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

	vec4 guide_blur_color = texture2D(s_guideblur_texture, v_texcoord);

	vec3 ref_color = guide_blur_color.a * res_color.rgb + guide_blur_color.rgb;

	res_color.rgb = mix(res_color.rgb, ref_color.rgb, u_degree);
	
	if (u_sharpen_degree > 0.0)
	{
		vec4 mean_blur_color = boxFilter2x2(s_meanblur_texture, v_texcoord, u_sharpen_coord_offset);
		vec3 diff_color = u_sharpen_degree * u_diff_factor * (res_color.rgb - mean_blur_color.rgb);
		diff_color = clamp(diff_color, u_diff_minthreshold, u_diff_maxthreshold);

		res_color.rgb += diff_color;
	}

    gl_FragColor = vec4(res_color.rgb, res_color.a);
}
