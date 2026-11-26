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
uniform sampler2D s_src_texture;
uniform sampler2D s_roi_facemask_texture;
uniform sampler2D s_roi_hessian_texture;
uniform sampler2D s_roi_baselayer_texture;
uniform sampler2D s_skinmap_texture;

varying highp vec2 v_texcoord;
varying highp vec2 v_roi_texcoord;
uniform lowp float u_retouch_factor;
uniform lowp float u_spotless_factor;
uniform lowp float u_degree;

void main()
{
	lowp vec4 src_rgba = texture2D(s_src_texture, v_texcoord);
	lowp vec3 src_color = src_rgba.rgb;
    lowp vec3 res_color = src_color;
    lowp vec3 mask_color = texture2D(s_roi_facemask_texture, v_roi_texcoord).rgb;

    if (mask_color.r > 0.001)
	{
        const lowp float detail_val = 2.0 / 255.0;
        lowp float skinMask = texture2D(s_skinmap_texture, vec2(src_color.r, src_color.b)).r;
        lowp vec3 base_color = texture2D(s_roi_baselayer_texture, v_roi_texcoord).rgb;
        lowp vec3 detail_color = vec3(0.0, 0.0, 0.0);

		float weight = 0.0;
		lowp vec2 hessian_data = texture2D(s_roi_hessian_texture, v_roi_texcoord).rg;
		float mm_val = min(hessian_data.g, 0.35) / 0.35;
		float adjust_spotless_degree = exp(-mm_val * mm_val * mm_val * mm_val);
		float vo = hessian_data.r * u_spotless_factor;
		weight = adjust_spotless_degree * exp(-(1.0 - vo) * (1.0 - vo) / (0.5 + 1.5 * u_retouch_factor));

		detail_color = clamp(src_color - base_color, -detail_val, detail_val);

		weight = weight * skinMask * mask_color.r;
        res_color = mix(src_color, base_color, weight) - detail_color;

		res_color = mix(src_color, res_color, u_degree);
	}

    gl_FragColor = vec4(clamp(res_color, 0.0, 1.0), src_rgba.a);
}
