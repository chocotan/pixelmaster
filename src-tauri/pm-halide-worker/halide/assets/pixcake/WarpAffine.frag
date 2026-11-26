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
uniform sampler2D s_ref_texture;
uniform mat3 u_inv_trans;
uniform vec4 u_default_color;

#if defined(WARP_TO_ROI)
uniform vec2 u_roi_size;
uniform vec2 u_image_size;
uniform vec2 u_tl_point;
#endif
void main()
{
	vec3 pixRes = vec3(0.0);
#if defined(WARP_TO_ROI)
	vec2 norm_coord = (v_texcoordOut * u_roi_size + u_tl_point) / u_image_size;
	vec3 pix1 = u_inv_trans * vec3(norm_coord, 1.0);
	pixRes = pix1;
#else
	vec3 pix2 = u_inv_trans * vec3(v_texcoordOut.x, v_texcoordOut.y, 1.0);
	pixRes = pix2;
#endif
	vec2 sample_texcoord = vec2(pixRes.x / pixRes.z, pixRes.y / pixRes.z);

	vec4 ref_color = u_default_color;
    if (sample_texcoord.x >= 0.0 && sample_texcoord.x <= 1.0 && sample_texcoord.y >= 0.0 && sample_texcoord.y <= 1.0)
	{
        ref_color = texture2D(s_ref_texture, sample_texcoord);
    }
    gl_FragColor = ref_color;
}
