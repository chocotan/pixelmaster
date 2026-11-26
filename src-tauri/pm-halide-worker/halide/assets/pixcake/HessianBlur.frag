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


uniform sampler2D s_texture;
uniform lowp float u_hor_step;
uniform lowp float u_ver_step;
uniform lowp float u_eccentricity_ratio;

uniform lowp float u_gxx[49];
uniform lowp float u_gxy[49];
uniform lowp float u_gyy[49];
uniform lowp float u_hessian_param;
varying highp vec2 v_texcoord;

void main()
{
    int radio = 1;
    float min_val = 1.0, max_val = 0.0;
    highp vec2 hor_step = vec2(u_hor_step, 0.0);
    highp vec2 ver_step = vec2(0.0, u_ver_step);
    vec3 hessian_val = vec3(0.0, 0.0, 0.0);
    int r = -3,c = -3;
    for (r = -3; r <= 3; r++)
	{
		for (c = -3; c <= 3; c++)
        {
            lowp vec3 cur_rgb = texture2D(s_texture, v_texcoord + float(c) * hor_step + float(r) * ver_step).rgb;
            float gray_val = (cur_rgb.r + 2.0 * cur_rgb.g + cur_rgb.b) / 4.0;
            if ((r >= -radio && r <= radio) && (c >= -radio && c <= radio))
            {
                min_val = min(min_val, gray_val);
                max_val = max(max_val, gray_val);
            }
            int idx = (r + 3) * 7 + (c + 3);
            hessian_val += gray_val * vec3(u_gxx[idx], u_gxy[idx], u_gyy[idx]);
        }
	}
    hessian_val = hessian_val * u_hessian_param * 255.0;
    float a = hessian_val.r, b = hessian_val.g, c = hessian_val.g, d = hessian_val.b;
    float l1 = (a + d) / 2.0 + sqrt(pow((a + d), 2.0) / 4.0 + b * c - a * d);
    float l2 = (a + d) / 2.0 - sqrt(pow((a + d), 2.0) / 4.0 + b * c - a * d);

    vec3 dst_val = vec3(0.0, 0.0, 0.0);
    if (l1 * l2 > 1.0)
    {
        float l1_val = abs(l1) > abs(l2) ? l2 : l1;
        float l2_val = abs(l1) > abs(l2) ? l1 : l2;
        float rbeta = (l1_val / l2_val) * u_eccentricity_ratio;
        float s_val = sqrt(l1_val * l1_val + l2_val * l2_val);
        dst_val.r = exp(-(rbeta * rbeta) * 2.0) * (1.0 - exp(-(s_val * s_val) / 2.0));
    }
    dst_val.g = max_val - min_val;
    dst_val.r = hessian_val.b + dst_val.r;
    gl_FragColor = vec4(clamp(dst_val, 0.0, 1.0), 1.0);
}
