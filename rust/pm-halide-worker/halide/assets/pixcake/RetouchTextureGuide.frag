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
uniform sampler2D s_texture;

uniform float u_smoothing;
uniform vec2 u_coord_offset;
uniform int u_small_kernel_size;
uniform float u_kernel_size_rcp;

void main()
{
    vec4 mean_color = vec4(0.0);
    vec4 corr_color = vec4(0.0);
    vec2 base_coord = v_texcoord - u_coord_offset * 0.5 * float(u_small_kernel_size - 1);
    int j = 0, i = 0;
    for (j = 0; j < u_small_kernel_size; j++)
    {
        for (i = 0; i < u_small_kernel_size; i++)
        {
            vec2 cur_coord = base_coord + u_coord_offset * vec2(float(i), float(j));
            vec4 cur_color = texture2D(s_texture, cur_coord);
            mean_color += cur_color;
            corr_color += cur_color.a * cur_color;
        }
    }
    mean_color *= u_kernel_size_rcp;
    corr_color *= u_kernel_size_rcp;

    vec4 varColor = corr_color - mean_color.a * mean_color;

    float epsilon2 = u_smoothing * u_smoothing;
    float alpha = max(0.0, varColor.a / (varColor.a + epsilon2));
    vec3 b = mean_color.rgb - alpha * mean_color.rgb;
    gl_FragColor = vec4(b, alpha);
}

