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

uniform vec2 u_coord_offset;
uniform int u_small_kernel_size;
uniform float u_kernel_size_rcp;

void main()
{
    vec4 mean_color = vec4(0.0);
    vec2 base_coord = v_texcoord - u_coord_offset * 0.5 * float(u_small_kernel_size - 1);

    for (int j = 0; j < u_small_kernel_size; j++)
    {
        for (int i = 0; i < u_small_kernel_size; i++)
        {
            vec2 cur_coord = base_coord + u_coord_offset * vec2(float(i), float(j));
            vec4 color = texture2D(s_texture, cur_coord);
            mean_color += color;
        }
    }
    mean_color *= u_kernel_size_rcp;
    gl_FragColor = mean_color;
}

