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
varying vec2 v_src_coord;

uniform sampler2D s_texture;

uniform vec2 u_coord_offset;
uniform int lb_kernel_size;

void main()
{
    vec4 max_clor = texture2D(s_texture, v_src_coord);
    float sum = 0.0;
    for (int i = -lb_kernel_size; i <= lb_kernel_size; i++)
    {
        float cur_color = texture2D(s_texture, v_src_coord + float(i) * u_coord_offset).a;
        sum += cur_color;
    }
    max_clor.a = sum / (lb_kernel_size * 2.0 + 1.0);
    gl_FragColor = max_clor;
}

