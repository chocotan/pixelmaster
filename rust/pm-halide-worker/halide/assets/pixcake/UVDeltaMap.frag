#ifdef GL_ES//for discriminate GLES & GL
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision highp float;
#endif
#else
#define highp
#define mediump
#define lowp
#endif

uniform sampler2D s_texture;
varying vec2 v_texcoord;
uniform float u_inv_expand_factor;

vec2 color2diff(vec4 color)
{
    vec2 res_diff;
    res_diff.x = (color.r - color.g) * u_inv_expand_factor;
    res_diff.y = (color.b - color.a) * u_inv_expand_factor;

    return res_diff;
}

void main()
{
    vec4 offset_vec = texture2D(s_texture, v_texcoord);
    vec2 coord_offset = color2diff(offset_vec);

    gl_FragColor = vec4(coord_offset.xy, 0.0, 1.0);
}
