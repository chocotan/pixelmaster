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
uniform float offsetX;
uniform float offsetY;

void main()
{
    vec2 offset = vec2(offsetX, offsetY);
    vec4 src_r = texture2D(s_texture, v_texcoord + offset);
    vec4 src_g = texture2D(s_texture, v_texcoord);
    vec4 src_b = texture2D(s_texture, v_texcoord - offset);
    gl_FragColor = vec4(src_r.r,src_g.g,src_b.b,src_g.a);
}