#ifdef GL_ES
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
uniform sampler2D s_texture;
uniform float u_opacity;

void main()
{
    gl_FragColor = texture2D(s_texture, v_texcoordOut) * u_opacity;
}
