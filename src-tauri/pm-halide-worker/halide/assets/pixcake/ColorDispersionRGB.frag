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
uniform vec2 u_offsetR;
uniform vec2 u_offsetG;
uniform vec2 u_offsetB;

void main()
{
    float r = texture2D(s_texture, v_texcoord + u_offsetR).r;
    float g = texture2D(s_texture, v_texcoord + u_offsetG).g;
    float b = texture2D(s_texture, v_texcoord + u_offsetB).b;
    float a = texture2D(s_texture, v_texcoord).a;
    gl_FragColor = vec4(r, g, b, a);
}