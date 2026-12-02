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

varying vec2 v_texcoord;
uniform sampler2D s_Texture;

void main()
{
    vec4 result = texture2D(s_Texture, v_texcoord);
    gl_FragColor = result;
}
