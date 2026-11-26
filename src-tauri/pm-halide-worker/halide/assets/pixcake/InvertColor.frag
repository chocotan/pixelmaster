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

uniform sampler2D s_originalTexture;

void main()
{
    vec3 colorContrast = 1.0 - texture2D(s_originalTexture, v_texcoordOut).rgb;
    gl_FragColor = vec4(colorContrast, 1.0);
}