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

uniform sampler2D s_texture;
uniform float u_minAlpha;
uniform int u_onlyHasValue;
varying vec2 v_texcoord;

void main()
{
    vec3 oriValue = texture2D(s_texture, v_texcoord).rgb;
    if (u_onlyHasValue == 1 && oriValue.r < 0.001) {
        discard;
    }
    vec3 limitValue = (1.0 - u_minAlpha) * oriValue + u_minAlpha;
    gl_FragColor = vec4(limitValue, 1.0);
}