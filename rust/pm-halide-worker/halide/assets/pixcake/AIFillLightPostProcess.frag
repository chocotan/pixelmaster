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
uniform sampler2D s_texture_src;
uniform float u_blendDegree;
uniform float u_diffAVG;
uniform float u_diffSD;
uniform float u_pointDiff;
varying vec2 v_texcoord;

void main()
{
    vec3 src   = texture2D(s_texture,     v_texcoord).rgb;
    vec3 white = texture2D(s_texture_src, v_texcoord).rgb;
    float intensity = clamp(u_blendDegree, 0.0, 1.0);
    vec3 gains = vec3(u_diffAVG, u_diffSD, u_pointDiff);
    vec3 value = src + (white - src) * (gains * intensity);
    gl_FragColor = vec4(clamp(value, 0.0, 1.0), 1.0);
}
