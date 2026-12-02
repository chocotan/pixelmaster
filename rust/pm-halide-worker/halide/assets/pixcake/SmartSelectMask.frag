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

varying vec2 v_texcoordSrc;

uniform sampler2D s_texture;
uniform sampler2D s_maskLsy;

// 0-替换 1-叠加 2-减去
uniform int n_maskKind;
void main() {
    vec2 uv = v_texcoordSrc;
    float colorSrc = texture2D(s_texture, uv).r;
    float colorMask = texture2D(s_maskLsy, uv).r;
    float colorEnd = 0.0;
    if (n_maskKind == 0) {
        colorEnd = clamp(colorMask, 0.0, 1.0);
    }
    else if (n_maskKind == 1) {
        colorEnd = clamp(colorSrc + colorMask, 0.0, 1.0);
    }
    else if (n_maskKind == 2) {
        colorEnd = clamp(colorSrc - colorMask, 0.0, 1.0);
    }
    gl_FragColor = vec4(colorEnd, 0.0, 0.0, 1.0);
}