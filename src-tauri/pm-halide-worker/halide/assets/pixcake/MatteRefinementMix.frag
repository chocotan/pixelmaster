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
uniform sampler2D srcTexture;
uniform sampler2D maskTexture;
uniform sampler2D resTexture;
uniform float strength;

void main()
{
    vec4 origin = texture2D(srcTexture, v_texcoordSrc);
    vec4 result = texture2D(resTexture, v_texcoordSrc);
    float maskAlpha = clamp(texture2D(maskTexture, v_texcoordSrc).r, 0.0, 1.0);
    float mixAlpha = clamp(strength, 0.0, 1.0) * maskAlpha;

    gl_FragColor = mix(origin, result, mixAlpha);
}
