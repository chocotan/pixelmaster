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

uniform sampler2D s_alphaMaskTexture;
uniform sampler2D s_portraitTexture;
uniform sampler2D s_shadowTexture;

uniform sampler2D s_originalTexture;
uniform vec4 u_maskTraceColor;
uniform int u_iReverseAlpha;

void main()
{
    float maskWeight = texture2D(s_alphaMaskTexture, v_texcoordOut).r;
    float portraitWeight = texture2D(s_portraitTexture, v_texcoordOut).r;
    float shadowWeight = clamp(texture2D(s_shadowTexture, v_texcoordOut).r * 1.3, 0.0, 0.8);
    maskWeight = (1.0 - (1.0 - maskWeight) * shadowWeight * (1.0 -portraitWeight));
    if (u_iReverseAlpha == 1) {
        maskWeight = 1.0 - maskWeight;
    }
    vec4 bgColor = texture2D(s_originalTexture, v_texcoordOut);

    vec3 resultColor = mix(bgColor.rgb, u_maskTraceColor.rgb, maskWeight * u_maskTraceColor.a);
    gl_FragColor = vec4(resultColor, bgColor.a);
}
