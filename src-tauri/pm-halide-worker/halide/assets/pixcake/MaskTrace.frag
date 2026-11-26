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
uniform sampler2D s_originalTexture;
uniform vec4 u_maskTraceColor;
uniform int u_iReverseAlpha;
uniform int u_iShowYUVImage;

#if defined(HasLimitAreaWithAlpha) || defined(HasLimitAreaWithRed)
uniform sampler2D s_textureLimitArea;
uniform int u_reverseLimitArea;
#endif

void main()
{
    float maskWeight = texture2D(s_alphaMaskTexture, v_texcoordOut).r;
    if (u_iReverseAlpha == 1) {
        maskWeight = 1.0 - maskWeight;
    }

#if defined(HasLimitAreaWithAlpha)
    float limitAlpha = texture2D(s_textureLimitArea, v_texcoordOut).a;
    if (u_reverseLimitArea == 1) {
        limitAlpha = 1.0 - limitAlpha;
    }
    maskWeight = clamp(maskWeight - limitAlpha, 0.0, 1.0);
#elif defined(HasLimitAreaWithRed)
    float limitRed = texture2D(s_textureLimitArea, v_texcoordOut).r;
    if (u_reverseLimitArea == 1) {
        limitRed = 1.0 - limitRed;
    }
    maskWeight = clamp(maskWeight - limitRed, 0.0, 1.0);
#endif

    maskWeight = maskWeight * u_maskTraceColor.a;

    vec4 bgColor = texture2D(s_originalTexture, v_texcoordOut);
    if (u_iShowYUVImage == 1) {
        // BT.601 标准 RGB 转 YUV 的 Y 分量
        float y = 0.299 * bgColor.r + 0.587 * bgColor.g + 0.114 * bgColor.b;
        // 显示为灰度图
        bgColor.rgb = vec3(y);
    }
    vec3 resultColor = mix(bgColor.rgb * bgColor.a, u_maskTraceColor.rgb, maskWeight);
    float resultAlpha = max(bgColor.a, maskWeight);
    gl_FragColor = vec4(resultColor, resultAlpha);
}
