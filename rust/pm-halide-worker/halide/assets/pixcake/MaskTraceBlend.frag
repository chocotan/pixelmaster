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
varying vec2 v_texcoordSrc;

uniform sampler2D s_tempFrameTexture;
uniform sampler2D s_lastFrameTexture;

uniform highp float u_maxValue;

#if defined(HasLimitAreaWithAlpha) || defined(HasLimitAreaWithRed)
uniform sampler2D s_textureLimitArea;
uniform int u_reverseLimitArea;
#endif

void main()
{
    float tempColor = texture2D(s_tempFrameTexture, v_texcoordSrc).r;
    float lastColor = texture2D(s_lastFrameTexture, v_texcoordSrc).r;
    float result = 0.0;
    float forceUseToAvoidOptimization = v_texcoordOut.x * 1e-6;
    float temp = 0.0;
#ifdef BlendMode_SimpleAdd
    #if defined(HasLimitAreaWithAlpha)
        // float limitAlpha = clamp(texture2D(s_textureLimitArea, v_texcoordSrc).a, 0.0, 1.0);  // 暂时先不用clamp容错
        float limitAlpha = texture2D(s_textureLimitArea, v_texcoordSrc).a;
        if (u_reverseLimitArea == 1) {
            limitAlpha = 1.0 - limitAlpha;
        }
        tempColor = tempColor * limitAlpha;
    #elif defined(HasLimitAreaWithRed)
        // float limitRed = clamp(texture2D(s_textureLimitArea, v_texcoordSrc).r, 0.0, 1.0);       // 暂时先不用clamp容错
        float limitRed = texture2D(s_textureLimitArea, v_texcoordSrc).r;
        if (u_reverseLimitArea == 1) {
            limitRed = 1.0 - limitRed;
        }
        tempColor = tempColor * limitRed;
    #endif
    result = clamp(min(1.0, lastColor + tempColor), 0.0, max(lastColor, u_maxValue));
#elif defined(BlendMode_SimpleSub)
    #if defined(HasLimitAreaWithAlpha)
        // float limitAlpha = clamp(texture2D(s_textureLimitArea, v_texcoordSrc).a, 0.0, 1.0);  // 暂时先不用clamp容错
        float limitAlpha = texture2D(s_textureLimitArea, v_texcoordSrc).a;
        if (u_reverseLimitArea == 1) {
            limitAlpha = 1.0 - limitAlpha;
        }
        tempColor = tempColor * limitAlpha;
    #elif defined(HasLimitAreaWithRed)
        // float limitRed = clamp(texture2D(s_textureLimitArea, v_texcoordSrc).r, 0.0, 1.0);       // 暂时先不用clamp容错
        float limitRed = texture2D(s_textureLimitArea, v_texcoordSrc).r;
        if (u_reverseLimitArea == 1) {
            limitRed = 1.0 - limitRed;
        }
        tempColor = tempColor * limitRed;
    #endif
    result = max(0.0, lastColor - tempColor) + u_maxValue * 1e-6;
#elif defined(BlendMode_Add)
    temp = clamp(min(1.0, lastColor + tempColor) - lastColor, 0.0, u_maxValue);
    result = clamp(lastColor + temp, lastColor, 1.0);
#elif defined(BlendMode_Sub)
    temp = clamp(lastColor - max(0.0, lastColor - tempColor), 0.0, u_maxValue);
    result = clamp(lastColor - temp, 0.0, lastColor);
#elif defined(LocalTuning_Add)
    result = clamp(lastColor + tempColor * (1.0 - lastColor), 0.0, max(lastColor, u_maxValue));
#elif defined(LocalTuning_Sub)
    result = clamp(max(0.0, lastColor - tempColor), min(lastColor, 1.0 - u_maxValue), 1.0);
#elif defined(LrLocalTuning_Add)
    if (tempColor > 0.0)
    {
        if (lastColor >= u_maxValue)
        {
            result = max(u_maxValue, lastColor - tempColor * (lastColor - u_maxValue));
        }
        else
        {
            result = min(u_maxValue, lastColor + tempColor * (u_maxValue - lastColor));
        }
    }
    else
    {
        result = lastColor;
    }
#endif
    gl_FragColor = vec4(result, 0.0, 0.0, 1.0 + forceUseToAvoidOptimization);
}
