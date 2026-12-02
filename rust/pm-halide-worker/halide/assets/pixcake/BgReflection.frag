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
uniform sampler2D reflectionMaskTexture;
uniform sampler2D reflectionTexture;

uniform float beginY;
uniform float endY;
uniform float alpha;
uniform float graduality;

void main()
{
    // step 0 prepare reflection
    vec4 maskAlpha = texture2D(reflectionMaskTexture, v_texcoordSrc).r;
    vec4 reflection = texture2D(reflectionTexture, v_texcoordSrc);

    float gradAlpha = 1.0;
    if (graduality > 0.0) {
        // 归一化到固定值域
        float transYNorm = clamp((v_texcoordSrc.y - beginY) / max(1e-5, endY - beginY), 0.0, 1.0);
        float filpY = transYNorm * 0.5 + 0.25;
        float halfY = 1.0 - graduality * 0.8;
        float curve = min(1.0, pow(filpY / max(1e-5, halfY), 1.0/2.2));
        float gradientRatio = mix(graduality, 1.0, curve);
        gradAlpha = (1.0 - gradientRatio) * 4.0;
    }



    float resultAlpha = clamp(gradAlpha, 0.0, 1.0) * alpha * maskAlpha * reflection.a;
    gl_FragColor = vec4(reflection.rgb, resultAlpha);
}