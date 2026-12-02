#ifdef GL_ES//for discriminate GLES & GL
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
uniform sampler2D s_texture;
uniform float u_thresholdLow;             // 低阈值
uniform float u_thresholdHigh;            // 高阈值

float HardThreshold(float value, float low, float high) {
    if (value <= low || value > high) {
        value = 0.0;
    } else {
        value = (value - low) / max(1.0 - low, 1e-6);
    }
    return value;
}

void main()
{
    vec4 src_color = texture2D(s_texture, v_texcoord);
    float r = HardThreshold(src_color.r, u_thresholdLow, u_thresholdHigh);
    float g = HardThreshold(src_color.g, u_thresholdLow, u_thresholdHigh);
    float b = HardThreshold(src_color.b, u_thresholdLow, u_thresholdHigh);
    float sumOriginal = max(src_color.r + src_color.g + src_color.b, 1e-6);
    float sumThreshold = r + g + b;
    src_color.rgb *= sumThreshold / sumOriginal;
    gl_FragColor = src_color;
}