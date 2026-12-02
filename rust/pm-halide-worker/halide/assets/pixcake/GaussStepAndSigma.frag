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

uniform float u_sample;                 // 高斯模糊的最大采样次数
uniform float u_sigma;                  // 高斯模糊的标准差
uniform vec2 u_step;                   // 方向采样步长
#ifdef USEEXPOSURE
uniform float u_exposure;
#endif

float GaussianWeight(float offset, float sigma) {
    return exp(-0.5 * offset * offset / (sigma * sigma));
}

void main()
{
    vec4 src_color = texture2D(s_texture, v_texcoord);
    float weightSum = GaussianWeight(0.0, u_sigma);
    vec4 blurColor = src_color * weightSum;
    for (int i = 1; i <= 100; i++)
    {
        float offsetIndex = float(i);
        // 用 fract 平滑边界, 避免 u_sample 跨整数时模糊量突变(横图拖滑杆跳变的根因).
        //   offsetIndex <= floor(u_sample)        → boundary_w = 1.0 (满权重)
        //   offsetIndex == floor(u_sample) + 1    → boundary_w = fract(u_sample) (淡入)
        //   offsetIndex >  ceil(u_sample)         → boundary_w = 0, break
        float boundary_w = clamp(u_sample - offsetIndex + 1.0, 0.0, 1.0);
        if (boundary_w <= 0.0)
            break;
        vec2 offset = offsetIndex * u_step;
        float weight = GaussianWeight(length(offset), u_sigma) * boundary_w;
        vec2 sampleUV = v_texcoord;
        sampleUV = v_texcoord - offset;

        blurColor += texture2D(s_texture, sampleUV) * weight;
        weightSum += weight;

        sampleUV = v_texcoord;
        sampleUV = v_texcoord + offset;

        blurColor += texture2D(s_texture, sampleUV) * weight;
        weightSum += weight;
    }
    blurColor /= weightSum;
#ifdef USEEXPOSURE
    blurColor *= u_exposure;
#endif
    /// alpha 也参与高斯加权: 保留原图的透明度，避免对带透明通道的图像把背景"补成"不透明。
    gl_FragColor = blurColor;
}