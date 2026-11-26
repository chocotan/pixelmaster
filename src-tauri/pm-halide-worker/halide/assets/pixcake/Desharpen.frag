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

uniform sampler2D s_texture;
uniform vec2  u_texelSize;     // (1/W, 1/H)
uniform float u_radius;        // 高频提取半径 (像素), 1~8
uniform float u_amount;        // 0~1, 0=原图, 1=完全去锐化

/// Desharpen (反锐化): 提取高频 -> 模糊高频 -> 叠加回去.
///   B  = Blur(orig, σ)
///   H  = orig - B            (高频)
///   H' = Blur(H, σ)          (模糊后的高频)
///   result = orig - H + H' = B + H'
/// 由高斯卷积合成恒等式 Blur(Blur(σ), σ) == Blur(σ√2):
///   H' = Blur(σ)(orig) - Blur(σ√2)(orig) = B - B2
///   result = 2*B - B2
/// 即用核 K = 2*G(σ) - G(σ√2) 单 pass 卷积原图.
void main()
{
    int R = int(u_radius + 0.5);
    if (R < 1) R = 1;
    if (R > 8) R = 8;
    float sigma1 = float(R);
    float sigma2 = sigma1 * 1.41421356;       // σ√2
    float inv2s1 = 1.0 / (2.0 * sigma1 * sigma1);
    float inv2s2 = 1.0 / (2.0 * sigma2 * sigma2);
    float r1sq   = float(R * R);
    float r2sq   = 2.0 * float(R * R);        // σ√2 的圆形截断半径平方

    vec3 sum1 = vec3(0.0);
    vec3 sum2 = vec3(0.0);
    float w1Sum = 0.0;
    float w2Sum = 0.0;
    for (int j = -12; j <= 12; ++j) {
        for (int i = -12; i <= 12; ++i) {
            float r2 = float(i * i + j * j);
            float w1 = (r2 > r1sq) ? 0.0 : exp(-r2 * inv2s1);
            float w2 = (r2 > r2sq) ? 0.0 : exp(-r2 * inv2s2);
            if (w1 + w2 == 0.0) continue;
            vec3 c   = texture2D(s_texture,
                                 v_texcoordOut + vec2(float(i), float(j)) * u_texelSize).rgb;
            sum1    += c * w1;
            sum2    += c * w2;
            w1Sum   += w1;
            w2Sum   += w2;
        }
    }
    vec3 blur1 = sum1 / w1Sum;                // Blur(orig, σ)
    vec3 blur2 = sum2 / w2Sum;                // Blur(orig, σ√2)
    vec3 desh  = 2.0 * blur1 - blur2;         // result = 2*B - B2

    vec3 orig    = texture2D(s_texture, v_texcoordOut).rgb;
    float __srcA = texture2D(s_texture, v_texcoordOut).a;
    vec3 result  = mix(orig, desh, u_amount);
    gl_FragColor = vec4(result, __srcA);
}
