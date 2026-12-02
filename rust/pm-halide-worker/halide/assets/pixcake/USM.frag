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

uniform sampler2D s_texture;       // src
uniform sampler2D s_blurTex;       // 外部预模糊纹理 (大半径 separable blur 结果, 可降采样)
uniform vec2  u_texelSize;         // (1/W, 1/H)
uniform float u_radius;            // Gaussian radius (px), in-shader 路径 1~12.
uniform float u_amount;            // PS USM Amount / 100 (e.g. PS Amount=245% -> u_amount=2.45).
uniform float u_useExternalBlur;   // >0.5 时直接用 s_blurTex 做 blurred, 跳过 in-shader 卷积.

/// Unsharp Mask = src + amount * (src - GaussianBlur(src, radius)).
/// 对应 PS Filter > Sharpen > Unsharp Mask. amount 等同 PS Amount%/100, radius 等同 PS Radius px.
///
/// 两条路径:
///   1. 小半径 (R<=12): in-shader 单 pass 2D Gaussian (kernel up to 25x25), 便宜且精确.
///   2. 大半径 (PS R=150 等): cell 端先用可分离两 pass 高斯 (可降采样) 算出 blurred 纹理,
///      经 s_blurTex 传入, u_useExternalBlur=1 时直接采样, 解除 R<=12 限制.
void main()
{
    vec3 orig    = texture2D(s_texture, v_texcoordOut).rgb;
    vec3 blurred;

    if (u_useExternalBlur > 0.5) {
        blurred = texture2D(s_blurTex, v_texcoordOut).rgb;
    } else {
        int R = int(u_radius + 0.5);
        if (R < 1) R = 1;
        if (R > 12) R = 12;
        float sigma  = float(R);
        float inv2s2 = 1.0 / (2.0 * sigma * sigma);

        vec3 acc = vec3(0.0);
        float wSum = 0.0;
        for (int j = -12; j <= 12; ++j) {
            if (j < -R || j > R) continue;
            for (int i = -12; i <= 12; ++i) {
                if (i < -R || i > R) continue;
                float r2 = float(i * i + j * j);
                if (r2 > float(R * R)) continue;
                float w = exp(-r2 * inv2s2);
                vec3 c = texture2D(s_texture,
                                   v_texcoordOut + vec2(float(i), float(j)) * u_texelSize).rgb;
                acc += c * w;
                wSum += w;
            }
        }
        blurred = acc / wSum;
    }

    vec3 result = orig + u_amount * (orig - blurred);
    float srcA = texture2D(s_texture, v_texcoordOut).a;
    gl_FragColor = vec4(clamp(result, 0.0, 1.0), srcA);
}
