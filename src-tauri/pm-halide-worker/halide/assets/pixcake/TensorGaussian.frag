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

uniform sampler2D s_texture;     // structure tensor (E, Fenc, G, _)
uniform vec2 u_texelSize;
uniform float u_sigma;           // 模糊半径 (σ);典型 2.0 ~ 4.0

/// 9x9 高斯模糊 structure tensor (decode F→[-1,1] 平均后再 encode 回去)
void main()
{
    const int R = 4;             // 半径 4 → 9x9 kernel
    float sigma = max(u_sigma, 0.5);
    float inv2s2 = 1.0 / (2.0 * sigma * sigma);

    vec3 acc = vec3(0.0);
    float wSum = 0.0;
    for (int j = -R; j <= R; ++j) {
        for (int i = -R; i <= R; ++i) {
            float r2 = float(i * i + j * j);
            float w = exp(-r2 * inv2s2);

            vec4 t = texture2D(s_texture,
                               v_texcoordOut + vec2(float(i), float(j)) * u_texelSize);
            // decode F
            float F = t.g * 2.0 - 1.0;
            acc += vec3(t.r, F, t.b) * w;
            wSum += w;
        }
    }

    vec3 avg = acc / wSum;
    gl_FragColor = vec4(avg.r, avg.g * 0.5 + 0.5, avg.b, 1.0);
}
