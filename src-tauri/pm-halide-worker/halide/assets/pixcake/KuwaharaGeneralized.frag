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
uniform float u_radius;        // 采样半径 (像素)
uniform float u_sharpness;     // q 锐度 (8.0 ~ 18.0,越大越锐)

const int N_SECTORS = 8;

/// @brief Generalized 8-sector Kuwahara filter
///
/// 在以当前像素为中心、半径 u_radius 的圆盘内,把样本按角度归到 8 个扇区,
/// 每扇区算高斯加权的 (mean, mean^2),进而算 variance。
/// 输出:对所有扇区按 w_i = 1 / (1 + std_i^q) 归一化加权。
/// std_i 越小 (扇区内越平坦) 权重越大,产生明显的色块边界 → 油画/抽象画感.
void main()
{
    // 避免 const 初始化触发 mini 脚本将 2π 改写为 2.*acos(-1.) (GLSL ES 不允许 const = 函数调用).
    float TWO_PI       = 6.2831853;
    float SECTOR_ANGLE = 0.7853982;   // 2π/8 = π/4

    vec3 m[N_SECTORS];
    vec3 s[N_SECTORS];
    for (int k = 0; k < N_SECTORS; ++k) {
        m[k] = vec3(0.0);
        s[k] = vec3(0.0);
    }
    float wSum[N_SECTORS];
    for (int k = 0; k < N_SECTORS; ++k) {
        wSum[k] = 0.0;
    }

    int radius = int(u_radius + 0.5);
    if (radius < 1) radius = 1;
    if (radius > 12) radius = 12;   // shader 端硬上限,避免循环展开过大

    float sigma2 = float(radius) * float(radius) * 0.25; // 高斯方差

    for (int j = -12; j <= 12; ++j) {
        if (j < -radius || j > radius) continue;
        for (int i = -12; i <= 12; ++i) {
            if (i < -radius || i > radius) continue;
            float di = float(i);
            float dj = float(j);
            float r2 = di * di + dj * dj;
            float fr = float(radius);
            if (r2 > fr * fr) continue;

            vec3 c = texture2D(s_texture, v_texcoordOut + vec2(di, dj) * u_texelSize).rgb;

            float w = exp(-r2 / (2.0 * sigma2));

            // 取样点角度,归到 [0, 2π)
            float ang = atan(dj, di);
            if (ang < 0.0) ang += TWO_PI;
            // 落入哪个扇区
            int sec = int(floor(ang / SECTOR_ANGLE));
            if (sec >= N_SECTORS) sec = N_SECTORS - 1;

            // GLSL 1.0 不能用变量索引数组的方便方式,这里用 if 链
            for (int k = 0; k < N_SECTORS; ++k) {
                if (k == sec) {
                    m[k]     += c * w;
                    s[k]     += c * c * w;
                    wSum[k]  += w;
                    break;
                }
            }
        }
    }

    vec3 resultColor = vec3(0.0);
    float weightAcc  = 0.0;
    for (int k = 0; k < N_SECTORS; ++k) {
        if (wSum[k] <= 0.0) continue;
        vec3 mean = m[k] / wSum[k];
        vec3 var  = max(s[k] / wSum[k] - mean * mean, vec3(0.0));
        // 用三通道方差的平均作为该扇区的标量 std
        float std = sqrt(var.r + var.g + var.b);
        float w   = 1.0 / (1.0 + pow(std, u_sharpness));
        resultColor += mean * w;
        weightAcc   += w;
    }

    if (weightAcc > 0.0) {
        resultColor /= weightAcc;
    } else {
        resultColor = texture2D(s_texture, v_texcoordOut).rgb;
    }

    float srcA = texture2D(s_texture, v_texcoordOut).a;
    gl_FragColor = vec4(resultColor, srcA);
}
