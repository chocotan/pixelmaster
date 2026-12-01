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

uniform sampler2D s_texture;     // 主纹理 (原图)
uniform sampler2D s_tensor;      // 平滑后的 structure tensor (E, Fenc, G, _)

uniform vec2  u_texelSize;       // (1/W, 1/H)
uniform float u_radius;          // 采样基础半径 (像素)
uniform float u_sharpness;       // q 锐度 (8 ~ 18)
uniform float u_alpha;           // 椭圆控制因子,典型 1.0;越大各向异性影响越弱

const int N_SECTORS = 8;

/// @brief Anisotropic Kuwahara filter (Kyprianidis-style).
///
/// 流程:
///   1) decode tensor → eigenvalues + 主方向 (沿等值线)
///   2) 计算 anisotropy A = (λ1-λ2)/(λ1+λ2),椭圆参数 a=α/(α+A), b=(α+A)/α
///   3) 把标准圆形采样区,以等值线方向为长轴,通过 R*S 变换映射成椭圆采样区
///   4) 8 扇区在 *主轴坐标系* 中划分,每扇区算 weighted (mean, variance)
///   5) 输出 ∑ w_i·mean_i / ∑w_i, w_i = 1/(1+std^q)
void main()
{
    // 避免 const 初始化触发 mini 脚本将 2π 改写为 2.*acos(-1.) (GLSL ES 不允许 const = 函数调用).
    float TWO_PI      = 6.2831853;
    float HALF_PI     = 1.5707963;
    float SECTOR_ANGLE = 0.7853982;   // 2π/8 = π/4

    vec4 tEnc = texture2D(s_tensor, v_texcoordOut);
    float E = tEnc.r;
    float F = tEnc.g * 2.0 - 1.0;
    float G = tEnc.b;

    float traceHalf = (E + G) * 0.5;
    float disc = sqrt(max(traceHalf * traceHalf - (E * G - F * F), 0.0));
    float lambda1 = traceHalf + disc;       // 较大特征值
    float lambda2 = traceHalf - disc;       // 较小

    // 梯度方向角 (大特征值方向)
    float gradAngle = 0.5 * atan(2.0 * F, E - G);
    // 等值线方向 (笔触延伸方向) = 梯度方向 + π/2
    float edgeAngle = gradAngle + HALF_PI;

    // 各向异性 A ∈ [0,1]
    float A = (lambda1 + lambda2 > 1e-6) ? (lambda1 - lambda2) / (lambda1 + lambda2) : 0.0;

    float alpha = max(u_alpha, 1e-3);
    float aAxis = alpha / (alpha + A);            // 沿梯度方向 (压窄)
    float bAxis = (alpha + A) / alpha;            // 沿等值线方向 (拉长)

    // 变换矩阵:把标准 (i,j) 旋转到主坐标系,再椭圆缩放,再投回屏幕
    float ce = cos(edgeAngle);
    float se = sin(edgeAngle);
    // R (世界→主) 和 S (椭圆缩放),最终 transform = R^T * S 让标准坐标→屏幕偏移
    // 等价写法:屏幕偏移 = (i * bAxis * edgeDir + j * aAxis * gradDir)
    vec2 edgeDir = vec2( ce,  se);
    vec2 gradDir = vec2(-se,  ce);   // 等值线的法向 (≈ 梯度方向)

    vec3 m[N_SECTORS];
    vec3 s2[N_SECTORS];
    float wSum[N_SECTORS];
    for (int k = 0; k < N_SECTORS; ++k) {
        m[k]    = vec3(0.0);
        s2[k]   = vec3(0.0);
        wSum[k] = 0.0;
    }

    int radius = int(u_radius + 0.5);
    if (radius < 1)  radius = 1;
    if (radius > 12) radius = 12;
    float fr = float(radius);
    float sigma2 = fr * fr * 0.25;

    for (int j = -12; j <= 12; ++j) {
        if (j < -radius || j > radius) continue;
        for (int i = -12; i <= 12; ++i) {
            if (i < -radius || i > radius) continue;
            vec2 local = vec2(float(i), float(j));
            float r2 = dot(local, local);
            if (r2 > fr * fr) continue;

            // 扇区:在主坐标系下按 local 的角度判定
            float ang = atan(local.y, local.x);
            if (ang < 0.0) ang += TWO_PI;
            int sec = int(floor(ang / SECTOR_ANGLE));
            if (sec >= N_SECTORS) sec = N_SECTORS - 1;

            // 屏幕偏移 = i * bAxis * edgeDir + j * aAxis * gradDir
            vec2 screenOff = (local.x * bAxis) * edgeDir + (local.y * aAxis) * gradDir;
            vec3 c = texture2D(s_texture, v_texcoordOut + screenOff * u_texelSize).rgb;

            float w = exp(-r2 / (2.0 * sigma2));

            for (int k = 0; k < N_SECTORS; ++k) {
                if (k == sec) {
                    m[k]    += c * w;
                    s2[k]   += c * c * w;
                    wSum[k] += w;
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
        vec3 var  = max(s2[k] / wSum[k] - mean * mean, vec3(0.0));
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
