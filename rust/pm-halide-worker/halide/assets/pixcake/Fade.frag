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

// 褪色强度 0~1
uniform float u_fade;

void main()
{
    vec4 color = texture2D(s_texture, v_texcoord);
    vec3 x = color.rgb;

    // 满强度褪色曲线: 端点 y(0)=0.24(抬黑位), y(1)=0.885(压白位), y'(0)=0, y'(1)=0.42 的 Hermite 三次曲线,
    // 展开为 -0.87x^3 + 1.515x^2 + 0.24, 在 [0,1] 上单调, 中间调基本不动; 直接作用于 gamma 编码值
    vec3 curve = (-0.87 * x + 1.515) * x * x + 0.24;
    // 按强度与原图混合, alpha 不变
    gl_FragColor = vec4(mix(x, curve, u_fade), color.a);
}
