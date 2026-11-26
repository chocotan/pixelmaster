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

uniform sampler2D s_texture;
varying vec2 v_texcoord;

/// 沿滤波方向的单纹素偏移: 纵向 pass 传 (0, 1/h), 横向 pass 传 (1/w, 0)
uniform vec2 u_step;
uniform float u_weight0;
uniform float u_weight1;

/// 可分离 3-tap 高斯 (边界依赖纹理 CLAMP_TO_EDGE, 与 CPU 版的 replicate 边界一致)
void main()
{
    float center_val = texture2D(s_texture, v_texcoord).r;
    float prev_val = texture2D(s_texture, v_texcoord - u_step).r;
    float next_val = texture2D(s_texture, v_texcoord + u_step).r;
    float res_val = center_val * u_weight0 + (prev_val + next_val) * u_weight1;
    gl_FragColor = vec4(res_val, 0.0, 0.0, 1.0);
}
