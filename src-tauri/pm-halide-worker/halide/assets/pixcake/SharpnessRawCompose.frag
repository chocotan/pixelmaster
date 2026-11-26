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
uniform sampler2D s_y_texture;
uniform sampler2D s_b1_texture;
uniform sampler2D s_b2_texture;
varying vec2 v_texcoord;

/// 参数均已按 TSRE 的 16bit 定点域除以 65535 归一化, 见 EffectSharpnessRawCell
uniform float u_b1_param;
uniform float u_b2_param;
uniform float u_db_factor;
uniform float u_db_detail;
uniform float u_threshold;
uniform float u_db_strength;

/// DetailBoost 合成: 由于 YUV->RGB 中 Y 的系数为 1, 亮度增量可直接加到 RGB 三通道
void main()
{
    vec4 src_color = texture2D(s_texture, v_texcoord);
    float y_val = texture2D(s_y_texture, v_texcoord).r;
    float b1_val = texture2D(s_b1_texture, v_texcoord).r;
    float b2_val = texture2D(s_b2_texture, v_texcoord).r;

    float d1_val = y_val - b1_val;
    float d2_val = y_val - b2_val;
    float detail_val = sign(d1_val) * min(abs(d1_val), u_db_factor) / u_db_factor * u_db_detail;
    float detail = (d1_val * u_b1_param + d2_val * u_b2_param + detail_val) * 0.25;
    detail = clamp(detail, -u_threshold, u_threshold) * u_db_strength;

    /// 与 CPU 版一致: 先在亮度域饱和 (clamp16(y + detail)), 实际生效的增量受亮度余量限制,
    /// 否则暗部大负增量/亮部大正增量下 GPU 会比 CPU 多减/多加
    float applied_detail = clamp(y_val + detail, 0.0, 1.0) - y_val;

    vec3 res_color = clamp(src_color.rgb + applied_detail, 0.0, 1.0);
    gl_FragColor = vec4(res_color, src_color.a);
}
