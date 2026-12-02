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
uniform float u_threshold;                // 阈值
uniform float u_thresholdSmooth;          // 阈值平滑系数
uniform int   u_gamma;                    // 是否启用 Gamma 校正
uniform float u_gammaValue;               // Gamma 值

void main()
{
    vec4 src_color = texture2D(s_texture, v_texcoord);

    if (src_color.r < u_threshold) {
        src_color.r = ((src_color.r / u_threshold) * src_color.r) * u_thresholdSmooth;
    }
    if (src_color.g < u_threshold) {
        src_color.g = ((src_color.g / u_threshold) * src_color.g) * u_thresholdSmooth;
    }
    if (src_color.b < u_threshold) {
        src_color.b = ((src_color.b / u_threshold) * src_color.b) * u_thresholdSmooth;
    }

    if (u_gamma == 1) {
        src_color = pow(src_color, vec4(u_gammaValue));
    }

    gl_FragColor = src_color;
}