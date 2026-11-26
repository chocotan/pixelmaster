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

uniform vec2 u_coord_offset;
/// 输入是否已为预乘 alpha: 0=直通 alpha(降采样链第一级), 1=预乘(后续级)
uniform float u_src_premult;

/**
 * 2x2 盒式降采样, 输出为预乘 alpha。
 * 直通 alpha 输入先预乘(rgb*a)再平均; 预乘输入直接平均。
 * 预乘域中的平均/双线性插值不会把透明区的 RGB(常为白色)混进半透明边缘,
 * 从而避免贴纸缩小后轮廓上出现白边; 合成 shader 采样后再除以 alpha 还原颜色。
 */
void main()
{
    vec4 c0 = texture2D(s_texture, v_texcoord + vec2(-u_coord_offset.x, -u_coord_offset.y));
    vec4 c1 = texture2D(s_texture, v_texcoord + vec2( u_coord_offset.x, -u_coord_offset.y));
    vec4 c2 = texture2D(s_texture, v_texcoord + vec2(-u_coord_offset.x,  u_coord_offset.y));
    vec4 c3 = texture2D(s_texture, v_texcoord + vec2( u_coord_offset.x,  u_coord_offset.y));

    float w0 = mix(c0.a, 1.0, u_src_premult);
    float w1 = mix(c1.a, 1.0, u_src_premult);
    float w2 = mix(c2.a, 1.0, u_src_premult);
    float w3 = mix(c3.a, 1.0, u_src_premult);

    vec3 premult_rgb = 0.25 * (c0.rgb * w0 + c1.rgb * w1 + c2.rgb * w2 + c3.rgb * w3);
    float mean_alpha = 0.25 * (c0.a + c1.a + c2.a + c3.a);
    gl_FragColor = vec4(premult_rgb, mean_alpha);
}
