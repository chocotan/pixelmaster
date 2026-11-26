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

varying vec2 v_texcoord;
uniform sampler2D s_texture;
uniform sampler2D s_mask;
uniform float u_shift;      // 水平偏移量，归一化坐标 [0, 1]
uniform float u_height;     // 图片高度（像素）
uniform float u_fade;       // 白色区域的减淡值 [0, 1]，0=完全不偏移，1=完全偏移

void main()
{
    vec2 uv = v_texcoord;

    // 根据像素行号判断奇偶行
    float row = floor(uv.y * u_height);
    float isOdd = mod(row, 2.0);

    // mask: 黑色(0)=全部偏移, 白色(1)=减淡偏移
    vec4 mask_color = texture2D(s_mask, v_texcoord);
    float maskVal = clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
    float factor = mix(1.0, u_fade, maskVal);

    // 奇数行向右偏移，偶数行向左偏移
    float offset = mix(-u_shift, u_shift, isOdd) * factor;
    uv.x = clamp(uv.x + offset, 0.0, 1.0);

    gl_FragColor = texture2D(s_texture, uv);
}