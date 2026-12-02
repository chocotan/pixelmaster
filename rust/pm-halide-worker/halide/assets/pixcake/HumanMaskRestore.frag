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

// 配合 Basic.vert 使用 (varying 名为 v_texcoordOut)
varying vec2 v_texcoordOut;
uniform sampler2D s_texture;   // 干净画布(原图)
uniform sampler2D s_mask;      // 人体主体 mask, 人体处为白(取 R 通道)

void main()
{
    vec4 base = texture2D(s_texture, v_texcoordOut);
    float m = texture2D(s_mask, v_texcoordOut).r;
    // 输出原图颜色, alpha = 原图 alpha * 人体 mask。
    // 用 source-over 混合: 人体处(m=1)把原图人体盖回最上层(裁掉压在人体上的放大窗像素),
    // 非人体处(m=0)alpha=0 不改变已画好的放大窗。
    gl_FragColor = vec4(base.rgb, base.a * m);
}
