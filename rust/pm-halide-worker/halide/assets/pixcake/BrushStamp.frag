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
varying vec2 v_canvasUvOut;
varying vec2 v_fragUvOut;
varying vec4 v_colorOut;

uniform sampler2D s_brush_stamp;
uniform sampler2D s_src_color;
uniform sampler2D s_face_mask;       // 人脸权重 mask (r: 1 = 正常画, 0 = 完全屏蔽), 由 FaceMaskWeight 生成, 已含羽化/反转/透明度
uniform int   u_useFaceMask;         // 0/1

void main()
{
    vec4 stamp = texture2D(s_brush_stamp, v_texcoordOut);
    vec4 srcColor = texture2D(s_src_color, v_canvasUvOut);

    // 颜色来自底图采样;v_colorOut.rgb 作为可选的染色叠加 (v_colorOut.rgb 默认为 1)
    vec3 rgb = srcColor.rgb * v_colorOut.rgb;
    // 底图该处透明时 (srcColor.a==0) 不留下不透明像素, 保护透明背景
    float a = stamp.a * v_colorOut.a * srcColor.a;

    // 人脸权重 mask: 按片元位置采样
    if (u_useFaceMask == 1) {
        a *= texture2D(s_face_mask, v_fragUvOut).r;
    }
    gl_FragColor = vec4(rgb, a);
}
