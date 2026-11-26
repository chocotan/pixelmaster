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
uniform sampler2D s_texture;       /// 原图
uniform sampler2D s_frame;         /// 画框灰度图（含 alpha）
uniform sampler2D s_dominant;      /// 1x1 主导色
uniform float u_hue_range;         /// 色相铺开幅度 [0,1]
uniform float u_saturation_scale;  /// 饱和度增益
uniform float u_opacity;           /// 画框整体不透明度
uniform vec2 u_frame_uv_scale;     /// 画框采样 UV 缩放
uniform vec2 u_frame_uv_offset;    /// 画框采样 UV 偏移
uniform float u_src_scale;         /// 原图缩放（>1 放大）
uniform vec2 u_src_offset;         /// 原图平移（画布单位，正向右/下）

vec3 rgb2hsv(vec3 c)
{
    vec4 K = vec4(0.0, -1.0 / 3.0, 2.0 / 3.0, -1.0);
    vec4 p = mix(vec4(c.bg, K.wz), vec4(c.gb, K.xy), step(c.b, c.g));
    vec4 q = mix(vec4(p.xyw, c.r), vec4(c.r, p.yzx), step(p.x, c.r));
    float d = q.x - min(q.w, q.y);
    float e = 1.0e-10;
    return vec3(abs(q.z + (q.w - q.y) / (6.0 * d + e)), d / (q.x + e), q.x);
}

vec3 hsv2rgb(vec3 c)
{
    vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
    vec3 p = abs(fract(c.xxx + K.xyz) * 6.0 - K.www);
    return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0, 1.0), c.y);
}

void main()
{
    /// 主导色仍然从未变换的原图统计（避免缩放/平移影响主色）
    vec3 dom = texture2D(s_dominant, vec2(0.5, 0.5)).rgb;

    /// 按 UV scale/offset 映射画框：(v - offset) / scale；落在 [0,1] 外画框不可见。
    vec2 frame_uv = (v_texcoordOut - u_frame_uv_offset) / u_frame_uv_scale;
    vec2 frame_in = step(0.0, frame_uv) * step(frame_uv, vec2(1.0));
    float frame_mask = frame_in.x * frame_in.y;
    vec4 frame = texture2D(s_frame, clamp(frame_uv, 0.0, 1.0));
    frame.a *= frame_mask;

    /// 原图缩放 / 平移：以画布中心为锚点，scale>1 放大，offset 正向 = 图右下移。
    vec2 src_uv = (v_texcoordOut - 0.5 - u_src_offset) / max(u_src_scale, 1e-3) + 0.5;
    vec2 src_in = step(0.0, src_uv) * step(src_uv, vec2(1.0));
    float src_mask = src_in.x * src_in.y;
    vec4 src = texture2D(s_texture, clamp(src_uv, 0.0, 1.0));
    /// 越界的部分置黑（避免 wrap 重复）
    src.rgb *= src_mask;

    vec3 dom_hsv = rgb2hsv(dom);

    /// UV 对角向变化，产生 ±u_hue_range/2 的色相平滑过渡。
    float t = (v_texcoordOut.x + v_texcoordOut.y) * 0.5;
    float hue_offset = (t - 0.5) * u_hue_range;
    float hue = fract(dom_hsv.x + hue_offset);

    /// 饱和度兜底：极低饱和度的主导色（接近灰）也保证有一定上色
    float sat = clamp(max(dom_hsv.y, 0.35) * u_saturation_scale, 0.0, 1.0);

    /// 画框是灰度图，三通道一致；取 R 作为 V。
    float v = frame.r;
    vec3 tinted = hsv2rgb(vec3(hue, sat, v));

    /// 画框区域内：用画框 alpha 在原图与染色画框间过渡。
    float a = clamp(frame.a * u_opacity, 0.0, 1.0);
    vec3 inside = mix(src.rgb, tinted, a);

    /// 画框区域外：黑色背景，原图不显示。
    vec3 final_rgb = inside * frame_mask;
    /// alpha 取原图该像素 alpha：透明背景(alpha=0)不被填成不透明黑色，保持直通透明度。
    float src_alpha = texture2D(s_texture, v_texcoordOut).a;
    gl_FragColor = vec4(final_rgb, src_alpha);
}
