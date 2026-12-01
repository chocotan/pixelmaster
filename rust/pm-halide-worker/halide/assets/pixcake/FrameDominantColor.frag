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
uniform sampler2D s_texture;

const int SAMPLE_COUNT = 24;

/// 主导色提取：在 1x1 输出上对源图做 N×N 网格均匀采样，按饱和度+亮度加权。
/// 加权目的：避免大片白/灰背景把主导色拉灰。
void main()
{
    vec3 acc = vec3(0.0);
    float total_w = 0.0;
    float inv = 1.0 / float(SAMPLE_COUNT);
    for (int j = 0; j < SAMPLE_COUNT; j++)
    {
        for (int i = 0; i < SAMPLE_COUNT; i++)
        {
            vec2 uv = (vec2(float(i), float(j)) + 0.5) * inv;
            vec3 c = texture2D(s_texture, uv).rgb;
            float maxc = max(c.r, max(c.g, c.b));
            float minc = min(c.r, min(c.g, c.b));
            float sat = (maxc - minc) / max(maxc, 1e-3);
            /// 中等亮度的彩色像素权重更高，纯白/纯黑/纯灰权重低。
            float lumw = 1.0 - 2.0 * abs(maxc - 0.5);
            lumw = clamp(lumw, 0.0, 1.0);
            float w = (sat * 1.5 + 0.05) * (lumw * 0.5 + 0.5);
            acc += c * w;
            total_w += w;
        }
    }
    gl_FragColor = vec4(acc / max(total_w, 1e-4), 1.0);
}
