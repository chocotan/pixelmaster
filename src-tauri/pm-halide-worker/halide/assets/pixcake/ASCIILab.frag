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
uniform sampler2D s_char_atlas;

uniform vec2 u_canvas_size;
uniform float u_font_size;
uniform float u_stride;
uniform float u_char_count;
uniform float u_contrast;
uniform float u_img_color_mix;
uniform float u_ascii_opacity;
uniform float u_img_opacity;
uniform float u_mapping_mode;   // 0=bright-dense, 1=dark-dense, 2=edge, 3=scatter
uniform float u_overlay_mode;   // 0=overlay, 1=replace, 2=compare, 3=invert
uniform vec3 u_ascii_color;
uniform float u_degree;

const vec3 LUMA_COEF = vec3(0.299, 0.587, 0.114);
// 最多向"前一次绘制"方向回溯 cell, 支持 fontPx 最多 (K_VERT+1)*stride 的纵向字形重叠,
// 以及 glyphWPx 最多 (K_HORIZ+1)*stride 的横向字形重叠. 当 fontPx/stride 较小时, 内层
// gl 边界检查会立即 continue, 大循环仅有少量 ALU 开销.
const int K_VERT = 11;
const int K_HORIZ = 5;

float sampleLuma(vec2 uv)
{
    return dot(texture2D(s_texture, clamp(uv, vec2(0.0), vec2(1.0))).rgb, LUMA_COEF);
}

float hash21(vec2 p)
{
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

void main()
{
    vec4 origSample = texture2D(s_texture, v_texcoord);
    vec3 origRGB = origSample.rgb;

    float stridePx = max(2.0, u_stride);
    float fontPx = max(4.0, u_font_size);
    // atlas 每个字符槽位为 32×64(宽:高 = 0.5), advance 与之对齐避免字符被横向拉伸;
    // 这比 IBM Plex Mono 的实际 0.6 advance 略窄, 换得字形不失真.
    float fGlyphAdvance = 0.5;
    float glyphWPx = fontPx * fGlyphAdvance;

    vec2 ownOrigin = floor(gl_FragCoord.xy / stridePx) * stridePx;

    // 以 canvas2d 反向绘制顺序(own=last drawn 先查, 再回溯邻居)遍历 K×K cell.
    // dy / dx 增大 = 回溯到更早绘制的 cell. 首个产生非零字形掩码的 cell 胜出.
    vec3 finalCharRGB = vec3(0.0);
    vec3 finalSrcRGB = origRGB;
    float finalCharMask = 0.0;
    float found = 0.0;

    for (int dy = 0; dy <= K_VERT; dy++)
    {
        if (found > 0.5) continue;
        // 候选 cell 的字形顶部已在 fragment 之下, 后续更大的 dy 也不会覆盖此片段.
        if (float(dy) * stridePx >= fontPx) continue;
        for (int dx = 0; dx <= K_HORIZ; dx++)
        {
            if (found > 0.5) continue;
            if (float(dx) * stridePx >= glyphWPx) continue;

            vec2 candOrigin = ownOrigin - vec2(float(dx), float(dy)) * stridePx;
            if (candOrigin.x < -stridePx || candOrigin.y < -stridePx) continue;

            // 片段是否落在此候选 cell 的字形框内(左上角锚点, 宽 glyphWPx × 高 fontPx).
            vec2 gl;
            gl.x = (gl_FragCoord.x - candOrigin.x) / max(glyphWPx, 0.0001);
            gl.y = (gl_FragCoord.y - candOrigin.y) / max(fontPx, 0.0001);
            if (gl.x < 0.0 || gl.x > 1.0 || gl.y < 0.0 || gl.y > 1.0) continue;

            // 候选 cell 的中心像素采样.
            vec2 candCenterPx = candOrigin + floor(stridePx * 0.5) + vec2(0.5);
            vec2 candCenterUV = candCenterPx / u_canvas_size;
            vec3 candSrcRGB = texture2D(s_texture, clamp(candCenterUV, vec2(0.0), vec2(1.0))).rgb;
            float candLuma = dot(candSrcRGB, LUMA_COEF);
            float candLAdj = clamp((candLuma - 0.5) * u_contrast + 0.5, 0.0, 1.0);

            float candIdx = 0.0;
            float candSkip = 0.0;
            if (u_mapping_mode < 0.5)
            {
                candIdx = floor(candLAdj * (u_char_count - 1.0));
            }
            else if (u_mapping_mode < 1.5)
            {
                candIdx = floor((1.0 - candLAdj) * (u_char_count - 1.0));
            }
            else if (u_mapping_mode < 2.5)
            {
                // Sobel 偏移按 stride 的固定比例缩放(而不是 1 texel), 让边缘模式在不同分辨率下结果一致.
                float edgePx = max(1.0, stridePx * 0.125);
                vec2 ts = vec2(edgePx) / u_canvas_size;
                float l_tl = sampleLuma(candCenterUV + vec2(-ts.x, -ts.y));
                float l_t  = sampleLuma(candCenterUV + vec2(   0.0, -ts.y));
                float l_tr = sampleLuma(candCenterUV + vec2( ts.x, -ts.y));
                float l_l  = sampleLuma(candCenterUV + vec2(-ts.x,   0.0));
                float l_r  = sampleLuma(candCenterUV + vec2( ts.x,   0.0));
                float l_bl = sampleLuma(candCenterUV + vec2(-ts.x,  ts.y));
                float l_b  = sampleLuma(candCenterUV + vec2(   0.0,  ts.y));
                float l_br = sampleLuma(candCenterUV + vec2( ts.x,  ts.y));
                float gxm = -l_tl - 2.0 * l_l - l_bl + l_tr + 2.0 * l_r + l_br;
                float gym = -l_tl - 2.0 * l_t - l_tr + l_bl + 2.0 * l_b + l_br;
                float edgeMag = clamp(length(vec2(gxm, gym)), 0.0, 1.0);
                candIdx = floor(edgeMag * (u_char_count - 1.0));
                if (candIdx < 1.0) candSkip = 1.0;
            }
            else
            {
                float r1 = hash21(candOrigin);
                float r2 = hash21(candOrigin + vec2(17.1, 33.7));
                if (r1 > candLAdj)
                {
                    candSkip = 1.0;
                }
                else
                {
                    candIdx = 1.0 + floor(r2 * (u_char_count - 1.0));
                }
            }
            candIdx = clamp(candIdx, 0.0, u_char_count - 1.0);

            // invert 模式空格替换为 chars[1].
            if (u_overlay_mode > 2.5 && candIdx < 0.5) candIdx = min(1.0, u_char_count - 1.0);

            // 采样对应字符图集格子.
            vec2 atlasUV = vec2((candIdx + gl.x) / u_char_count, gl.y);
            float mask = texture2D(s_char_atlas, clamp(atlasUV, vec2(0.0), vec2(1.0))).r;
            if (candSkip > 0.5) mask = 0.0;

            if (mask > 0.01)
            {
                finalCharMask = mask;
                finalSrcRGB = candSrcRGB;
                found = 1.0;
            }
        }
    }

    // ---- 字符颜色:tint 与源像素线性混合, invert 模式直接用源色 ----
    vec3 baseTint = u_ascii_color;
    vec3 charRGB;
    if (u_overlay_mode > 2.5)
    {
        charRGB = finalSrcRGB;
    }
    else
    {
        charRGB = mix(baseTint, finalSrcRGB, clamp(u_img_color_mix, 0.0, 1.0));
    }

    // ---- 底图层 ----
    vec3 bgRGB;
    if (u_overlay_mode < 0.5 || (u_overlay_mode >= 1.5 && u_overlay_mode < 2.5))
    {
        // overlay / compare
        bgRGB = mix(vec3(0.0), origRGB, u_img_opacity);
    }
    else
    {
        // replace / invert
        bgRGB = vec3(0.0);
    }

    float alpha = clamp(finalCharMask * u_ascii_opacity, 0.0, 1.0);
    vec3 finalColor = mix(bgRGB, charRGB, alpha);

    gl_FragColor = vec4(mix(origRGB, finalColor, u_degree), origSample.a);
}
