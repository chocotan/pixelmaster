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
uniform float value;      // 反向强度 0~1
uniform float boundary;   // 凹/凸分界(归一化半径 0~1)
uniform vec2  u_center;   // 形变中心(纹理坐标)

// 反向鱼眼：中心向内凹、四周向外凸的 S 形畸变，铺满整张画面(含四角)，凹/凸分界为【椭圆形】。
// 归一化半径用【外接半径】= 中心到最远画面角的距离：等距线在纹理坐标里是圆，映射到矩形画面上
// 自然呈与画面同比例的椭圆，且覆盖到四角 => 形变铺满全图、四角参与且不冻住。
// 不越界做法：把 boundary 滑杆 0~1 线性映射到 0~safeMax(safeMax=dmin/R 即"分界椭圆内切画面")，
// 滑杆全程有效、最大(=1)恰好到内切椭圆；中边永远落在凸区(采样内收)、不被凹区外推推出画面 => 不露透明、不需 clamp。
void main() {
    vec2  dir  = v_texcoord - u_center;
    float dist = length(dir);

    vec4 srcColor = texture2D(s_texture, v_texcoord);
    if (value < 0.001 || dist < 0.0001) {
        gl_FragColor = srcColor;
        return;
    }

    // 外接半径：中心到最远画面角(x 取 max(cx,1-cx)，y 取 max(cy,1-cy))的距离
    vec2  far = vec2(max(u_center.x, 1.0 - u_center.x), max(u_center.y, 1.0 - u_center.y));
    float R   = length(far);
    if (R < 0.0001) {
        gl_FragColor = srcColor;
        return;
    }

    float t = clamp(dist / R, 0.0, 1.0);      // 归一化半径 0~1, 等值线为椭圆

    // boundary 滑杆 0~1 线性映射到 0~safeMax：dmin=中心到最近边距离，safeMax=dmin/R 即"分界椭圆内切画面"。
    // b<=safeMax 时任意强度/方向采样恒在画面内(对角方向分界处 factor=1 也不越界)，故滑到最大也不越界。
    float dmin    = min(min(u_center.x, 1.0 - u_center.x), min(u_center.y, 1.0 - u_center.y));
    float safeMax = max(dmin / R - 0.001, 0.002);   // 留极小裕量防浮点越界
    float b = max(boundary * safeMax, 0.001);       // 凹/凸分界(椭圆)，滑杆全程有效、最大匹配图片不越界

    // 形变曲线 f(t)：f(0)=+1(中心凹) → f(b)=0(分界无形变) → f(1)=-1(边缘凸)。
    // 用两段三次 Hermite 拼成一条曲线，并让两段在分界 t=b 处【共享同一斜率 sb】：
    //   => 分界处斜率连续(无环形折痕)，且端点不被压平(保留从中心到边缘的连续渐变趋势感)。
    // 旧的分段线性在分界处斜率突变(b 越偏离 0.5 突变越大)才会出现明显折线。
    const float sb = -1.5;                 // 分界处两段共享的斜率，控制过渡顺滑度
    float f;
    if (t < b) {
        float u = t / b;
        float P = u * u * (2.0 * u - 3.0) + u;   // 2u^3-3u^2+u
        float Q = u * u * (2.0 * u - 3.0);       // 2u^3-3u^2
        f = Q + 1.0 + sb * b * P;
    } else {
        float u = (t - b) / (1.0 - b);
        float P = u * u * (2.0 * u - 3.0) + u;
        float Q = u * u * (2.0 * u - 3.0);
        f = Q + sb * (1.0 - b) * P;
    }
    float factor = 1.0 + value * f;

    vec2 uv = dir * factor + u_center;
    gl_FragColor = texture2D(s_texture, uv);
}
