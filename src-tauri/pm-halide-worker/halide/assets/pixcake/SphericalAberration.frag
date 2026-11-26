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
uniform float R;
uniform float value;

uniform float u_ratio;
uniform float circleSize;
uniform float protectRadius;
uniform float protectOpacity;
uniform float protectFeather;
uniform float boundary;
uniform vec2 u_center;
#define PI 3.1415926

vec2 FixAspectRatio(vec2 uv, float ratio)
{
    if (ratio > 1.0) {      // 宽图
        uv -= u_center;
        uv.y /= ratio;
        uv += u_center;
    } else if (ratio < 1.0) { // 高图
        uv -= u_center;
        uv.x *= ratio;
        uv += u_center;
    }
    return uv;
}

// 反向恢复宽高比修正
vec2 RestoreAspectRatio(vec2 uv, float ratio)
{
    if (ratio > 1.0) {
        uv -= u_center;
        uv.y *= ratio;
        uv += u_center;
    } else if (ratio < 1.0) {
        uv -= u_center;
        uv.x /= ratio;
        uv += u_center;
    }
    return uv;
}

vec2 ApplyFisheye(vec2 uv, float radius, float amount)
{
    vec2 dir = uv - u_center;
    float dist = length(dir);

    // 超出鱼眼半径，不处理
    if (dist > radius) return uv;

    // 强度太小不处理
    if (abs(amount) < 0.001) return uv;

    float absAmount = abs(amount);
    float power = PI / radius * absAmount / 10.0;

    vec2 distorted;
    if (amount > 0.0)
    {
        // 正向：桶形畸变（鱼眼凸起）
        distorted = normalize(dir) * tan(dist * power) * radius / tan(radius * power);
    }
    else
    {
        // 反向：中心向内凹、四角往外拉（S 形畸变）
        // boundary 控制凹/凸分界线位置（归一化半径 0~1），分界处 factor=1（无形变）：
        //   t < boundary  → 向内凹，t > boundary → 向外凸；boundary=0.5 时退化为 1.0 - 2.0*t
        float t = dist / radius;
        float b = clamp(boundary, 0.001, 0.999);
        float f = (t < b) ? (1.0 - t / b) : (-(t - b) / (1.0 - b));
        float factor = 1.0 + absAmount * f;
        distorted = dir * factor;
    }

    return distorted + u_center;
}

void main() {

    vec2 fixedUV = FixAspectRatio(v_texcoord, u_ratio);

    // 中心保护圈：根据距离调整形变强度
    float dist = length(fixedUV - u_center);
    float featherHalf = protectFeather * 0.5;
    float innerEdge = protectRadius - featherHalf;
    float outerEdge = protectRadius + featherHalf;
    // 保护圈内为 protectOpacity，保护圈外为 1.0，羽化区间平滑过渡
    float distortFactor = mix(protectOpacity, 1.0, smoothstep(innerEdge, outerEdge, dist));
    float adjustedValue = value * distortFactor;

    vec2 uv = fixedUV;

    uv = (uv - u_center) / circleSize + u_center;

    uv = ApplyFisheye(uv, R, adjustedValue);

    uv = (uv - u_center) * circleSize + u_center;

    uv = RestoreAspectRatio(uv, u_ratio);

    vec4 inputColor = texture2D(s_texture, v_texcoord);
    vec4 distortedColor = texture2D(s_texture, uv);
    // 重映射坐标越界时采到 CLAMP_TO_EDGE 的不透明边缘像素，显式置透明
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        distortedColor.a = 0.0;
    }

    vec4 finalColor = (abs(adjustedValue) > 0.001) ? distortedColor : inputColor;

    gl_FragColor = finalColor;
}

