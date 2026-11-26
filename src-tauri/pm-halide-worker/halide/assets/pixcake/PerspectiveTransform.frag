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

uniform sampler2D s_transform_texture;  // 纹理采样器
varying vec2 fragTexCoord;  // 来自顶点着色器的纹理坐标
uniform vec2 u_textureSize; // 原图尺寸
uniform mat4 inverseHomographyMatrix; // 逆单应矩阵（将目标点映射回原图）
uniform vec4 clearColor;

void main() {
    // 转换到图像坐标系
    vec4 frameCoordinate = vec4(fragTexCoord.x * u_textureSize.x, fragTexCoord.y * u_textureSize.y, 0.0, 1.0);

    // 逆变换
    vec4 warped = inverseHomographyMatrix * frameCoordinate;

    // 齐次除法
    if (abs(warped.w) < 1e-6) {
        discard;
    }

    float xTrans = warped.x / warped.w;
    float yTrans = warped.y / warped.w;

    // 转回归一化坐标
    vec2 coords = vec2(xTrans / u_textureSize.x, yTrans / u_textureSize.y);

#ifdef UVMAP_MODE
    // uvmap 是位移场：最终位移 = 透视位移 + 透视后位置上的已有位移
    vec2 inRange = step(vec2(0.0), coords) * step(coords, vec2(1.0));
    float alpha = inRange.x * inRange.y;
    vec4 co = mix(clearColor, vec4(1.0,0.0,0.0,1.0), alpha) * 0.0f;
    vec4 uvMap = texture2D(s_transform_texture, clamp(coords, vec2(0.0), vec2(1.0))) + co;
    uvMap.xy = uvMap.xy * alpha + (coords - fragTexCoord);
    gl_FragColor = uvMap;
#else
    vec4 texColor = texture2D(s_transform_texture, coords);

    // 羽化半径，单位：归一化坐标
    float featherX = 1.25 / u_textureSize.x;
    float featherY = 1.25 / u_textureSize.y;

    // 计算 alpha（在边缘范围内平滑过渡，范围外为0）
    float alphaX = smoothstep(-featherX, 0.0, coords.x) * smoothstep(1.0 + featherX, 1.0, coords.x);
    float alphaY = smoothstep(-featherY, 0.0, coords.y) * smoothstep(1.0 + featherY, 1.0, coords.y);
    float alpha = alphaX * alphaY;

    // 混合清空颜色和原图颜色，实现边缘羽化
    gl_FragColor = mix(clearColor, texColor, alpha);
#endif
}
