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

varying vec2 v_texcoordSrc;
varying vec2 v_texcoordDst;
varying vec2 v_texcoordDst2;

uniform sampler2D s_srcTexture;
uniform sampler2D s_dstTexture;

uniform float u_maskSmoothEdge;
uniform float u_mixAngleDegree;

//边界外平滑处理，避免纹理拉升
vec4 smoothOutsideTexture(sampler2D tex, vec2 uv) {
    float noise = fract(sin(dot(uv, vec2(12.9898, 78.233))) * 43758.5453) * 0.1;
    uv = vec2(uv.x + noise, uv.y - noise); //加一点随机扰动,避免产生放射性色带
    vec4 sum = vec4(0.0);
    int count = 0;
    const float blurSize = 0.1; //模糊范围
    for (int x = -2; x <= 2; x++) {
        for (int y = -2; y <= 2; y++) {
            vec2 offset = vec2(x, y) * blurSize;
            sum += texture2D(tex, uv + offset);
            count++;
        }
    }
    return sum / float(count); //计算Box均值模糊平滑边界外纹理
}

void main()
{
    float maskSmoothEdge = 0.5;
    if (u_maskSmoothEdge > 0.0) {
        maskSmoothEdge = u_maskSmoothEdge;
    }
    float mixAngleDegree = 0.0;
    if (u_mixAngleDegree > 0.0) {
        mixAngleDegree = u_mixAngleDegree;
    }
    vec4 srcColor = texture2D(s_srcTexture, v_texcoordSrc);
    vec4 dstColor = texture2D(s_dstTexture, v_texcoordDst);

    // 强制uniform引用防止被优化
    float avoidNoCall = (maskSmoothEdge * 0.001) * (mixAngleDegree / 360.0 * 0.001);
    float dstAlpha = 0.0;
    if (avoidNoCall == 0.0) { // 强制uniform引用防止被优化
        dstAlpha = avoidNoCall;
    }
    float mixAngle = radians(mixAngleDegree);
    float cosAngle = cos(mixAngle);
    float sinAngle = sin(mixAngle);
    float rotatedCoord = (v_texcoordDst.x - 0.5) * cosAngle + (v_texcoordDst.y - 0.5) * sinAngle;
    dstAlpha = smoothstep(0.5 - maskSmoothEdge, 0.5 + maskSmoothEdge, 0.5 - rotatedCoord);
    vec2 texcoordRev = vec2(1.0 - v_texcoordDst2.x, 1.0 - v_texcoordDst2.y); //对称使用镜像翻转坐标
    if (v_texcoordDst2.x < 0.0 || v_texcoordDst2.x > 1.0 || v_texcoordDst2.y < 0.0 || v_texcoordDst2.y > 1.0) {
        dstColor = smoothOutsideTexture(s_dstTexture, texcoordRev); //边界外平滑处理，避免纹理拉升
    } else {
        dstColor = texture2D(s_dstTexture, texcoordRev);
    }
    if (v_texcoordSrc.x < 0.0 || v_texcoordSrc.x > 1.0 || v_texcoordSrc.y < 0.0 || v_texcoordSrc.y > 1.0) {
        srcColor = smoothOutsideTexture(s_srcTexture, v_texcoordSrc); //边界外平滑处理，避免纹理拉升
    }

    vec3 result = mix(dstColor.rgb, srcColor.rgb, dstAlpha);
    gl_FragColor = vec4(result, dstColor.a);
}

