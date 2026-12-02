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

varying vec2 v_texcoord;         // 笔圈圆roi
uniform sampler2D s_texture;        // 上一张液化场图的纹理
uniform vec2 u_meshSize;            // 场图尺寸
uniform vec2 u_pointLast;           // 未归一化的圆心坐标
uniform float u_radius;             // 未归一化的圆半径
uniform float u_radius2;            // 圆半径平方
uniform float u_pressure;           // 压力参数
uniform float u_warpDirection;      // +-1.0f,左推、旋转反转液化方向      todo 膨胀褶皱也有
uniform sampler2D s_texDensity;     // 密度参数表
uniform sampler2D s_texFreezeMask;  // 冻结蒙版参数
#if defined(MODE_SMOOTH)
uniform vec2 u_diffSD;             // 笔圈范围内各点偏移diff值的标准差
uniform vec2 u_diffAVG;            // 笔圈范围内各点偏移diff值的均值
#elif defined(MODE_PUSHLEFT) || defined(MODE_FORWARD)
uniform vec2 u_pointDiff;           // 这一帧圆心移动的距离 未归一化的
#elif defined(MODE_PUCKER) || defined(MODE_BLOAT) || defined(MODE_BLOAT_SLIDER)
uniform float u_densityValue;       // 密度参数的滑杆值 0-1
#endif

#if defined(MODE_TWIRL_SLIDER) || defined(MODE_BLOAT_SLIDER)
uniform float u_sliderValue;    // 液化滑杆值的变化量
#endif

uniform float u_magFactor;          // 最后 diff 的放大因子，解决部分 iOS 设备 float 相减后出现零值的问题

void main(){
    vec2 srcCoord = vec2(v_texcoord.x * u_meshSize.x, v_texcoord.y * u_meshSize.y);
    float dl = distance(srcCoord, u_pointLast);
    if(dl > u_radius){
        discard;
    }
    vec2 dstCoord;
    float d2Rate = dl*dl/u_radius2;
    float density = texture2D(s_texDensity, vec2(d2Rate, 0.5)).r;
    float mask = texture2D(s_texFreezeMask, v_texcoord).r * u_warpDirection;
    vec2 src = texture2D(s_texture, v_texcoord).xy / u_magFactor + v_texcoord;

    #if defined(MODE_PUSHLEFT)
    float scale2 = density * u_pressure * mask;
    vec2  dstCoord2 = v_texcoord - vec2(u_pointDiff.y * scale2 / u_meshSize.y, -u_pointDiff.x * scale2 / u_meshSize.x);
    dstCoord = dstCoord2;

    #elif defined(MODE_RECONSTRUCT)
    float density3 = density * (1.0 + d2Rate * d2Rate);
    float scale3 = density3 * u_pressure * mask;
    dstCoord = src - (src - v_texcoord) * scale3;
    gl_FragColor = vec4(dstCoord * u_magFactor  - v_texcoord * u_magFactor , 0.0, 1.0);
    return;

    #elif defined(MODE_SMOOTH)
    float density4 = density * (1.0 + d2Rate * d2Rate);
    float scale4 = density4 * u_pressure * mask;
    vec2 diff = (src - v_texcoord - u_diffAVG) * scale4;
    diff = vec2(diff.x * (pow(1.5, u_diffSD.x) - 0.9), diff.y * (pow(1.5, u_diffSD.y) - 0.9));
    dstCoord = src - diff;
    gl_FragColor = vec4(dstCoord * u_magFactor  - v_texcoord * u_magFactor , 0.0, 1.0);
    return;

    #elif defined(MODE_TWIRL)
    float density5 = density * (1.0 - pow(d2Rate, 5.0)) * (1.0 + d2Rate * d2Rate);
    float scale5 = density5 * u_pressure * mask;
    float dx5 = v_texcoord.x * u_meshSize.x - u_pointLast.x;
    float dy5 = v_texcoord.y * u_meshSize.y - u_pointLast.y;
    vec2 dstCoord5 = v_texcoord - vec2(-dy5 / u_meshSize.x, dx5 / u_meshSize.y) * scale5;
    dstCoord = dstCoord5;

    #elif defined(MODE_TWIRL_SLIDER)
    float density8 = density * (1.0 - pow(d2Rate, 5.0)) * (1.0 + d2Rate * d2Rate);
    float scale8 = density8 * u_pressure * mask;
    vec2 pointLast8 = vec2(u_pointLast.x / u_meshSize.x, u_pointLast.y / u_meshSize.y);
    float radian = 0.01745329252 * scale8 * u_sliderValue;  //   3.14159265358979 / 180 * 100
    dstCoord.x = pointLast8.x + (v_texcoord.x - pointLast8.x)* cos(radian) + (v_texcoord.y - pointLast8.y) * sin(radian);
    dstCoord.y = pointLast8.y - (v_texcoord.x - pointLast8.x)* sin(radian) + (v_texcoord.y - pointLast8.y) * cos(radian);

    #elif defined(MODE_PUCKER)
    float dx6 = v_texcoord.x - u_pointLast.x / u_meshSize.x;
    float dy6 = v_texcoord.y - u_pointLast.y / u_meshSize.y;
    float _dlr6 = 1.0 - dl / u_radius;
    float scale6 = density * u_pressure * mask;
    float densityRate6 = 1.0 - pow(_dlr6, ((1.0 - u_densityValue) * 30.0 + 3.25))
    - pow(pow(4.0, -_dlr6), 2.0) * (1.0 - u_densityValue);
    float maxDiffX6 = (u_radius * dx6 / dl - dx6) * u_meshSize.x * densityRate6;
    float maxDiffY6 = (u_radius * dy6 / dl - dy6) * u_meshSize.y * densityRate6;
    float stepX6 = maxDiffX6 / u_meshSize.x - (src.x - v_texcoord.x);
    float stepY6 = maxDiffY6 / u_meshSize.y - (src.y - v_texcoord.y);
    float dlr6 = 1.0 - _dlr6;
    if(dlr6 > 0.3391){
        dlr6 = 36.0 * pow(dlr6 + 0.0694 - 0.4, 2.0) + 0.25 - 0.0434;
    }
    else{
        dlr6 = 0.446 * pow(dlr6, 0.7);
    }
    dlr6 = (dlr6 + 0.1) * 2.0;
    dlr6 = u_densityValue * dlr6 + 1.0 - u_densityValue;
    vec2 dstCoord6 = v_texcoord + vec2(stepX6, stepY6) * scale6 * dlr6;
    dstCoord = dstCoord6;

    #elif defined(MODE_BLOAT)
    float dx7 = v_texcoord.x * u_meshSize.x - u_pointLast.x;
    float dy7 = v_texcoord.y * u_meshSize.y - u_pointLast.y;
    float scale7 = density * u_pressure * mask;
    float dlr7 = dl / u_radius;
    float densityRate7 = 1.0 - pow(dlr7, pow(u_densityValue, 2.0) * 12.0 + 2.5);
    float maxDiffX7 = -dx7 / u_meshSize.x * densityRate7;
    float maxDiffY7 = -dy7 / u_meshSize.y * densityRate7;
    float stepX7 = maxDiffX7 - (src.x - v_texcoord.x);
    float stepY7 = maxDiffY7 - (src.y - v_texcoord.y);
    vec2 dstCoord7 = v_texcoord + vec2(stepX7, stepY7) * scale7;
    dstCoord = dstCoord7;

    #elif defined(MODE_BLOAT_SLIDER)
    float dx9 = v_texcoord.x * u_meshSize.x - u_pointLast.x;
    float dy9 = v_texcoord.y * u_meshSize.y - u_pointLast.y;
    float scale9 = density * u_pressure * mask;
    float dlr9 = dl / u_radius;
    float densityRate9 = 1.0 - pow(dlr9, pow(u_densityValue, 2.0) * 12.0 + 2.5);
    float maxDiffX9 = -dx9 / u_meshSize.x * densityRate9;
    float maxDiffY9 = -dy9 / u_meshSize.y * densityRate9;
    float stepX9 = maxDiffX9 - (src.x - v_texcoord.x);
    float stepY9 = maxDiffY9 - (src.y - v_texcoord.y);
    vec2 dstCoord9 = v_texcoord + vec2(stepX9, stepY9) * scale9 * u_sliderValue;
    dstCoord = dstCoord9;

    #else   // MODE_FORWARD
    float scale1 = density * u_pressure * mask;
    vec2 dstCoord1 = v_texcoord - vec2(u_pointDiff.x * scale1 / u_meshSize.x, u_pointDiff.y * scale1 / u_meshSize.y);
    dstCoord = dstCoord1;
    #endif

    vec2 _dstCoord = clamp(dstCoord, vec2(0.0), vec2(1.0));
    vec2 result = _dstCoord + texture2D(s_texture, _dstCoord).xy / u_magFactor;
    if(dstCoord.x >= 1.0){
        result = vec2(src.x - (v_texcoord.x - dstCoord.x), result.y);
    }
    else if(dstCoord.x <= 0.0){
        result = vec2(src.x - (v_texcoord.x - dstCoord.x), result.y);
    }
    if(dstCoord.y >= 1.0){
        result = vec2(result.x, src.y - (v_texcoord.y - dstCoord.y));
    }
    else if(dstCoord.y <= 0.0){
        result = vec2(result.x, src.y - (v_texcoord.y - dstCoord.y));
    }
    gl_FragColor = vec4(result * u_magFactor - v_texcoord * u_magFactor, 0.0, 1.0);
}