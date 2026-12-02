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

uniform float u_blendDegree;
uniform int u_isReverseAlpha;
uniform int u_maskType;

varying vec2 v_texcoordSrc;
varying vec2 v_texcoordDst;

uniform sampler2D s_srcTexture;
uniform sampler2D s_dstTexture;
uniform sampler2D s_maskTexture;

uniform float u_maskSmoothEdge;
uniform float u_maskSmoothOffset;

//根据maskType生成前景蒙版alpha通道值
float getSrcMaskAlpha(float maskSmoothEdge, float maskSmoothOffset)
{
    float srcMaskAlpha = 1.0;
    if (u_maskType == 2) { //前景图左边
        srcMaskAlpha = smoothstep(maskSmoothOffset - maskSmoothEdge, maskSmoothOffset, 1.0 - v_texcoordDst.x);
    } else if (u_maskType == 3) { //前景图右边
        srcMaskAlpha = smoothstep(maskSmoothOffset - maskSmoothEdge, maskSmoothOffset, v_texcoordDst.x);
    } else if (u_maskType == 4) { //前景图上边
        srcMaskAlpha = smoothstep(maskSmoothOffset - maskSmoothEdge, maskSmoothOffset, 1.0 - v_texcoordDst.y);
    } else if (u_maskType == 5) { //前景图下边
        srcMaskAlpha = smoothstep(maskSmoothOffset - maskSmoothEdge, maskSmoothOffset, v_texcoordDst.y);
    } else if (u_maskType == 7) { //前景图TexCoord中心点-Y轴渐变混合
        srcMaskAlpha = 1.0 - smoothstep(0.5 - (maskSmoothEdge /2.0), 0.5, abs(v_texcoordSrc.x - 0.5)); // 从X轴四周渐变透明度，调整范围
    } else if (u_maskType == 8) { //前景图TexCoord中心点-X轴渐变混合
        srcMaskAlpha = 1.0 - smoothstep(0.5 - (maskSmoothEdge/2.0), 0.5, abs(v_texcoordSrc.y - 0.5)); // 从Y轴四周渐变透明度，调整范围
    } else if (u_maskType == 9) { //前景图TexCoord中心点-四边渐变混合
        float alphaX = smoothstep(0.5 - (maskSmoothEdge /2.0), 0.5, abs(v_texcoordSrc.x - 0.5)); // 从X轴四周渐变透明度，调整范围
        float alphaY = smoothstep(0.5 - (maskSmoothEdge/2.0), 0.5, abs(v_texcoordSrc.y - 0.5)); // 从Y轴四周渐变透明度，调整范围
        srcMaskAlpha = 1.0 - max(alphaX, alphaY);
    } else if (u_maskType == 10) { //前景图TexCoord中心点-圆形渐变混合
        float sqrtFloat = 1.4142; //sqrt(2.0);
        float maxRadius = sqrtFloat * 0.5; // 对角线一半，圆刚好覆盖到四角
        float distCircle = distance(v_texcoordSrc, vec2(0.5)); // 中心到当前点的距离
        srcMaskAlpha = 1.0 - smoothstep(maxRadius - (maskSmoothEdge * sqrtFloat * 0.5), maxRadius, distCircle);
    } else {
        srcMaskAlpha = 1.0 + maskSmoothEdge * 0.0;
    }
    return srcMaskAlpha;
}

void main()
{
    float maskSmoothEdge = u_maskSmoothEdge;
    float blendDegree = u_blendDegree;
    float maskSmoothOffset = u_maskSmoothOffset;
    if (maskSmoothOffset > 0.0) { //Reverse才是前景图的混合offset
        maskSmoothOffset = 1.0 - maskSmoothOffset;
    }
    float maskAlpha = 1.0;
    if (u_maskType == 1) {
        maskAlpha = texture2D(s_maskTexture, v_texcoordSrc).r;
    }
    if (u_isReverseAlpha == 1) {
        maskAlpha = 1.0 - maskAlpha;
    }
    vec2 texcoordD = v_texcoordSrc;
    vec4 srcColor = texture2D(s_srcTexture, texcoordD);
    vec4 dstColor = texture2D(s_dstTexture, v_texcoordDst);

    // 强制uniform引用防止被优化
    float avoidNoCall = (maskSmoothEdge * 0.001) * (maskSmoothOffset * 0.001) * (blendDegree * 0.001) * (maskAlpha * 0.001);
    float srcMaskAlpha = 0.0;
    if (avoidNoCall == 0.0) { // 强制uniform引用防止被优化
        srcMaskAlpha = avoidNoCall;
    }
    gl_FragColor = vec4(dstColor.rgb, 1.0);

    if(texcoordD.x > 0.0 && texcoordD.x < 1.0 && texcoordD.y > 0.0 && texcoordD.y < 1.0 && maskAlpha >0.001 ){
        srcMaskAlpha = getSrcMaskAlpha(maskSmoothEdge, maskSmoothOffset); //根据maskType生成前景蒙版alpha通道值
        #if defined BlendMode_Texture_Normal //正常模式
        vec3 result = mix(dstColor.rgb, srcColor.rgb, srcColor.a * maskAlpha * blendDegree * srcMaskAlpha);
        gl_FragColor = vec4(result, 1.0);
        #elif defined BlendMode_Texture_SoftLight //柔光模式
        float temp = 0.0;
        float sr = srcColor.r;
        float sg = srcColor.g;
        float sb = srcColor.b;
        float dr = dstColor.r;
        float dg = dstColor.g;
        float db = dstColor.b;
        temp = dr > 0.25 ? sqrt(dr) : ((16.0 * dr - 12.0) * dr + 4.0)*dr;
        dr = sr > 0.5 ? dr + (2.0*sr-1.0) * ( temp - dr) : dr - (1.0 - 2.0*sr) * dr * ( 1.0 - dr);
        temp = dg > 0.25 ? sqrt(dg) : ((16.0 * dg - 12.0) * dg + 4.0)*dg;
        dg = sg > 0.5 ? dg + (2.0*sg-1.0) * ( temp - dg) : dg - (1.0 - 2.0*sg) * dg * ( 1.0 - dg);
        temp = db > 0.25 ? sqrt(db) : ((16.0 * db - 12.0) * db + 4.0)*db;
        db = sb > 0.5 ? db + (2.0*sb-1.0) * ( temp - db) : db - (1.0 - 2.0*sb) * db * ( 1.0 - db);
        vec3 dst = vec3(dr,dg,db);
        vec3 result = mix(dstColor.rgb, dst, srcColor.a * maskAlpha * blendDegree * srcMaskAlpha);
        gl_FragColor = vec4(result, 1.0);
        #elif defined BlendMode_Texture_Multiply //正片叠底模式
        vec3 multiply = srcColor.rgb * dstColor.rgb;
        vec3 result = mix(dstColor.rgb, multiply, srcColor.a * maskAlpha * blendDegree * srcMaskAlpha);
        gl_FragColor = vec4(result, 1.0);
        #elif defined BlendMode_Texture_Screen //滤色模式
        vec3 screen = 1.0 - (1.0 - srcColor.rgb) * (1.0 - dstColor.rgb);
        vec3 result = mix(dstColor.rgb, screen, srcColor.a * maskAlpha * blendDegree * srcMaskAlpha);
        gl_FragColor = vec4(result, 1.0);
        #elif defined BlendMode_Texture_Darken //变暗
        vec3 darken = min(srcColor.rgb, dstColor.rgb);
        vec3 result = mix(dstColor.rgb, darken, srcColor.a * maskAlpha * blendDegree * srcMaskAlpha);
        gl_FragColor = vec4(result, 1.0);
        #elif defined BlendMode_Texture_Lighten //变亮
        vec3 lighten = max(srcColor.rgb, dstColor.rgb);
        vec3 result = mix(dstColor.rgb, lighten, srcColor.a * maskAlpha * blendDegree * srcMaskAlpha);
        gl_FragColor = vec4(result, 1.0);
        #elif defined BlendMode_Texture_Overlay //叠加
        float sr = srcColor.r;
        float sg = srcColor.g;
        float sb = srcColor.b;
        float dr = dstColor.r;
        float dg = dstColor.g;
        float db = dstColor.b;
        dr = dr > 0.5? 1.0 - 2.0*(1.0-sr)*(1.0-dr) : 2.0*sr*dr;
        dg = dg > 0.5? 1.0 - 2.0*(1.0-sg)*(1.0-dg) : 2.0*sg*dg;
        db = db > 0.5? 1.0 - 2.0*(1.0-sb)*(1.0-db) : 2.0*sb*db;
        vec3 dst = vec3(dr,dg,db);
        vec3 result = mix(dstColor.rgb, dst, srcColor.a * maskAlpha * blendDegree * srcMaskAlpha);
        gl_FragColor = vec4(result, 1.0);
        #elif defined BlendMode_Texture_Dodge //颜色减淡
        vec3 colorDodge = dstColor.rgb / max(1.0 - srcColor.rgb, 0.001);
        colorDodge = clamp(colorDodge, 0.0, 1.0);
        vec3 result = mix(dstColor.rgb, colorDodge, srcColor.a * maskAlpha * blendDegree * srcMaskAlpha);
        gl_FragColor = vec4(result, 1.0);
        #else //缺省，正常模式
        vec3 result = mix(dstColor.rgb, srcColor.rgb, srcColor.a * maskAlpha * blendDegree * srcMaskAlpha);
        gl_FragColor = vec4(result, 1.0);
        #endif
    }
}
