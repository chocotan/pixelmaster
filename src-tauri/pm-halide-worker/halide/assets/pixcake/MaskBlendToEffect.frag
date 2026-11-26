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

#ifdef BlendMode_Color_SoftLight
uniform vec4 u_softLightBase;
#else
uniform float u_blendDegree;
#endif
uniform int u_isReverseAlpha;

varying vec2 v_texcoordOut;
varying vec2 v_texcoordSrc;
varying vec2 v_bgmasktexcoordOut;

uniform sampler2D s_originalTexture;
uniform sampler2D s_effectTexture;
uniform sampler2D s_maskTexture;
#ifdef BlendMode_Texture_BgReplace
uniform sampler2D s_oriTexture; // 当混合最终结果图的时候 这张才是原图，s_originalTexture是前景图
#endif
void main()
{
    vec4 originalColor = texture2D(s_originalTexture, v_texcoordOut);
    vec4 effectColor = texture2D(s_effectTexture, v_bgmasktexcoordOut);
#ifdef BlendMode_Texture_BgReplace
    vec4 oriColor = texture2D(s_oriTexture, v_texcoordOut);
#endif
    float maskAlpha = texture2D(s_maskTexture, v_texcoordOut).r;
    if (u_isReverseAlpha == 1) {
        maskAlpha = 1.0 - maskAlpha;
    }

#if   defined BlendMode_Texture_Normal //正常纹理混合
    vec3 result = mix(originalColor.rgb, effectColor.rgb, maskAlpha * u_blendDegree);
    gl_FragColor = vec4(result, originalColor.a);
#elif defined BlendMode_Texture_Multiply //正片叠底纹理混合
    vec3 multiply = originalColor.rgb * effectColor.rgb;
    vec3 result = mix(originalColor.rgb, multiply, maskAlpha * u_blendDegree);
    gl_FragColor = vec4(result, originalColor.a);
#elif defined BlendMode_Texture_Screen //滤色纹理混合
    vec3 screen = 1.0 - (1.0 - effectColor.rgb) * (1.0 - originalColor.rgb);
    vec3 result = mix(originalColor.rgb, screen, maskAlpha * u_blendDegree);
    gl_FragColor = vec4(result, originalColor.a);
#elif defined BlendMode_Texture_Darken //变暗纹理混合
    vec3 darken = min(originalColor.rgb, effectColor.rgb);
    vec3 result = mix(originalColor.rgb, darken, maskAlpha * u_blendDegree);
    gl_FragColor = vec4(result, originalColor.a);
#elif defined BlendMode_Texture_Lighten //变亮纹理混合
    vec3 lighten = max(originalColor.rgb, effectColor.rgb);
    vec3 result = mix(originalColor.rgb, lighten, maskAlpha * u_blendDegree);
    gl_FragColor = vec4(result, originalColor.a);
#elif defined BlendMode_Color_SoftLight //纯色柔光混合
    vec4 overlay = maskAlpha * u_softLightBase;
    gl_FragColor = originalColor * (overlay.a * (originalColor / originalColor.a) + (2.0 * overlay * (1.0 - (originalColor / originalColor.a)))) + overlay * (1.0 - originalColor.a) + originalColor * (1.0 - overlay.a);
#elif defined BlendMode_Texture_SoftLight //纹理柔光混合
    vec4 overlay = effectColor * maskAlpha * u_blendDegree;
    gl_FragColor = originalColor * (overlay.a * (originalColor / originalColor.a) + (2.0 * overlay * (1.0 - (originalColor / originalColor.a)))) + overlay * (1.0 - originalColor.a) + originalColor * (1.0 - overlay.a);
#elif defined BlendMode_Texture_SkyBgReplace // 换天空纹理混合
    if(maskAlpha < 1.0 ){
        gl_FragColor = vec4((originalColor.rgb * (1.0-maskAlpha) + maskAlpha *effectColor.rgb), 1.0);
    }
    else{
        gl_FragColor = vec4(mix(originalColor.rgb, effectColor.rgb, maskAlpha * u_blendDegree),1.0);
    }
#elif defined BlendMode_Texture_BgReplace // 换背景纹理混合
    if (maskAlpha == 0.0){  // 前景图的人物区域
        gl_FragColor = vec4(oriColor.rgb, 1.0);
    }
    else if(maskAlpha == 1.0){  // 背景颜色加透明度滑杆和原图背景区域混
        if(effectColor.a == 0.0){
            gl_FragColor = oriColor;
        }
        else {
            gl_FragColor = vec4(mix(oriColor.rgb, effectColor.rgb, u_blendDegree * effectColor.a), 1.0);
        }
    }
    else {
        if(effectColor.a != 0.0){
//            vec3 result = mix(originalColor.rgb,effectColor.rgb, maskAlpha);
//            gl_FragColor = vec4(mix(oriColor.rgb,result,u_blendDegree * effectColor.a),1.0);
            gl_FragColor = vec4(mix(oriColor.rgb,effectColor.rgb, maskAlpha * u_blendDegree * effectColor.a),1.0);
        }
        else{
            gl_FragColor = oriColor;
        }
    }
#else
    vec3 result = mix(originalColor.rgb, vec3(1.0, 0.0, 0.0), maskAlpha * u_blendDegree);
    gl_FragColor = vec4(result, 1.0);
#endif
}
