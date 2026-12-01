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
uniform sampler2D s_srcTexture;
uniform sampler2D s_maskTexture;
uniform int u_isReverseAlpha;

uniform float u_dUVx;
uniform float u_dUVy;

void main()
{
    float maskAlpha = texture2D(s_maskTexture, v_texcoordSrc).r;
    if (u_isReverseAlpha == 1) {
        maskAlpha = 1.0 - maskAlpha;
    }

    vec2 texcoordD = v_texcoordSrc + vec2(u_dUVx, u_dUVy);
    if(texcoordD.x > 0.0 && texcoordD.x < 1.0 && texcoordD.y > 0.0 && texcoordD.y < 1.0) {
        vec4 src = texture2D(s_srcTexture, texcoordD);
        vec4 dst = texture2D(s_srcTexture, v_texcoordSrc);
        vec4 result;
    #if defined BlendMode_Texture_Normal //正常模式
        result.rgb = mix(dst.rgb * dst.a, src.rgb, src.a);
    #elif defined BlendMode_Texture_Multiply //正片叠底模式
        result.rgb = mix(dst.rgb, src.rgb * dst.rgb * dst.a, src.a) + src.rgb * src.a * (1.0 - dst.a);
    #elif defined BlendMode_Texture_Screen //滤色模式
        result.rgb = mix(dst.rgb, (1.0 - (1.0 - src.rgb) * (1.0 - dst.rgb)) * dst.a, src.a) + src.rgb * src.a * (1.0 - dst.a);
    #elif defined BlendMode_Texture_Darken //变暗
        result.rgb = mix(dst.rgb, min(src.rgb, dst.rgb) * dst.a, src.a) + src.rgb * src.a * (1.0 - dst.a);
    #elif defined BlendMode_Texture_Lighten //变亮
        result.rgb = mix(dst.rgb, max(src.rgb, dst.rgb) * dst.a, src.a) + src.rgb * src.a * (1.0 - dst.a);
    #endif
        result.a = src.a + dst.a * (1.0 - src.a);
        gl_FragColor = mix(result, dst, maskAlpha);
    }
    else {
        gl_FragColor = texture2D(s_srcTexture, v_texcoordSrc);
    }
}

