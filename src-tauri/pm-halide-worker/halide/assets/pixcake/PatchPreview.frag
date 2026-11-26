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

varying vec2 v_texcoordSrc;
varying vec2 v_texcoordDst;
varying vec2 v_texcoordMask;

uniform sampler2D s_srcTexture;
uniform sampler2D s_maskTexture;

void main()
{
    vec4 srcColor = texture2D(s_srcTexture, v_texcoordSrc);
    vec4 dstColor = srcColor;
    if( v_texcoordDst.x > 0.0 && v_texcoordDst.x < 1.0 && v_texcoordDst.y > 0.0 && v_texcoordDst.y < 1.0 ){
        dstColor = texture2D(s_srcTexture, v_texcoordDst);
    }

    float maskAlpha = texture2D(s_maskTexture, v_texcoordMask).r;
    if (u_isReverseAlpha == 1) {
        maskAlpha = 1.0 - maskAlpha;
    }

    vec4 result = mix(srcColor, dstColor, maskAlpha * u_blendDegree);
    gl_FragColor = result;
}
