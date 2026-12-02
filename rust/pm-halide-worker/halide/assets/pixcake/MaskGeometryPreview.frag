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

varying vec2 v_texcoordOutOriginal;

uniform sampler2D s_alphaMaskTexture;
uniform sampler2D s_originalTexture;
uniform vec4 u_maskGeometryColor;

void main()
{
    float maskWeight = texture2D(s_alphaMaskTexture, v_texcoordOutOriginal).r;
    vec4 bgColor = texture2D(s_originalTexture, v_texcoordOutOriginal);

    vec3 resultColor = mix(bgColor.rgb, u_maskGeometryColor.rgb, maskWeight * u_maskGeometryColor.a);
    gl_FragColor = vec4(resultColor, bgColor.a);
}
