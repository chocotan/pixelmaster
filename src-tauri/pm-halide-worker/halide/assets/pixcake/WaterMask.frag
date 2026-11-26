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

varying vec2 v_texcoord;
varying vec2 v_maskPosition;

uniform sampler2D s_waterMaskTexture;
uniform sampler2D s_skinMaskTexture;
uniform float u_controlOpacity;

void main()
{
   float mask = texture2D(s_skinMaskTexture, v_maskPosition).r;
   vec4 waterColor = texture2D(s_waterMaskTexture, v_texcoord);
   float maskAlpha = waterColor.a * (1.0 - mask)*u_controlOpacity;
   gl_FragColor = vec4(waterColor.rgb, maskAlpha);
}

