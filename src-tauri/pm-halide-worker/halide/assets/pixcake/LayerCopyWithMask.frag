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

uniform int u_isReverseAlpha;

varying vec2 v_texcoord;
varying vec2 v_texcoord_mask;

uniform sampler2D s_texture;
uniform sampler2D s_texture_mask;

void main()
{
    vec4 color = texture2D(s_texture, v_texcoord);
    float maskValue = texture2D(s_texture_mask, v_texcoord_mask).r;
    if (u_isReverseAlpha == 1) {
        maskValue = 1.0 - maskValue;
    }
    float alpha = color.a * maskValue;
    if (alpha < 0.000001) {
        gl_FragColor = vec4(0.0, 0.0, 0.0, 0.0);
    }
    else {
        gl_FragColor = vec4(color.rgb, alpha);
    }
}
