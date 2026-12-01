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

varying vec2 v_texcoordOut;
varying vec2 v_texcoordSrc;

uniform sampler2D s_texture;
uniform highp float u_opacity;
uniform highp float u_alpha;

#if defined(HasLimitAreaWithAlpha) || defined(HasLimitAreaWithRed)
uniform sampler2D s_textureLimitArea;
uniform int u_reverseLimitArea;
#endif

void main()
{
    float mask = texture2D(s_texture, v_texcoordOut).r;
    float alpha = u_alpha;
#if defined(HasLimitAreaWithAlpha)
    float limitAlpha = texture2D(s_textureLimitArea, v_texcoordSrc).a;
    if (u_reverseLimitArea == 1) {
        limitAlpha = 1.0 - limitAlpha;
    }
    alpha = min(alpha, limitAlpha);
#elif defined(HasLimitAreaWithRed)
    float limitRed = texture2D(s_textureLimitArea, v_texcoordSrc).r;
    if (u_reverseLimitArea == 1) {
        limitRed = 1.0 - limitRed;
    }
    alpha = min(alpha, limitRed);
#endif
    gl_FragColor = vec4(u_opacity * mask * alpha,0.0,0.0,1.0);
}
