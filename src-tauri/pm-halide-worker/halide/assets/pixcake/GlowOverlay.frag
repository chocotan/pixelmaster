#ifdef GL_ES//for discriminate GLES & GL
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
uniform sampler2D s_texture;

uniform sampler2D s_glowtexture;    // Glow 纹理 (模糊高亮)
uniform vec3 u_glowColor;                 // Glow 颜色

vec4 GlowBlend(vec4 baseColor, vec4 glowColor) {
    return baseColor + glowColor - baseColor * glowColor;
}

void main()
{
    vec4 src_color = texture2D(s_texture, v_texcoord);
    vec4 glow_color = texture2D(s_glowtexture, v_texcoord);
    glow_color.rgb *= u_glowColor;
    vec3 blended = GlowBlend(src_color, glow_color).rgb;
    gl_FragColor = vec4(clamp(blended, 0.0, 1.0), src_color.a);
}