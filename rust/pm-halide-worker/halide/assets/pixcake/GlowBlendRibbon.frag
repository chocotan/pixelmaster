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
uniform sampler2D s_glowtexture;
uniform sampler2D s_ribbon;
uniform float u_ribbon_position;

#define BlendSoftLightf(base, blend) 	((base < 0.5) ? (2.0 * base) * blend : (1.0 - (2.0 * (1.0 - base)) * (1.0 - blend)))
#define BlendSoftLight(base, blend)          vec3(BlendSoftLightf(base.r, blend.r), BlendSoftLightf(base.g, blend.g), BlendSoftLightf(base.b, blend.b))

vec3 GlowBlend(vec3 baseColor, vec3 glowColor) {
    return baseColor + glowColor - baseColor * glowColor;
}

float hash(vec2 p) {
    p = fract(p * vec2(123.34, 345.45));
    p += dot(p, p + 34.345);
    return fract(p.x * p.y);
}

float randTri(vec2 p) {
    float r = hash(p);
    return floor(r * 3.0) - 1.0;
}

void main()
{
    vec4 src_color = texture2D(s_texture, v_texcoord);
    vec3 glowColor = texture2D(s_ribbon, vec2(u_ribbon_position,0.5));
    float v1 = randTri(v_texcoord)/255.0;
    float v2 = randTri(v_texcoord)/255.0;
    float v3 = randTri(v_texcoord)/255.0;
    vec4 glow_color = texture2D(s_glowtexture, v_texcoord);
    glow_color = glow_color + vec4(v1, v2, v3, 0.0);
    vec3 tinted = BlendSoftLight(glow_color.rgb,glowColor);
    glow_color.rgb = mix(glow_color.rgb, tinted, 1.0);
    vec3 blended = clamp(GlowBlend(src_color.rgb, glow_color.rgb), vec3(0.0), vec3(1.0));
    gl_FragColor = vec4(blended, src_color.a);
}