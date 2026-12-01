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
uniform sampler2D s_texture;
uniform sampler2D s_soft_mask;
uniform float u_degree;
uniform float u_displace_strength;

vec4 texture2Dmirror(sampler2D tex, vec2 uv)
{
    uv = mod(uv, 2.0);
    uv = mix(uv, 2.0 - uv, step(vec2(1.0), uv));
    return texture2D(tex, fract(uv));
}

vec4 overColor(vec4 base, vec4 src)
{
    return src + base * (1.0 - src.a);
}

void main()
{
    vec4 base = texture2D(s_texture, v_texcoord);
    float baseAlpha = base.a;

    float maskAlpha = texture2D(s_soft_mask, v_texcoord).r * u_degree;
    if (maskAlpha > 0.001)
    {

        vec2 uv = v_texcoord + vec2(0.5, -0.4) * (maskAlpha * u_displace_strength);
        vec4 src2 = texture2Dmirror(s_texture, uv);
        base = overColor(base, src2);
    }

    // over 合成会改写 alpha，保留原图(base) alpha，使位移进透明区的块不可见
    base.a = baseAlpha;
    gl_FragColor = base;
}
