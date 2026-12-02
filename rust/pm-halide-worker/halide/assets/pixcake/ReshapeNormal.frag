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

uniform sampler2D s_texture;
varying vec2 v_src_texcoord;
varying vec2 v_dst_texcoord;

#if defined(DEF_CATMULL_ROM)
uniform float u_Width;
uniform float u_Height;
vec4 SampleTextureCatmullRom(sampler2D tex, vec2 uv, vec2 texSize)
{
    vec2 samplePos = uv * texSize;
    vec2 texPos1 = floor(samplePos - 0.5) + 0.5;
    vec2 f = samplePos - texPos1;
    vec2 w0 = f * ( -0.5 + f * (1.0 - 0.5*f));
    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5*f);
    vec2 w2 = f * ( 0.5 + f * (2.0 - 1.5*f) );
    vec2 w3 = f * f * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2;
    vec2 offset12 = w2 / (w1 + w2);
    vec2 texPos0 = texPos1 - vec2(1.0);
    vec2 texPos3 = texPos1 + vec2(2.0);
    vec2 texPos12 = texPos1 + offset12;
    texPos0 /= texSize;
    texPos3 /= texSize;
    texPos12 /= texSize;
    vec4 result = vec4(0.0);
    result += texture2D(tex, vec2(texPos0.x,  texPos0.y)) * w0.x * w0.y;
    result += texture2D(tex, vec2(texPos12.x, texPos0.y)) * w12.x * w0.y;
    result += texture2D(tex, vec2(texPos3.x,  texPos0.y)) * w3.x * w0.y;
    result += texture2D(tex, vec2(texPos0.x,  texPos12.y)) * w0.x * w12.y;
    result += texture2D(tex, vec2(texPos12.x, texPos12.y)) * w12.x * w12.y;
    result += texture2D(tex, vec2(texPos3.x,  texPos12.y)) * w3.x * w12.y;
    result += texture2D(tex, vec2(texPos0.x,  texPos3.y)) * w0.x * w3.y;
    result += texture2D(tex, vec2(texPos12.x, texPos3.y)) * w12.x * w3.y;
    result += texture2D(tex, vec2(texPos3.x,  texPos3.y)) * w3.x * w3.y;
    return result;
}
#endif

#if defined(TS_CLAMP_EDGE)
float smoothcoord(vec2 texcoord)
{
    float x = 2.49 - abs(4.98 * (texcoord.x - 0.5));
    float y = 2.49 - abs(4.98 * (texcoord.y - 0.5));
    return clamp(min(x, y), 0.0, 1.0);
}
#endif

void main(void)
{
    vec2 sample_texcoord = v_src_texcoord;
#if defined(TS_CLAMP_EDGE)
    float factor = smoothcoord(v_src_texcoord);
    vec2 offset = (v_src_texcoord - v_dst_texcoord);

    sample_texcoord = v_dst_texcoord + offset * factor;
#endif

    vec4 res_color = vec4(0, 0, 0, 0);
#if defined(ENABLE_UVMAP)
    /// fuse current texcoord's offset with sample texcoord's offset
    res_color = texture2D(s_texture, sample_texcoord);
    /// 保留当前像素位置的非目标通道值，避免被本Effect的变形二次搬运
    vec4 cur_color = texture2D(s_texture, v_dst_texcoord);
#if defined(ENABLE_UVMAP_BA)
    res_color.ba = res_color.ba + (sample_texcoord - v_dst_texcoord);
    res_color.xy = cur_color.xy;
#else
    res_color.xy = res_color.xy + (sample_texcoord - v_dst_texcoord);
    res_color.ba = cur_color.ba;
#endif
#else

#if defined(DEF_CATMULL_ROM)
    res_color = SampleTextureCatmullRom(s_texture, sample_texcoord, vec2(u_Width, u_Height));
#else
    res_color = texture2D(s_texture, sample_texcoord);
#endif

#endif
    gl_FragColor = res_color;
}