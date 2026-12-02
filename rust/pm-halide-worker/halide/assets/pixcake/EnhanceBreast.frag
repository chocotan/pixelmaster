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

varying vec2 v_texcoordOut;

uniform sampler2D s_texture;
#if defined(ENABLE_PROTECTMASK)
uniform sampler2D s_protectmask;
#endif
uniform vec2 u_norm_center;
uniform float u_radius;
uniform float u_scale;
uniform vec2 u_aspect_ratio;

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

vec2 Enhancement(vec2 cur_coord, vec2 center_point, float radius, float intensity,float mask)
{
    vec2 res_vec = cur_coord;
    float dist = distance(cur_coord, center_point);
    if (dist < radius)
    {
        float weight = dist / radius;
        weight = 1.0 - intensity * (1.0 - weight * weight) * (1.0-mask);
        res_vec = center_point + (cur_coord - center_point) * weight ;
    }
    return res_vec;
}

void main()
{
    vec2 input_norm_coord = vec2(v_texcoordOut.x / u_aspect_ratio.x, v_texcoordOut.y / u_aspect_ratio.y);

    vec4 mask = vec4(1, 1, 1, 1);
#if defined(ENABLE_PROTECTMASK)
    mask = texture2D(s_protectmask, v_texcoordOut);
#endif

    vec2 res_norm_coord = Enhancement(input_norm_coord, u_norm_center, u_radius, u_scale,mask.r);

    vec2 sample_texcoord = res_norm_coord * u_aspect_ratio;

    vec4 res_color = vec4(0, 0, 0, 0);
#if defined(ENABLE_UVMAP)
    /// fuse current texcoord's offset with sample texcoord's offset
    res_color = texture2D(s_texture, sample_texcoord);
    res_color.xy = res_color.xy + (sample_texcoord - v_texcoordOut);
#else

#if defined(DEF_CATMULL_ROM)
    res_color = SampleTextureCatmullRom(s_texture, sample_texcoord, vec2(u_Width, u_Height));
#else
    res_color = texture2D(s_texture, sample_texcoord);
#endif

#endif
    gl_FragColor = res_color;
}
