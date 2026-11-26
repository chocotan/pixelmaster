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
uniform sampler2D s_mask_texture;

uniform float u_res_min_val;
uniform float u_res_max_val;
uniform float u_org_min_val;
uniform float u_org_max_val;

uniform float u_factor;
uniform float u_org_scale_factor;
uniform float u_more_ref_val;
uniform float u_org_ref_ratio;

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

float GetFactor(float input_factor)
{
    return ((input_factor * input_factor - 1.0) * input_factor);
}

float GetOffset(float input_val)
{
    float len_inv_ratio = (u_res_max_val - u_res_min_val) / (u_org_max_val - u_org_min_val);
    float start_inv_ratio = u_res_min_val / u_org_min_val;
    float end_inv_ratio = (1.0 - u_res_max_val) / (1.0 - u_org_max_val);

    float more_val_by_loc = end_inv_ratio - len_inv_ratio - u_org_scale_factor * (len_inv_ratio - start_inv_ratio);
    float less_val_by_loc = len_inv_ratio - start_inv_ratio - u_org_ref_ratio * more_val_by_loc;

    float ref_more_val = more_val_by_loc / u_more_ref_val;
    float ref_less_val = (u_factor * 0.5) * less_val_by_loc / u_org_max_val;

    float res_val = input_val;
    if (input_val < u_org_min_val)
    {
        float ratio = input_val / u_org_min_val;
        float factor = GetFactor(ratio);
        res_val = ratio * u_res_min_val + (u_org_min_val * u_org_min_val / u_factor) * (factor * ref_less_val);
    }
    else if (input_val > u_org_max_val)
    {
        float pad_val = 1.0 - u_org_max_val;
        float ratio = (input_val - u_org_max_val) / pad_val;
        float inv_ratio = 1.0 - ratio;
        float inv_factor = GetFactor(inv_ratio);
        res_val = inv_ratio * u_res_max_val + ratio + (pad_val * pad_val / u_factor) * (inv_factor * ref_more_val);
    }
    else
    {
        float ratio = (input_val - u_org_min_val) / (u_org_max_val - u_org_min_val);
        float inv_ratio = 1.0 - ratio;
        float length = u_org_max_val - u_org_min_val;
        float factor = GetFactor(ratio);
        float inv_factor = GetFactor(inv_ratio);
        res_val = inv_ratio * u_res_min_val + ratio * u_res_max_val + (length * length / u_factor) * (inv_factor * ref_less_val + factor * ref_more_val);
    }
    res_val = clamp(res_val, 0.0, 1.0);
    return (res_val - input_val);
}

void main() 
{
    vec2 res_texcoord = v_texcoordOut;
    float mask_weight = texture2D(s_mask_texture, v_texcoordOut).r;
    if (mask_weight != 0.0)
    {
        float offset = GetOffset(v_texcoordOut.x);
        res_texcoord.x = res_texcoord.x + (offset * mask_weight);
    }

    vec4 res_color = vec4(0, 0, 0, 0);
#if defined(ENABLE_UVMAP)
    /// fuse current texcoord's offset with sample texcoord's offset
    res_color = texture2D(s_texture, res_texcoord);
    /// 保留当前像素位置的非目标通道值，避免被本Effect的变形二次搬运
    vec4 cur_color = texture2D(s_texture, v_texcoordOut);
#if defined(ENABLE_UVMAP_BA)
    res_color.ba = res_color.ba + (res_texcoord - v_texcoordOut);
    res_color.xy = cur_color.xy;
#else
    res_color.xy = res_color.xy + (res_texcoord - v_texcoordOut);
    res_color.ba = cur_color.ba;
#endif
#else

#if defined(DEF_CATMULL_ROM)
    res_color = SampleTextureCatmullRom(s_texture, res_texcoord, vec2(u_Width, u_Height));
#else
    res_color = texture2D(s_texture, res_texcoord);
#endif

#endif
    gl_FragColor = res_color;
}
