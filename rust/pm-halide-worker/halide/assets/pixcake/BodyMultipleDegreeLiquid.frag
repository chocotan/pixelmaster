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

#define PI 3.14159265359

#ifndef POINT_CONTAINER_COUNT
#define POINT_CONTAINER_COUNT 25
#endif

varying vec2 v_texcoordOut;

uniform sampler2D s_texture;
#if defined(ENABLE_PROTECTMASK)
uniform sampler2D s_protectmask;
#endif
uniform vec2 u_src_points[POINT_CONTAINER_COUNT];
uniform vec2 u_dst_points[POINT_CONTAINER_COUNT];
uniform float u_size[POINT_CONTAINER_COUNT];
uniform float u_degrees[POINT_CONTAINER_COUNT];
uniform float u_inv_aspect_ratio;
uniform float u_fZoomFactor;
uniform float u_edge_suppression_factor;
uniform int  u_Xprotect;
uniform int  u_Yprotect;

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

void main()
{
    vec2 sample_texcoord = v_texcoordOut;
    vec4 mask = vec4(0, 0, 0, 0);
#if defined(ENABLE_PROTECTMASK)
    mask = texture2D(s_protectmask, v_texcoordOut);
#endif
    for(int k = 0; k < POINT_CONTAINER_COUNT; k++)
    {
        vec2 src_point = u_src_points[k];
        vec2 dst_point = u_dst_points[k];

        vec2 diff_dst2src = dst_point - src_point;
        float thresh_norm_x = diff_dst2src.x * u_inv_aspect_ratio;
        float threshold_dist = (thresh_norm_x * thresh_norm_x) + (diff_dst2src.y * diff_dst2src.y);

        vec2 diff_cur2src = sample_texcoord - src_point;
        float cur_norm_x = diff_cur2src.x * u_inv_aspect_ratio;
        float cur_dist  = (cur_norm_x * cur_norm_x) + (diff_cur2src.y * diff_cur2src.y);

        if (threshold_dist > cur_dist)
        {
            vec2 ref_offset = diff_dst2src * u_size[k];
            float ratio = sqrt(cur_dist / threshold_dist);
            float cur_factor = (cos(ratio * PI) + 1.0) * 0.5;
            vec2 cur_offset;
            if(u_degrees[k] <0.0)
            {
                cur_offset = ref_offset * cur_factor * u_degrees[k] * -u_degrees[k];
            }
            else
            {
                cur_offset = ref_offset * cur_factor * u_degrees[k] * u_degrees[k];
            }
            if(u_Xprotect == 1)
            {
                float x = u_edge_suppression_factor * 0.5 - abs(u_edge_suppression_factor * (sample_texcoord.x - 0.5));
                cur_offset = cur_offset * clamp(x, 0.0, 1.0);
            }
            if(u_Yprotect == 1)
            {
                float y = u_edge_suppression_factor * 0.5 - abs(u_edge_suppression_factor * (sample_texcoord.y - 0.5));
                cur_offset = cur_offset * clamp(y, 0.0, 1.0);
            }
            #if defined(ENABLE_PROTECTMASK)
                cur_offset = cur_offset * (1.0-mask.r);
            #endif
            sample_texcoord -= (cur_offset * u_fZoomFactor);
        }
    }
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
