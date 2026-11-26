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

uniform sampler2D rgb_img;
uniform sampler2D acr3_lut;  // ACR3 查找表纹理 (可选,用于查表方式)

const mat3 sRGB_to_ProPhoto = mat3(
    0.5290189743, 0.0982636809, 0.0168586187,
    0.3302165866, 0.8732445240, 0.1177721843,
    0.1407644302, 0.0284917951, 0.8653692007
);


float ACR3_Inverse(float y)
{
    if (y <= 0.0) return 0.0;
    if (y >= 1.0) return 1.0;

    float index = floor(y * 65535.0);
    float row = floor(index / 256.0);
    float col = mod(index, 256.0);

    float tex_x = (col + 0.5) / 256.0;
    float tex_y = (row + 0.5) / 256.0;

    return texture2D(acr3_lut, vec2(tex_x, tex_y)).r;
}

float sRGB_to_Linear(float srgb)
{
    if (srgb <= 0.04045)
        return srgb / 12.92;
    else
        return pow((srgb + 0.055) / 1.055, 2.4);
}

float Linear_to_sRGB(float linear)
{
    if (linear <= 0.0031308)
        return linear * 12.92;
    else
        return 1.055 * pow(linear, 1.0 / 2.4) - 0.055;
}

void RGBToneLUT(float r, float g, float b, out float dst_r, out float dst_g, out float dst_b)
{
    if (r >= g)
    {
        if (g > b)
        {
            // Case 1: r >= g > b
            float lg = r, md = g, sm = b;
            float dst_lg = ACR3_Inverse(lg);
            float dst_sm = ACR3_Inverse(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_r = dst_lg; dst_g = dst_md; dst_b = dst_sm;
        }
        else if (b > r)
        {
            // Case 2: b > r >= g
            float lg = b, md = r, sm = g;
            float dst_lg = ACR3_Inverse(lg);
            float dst_sm = ACR3_Inverse(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_b = dst_lg; dst_r = dst_md; dst_g = dst_sm;
        }
        else if (b > g)
        {
            // Case 3: r >= b > g
            float lg = r, md = b, sm = g;
            float dst_lg = ACR3_Inverse(lg);
            float dst_sm = ACR3_Inverse(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_r = dst_lg; dst_b = dst_md; dst_g = dst_sm;
        }
        else
        {
            // Case 4: r == g == b
            dst_r = ACR3_Inverse(r);
            dst_g = dst_r;
            dst_b = dst_g;
        }
    }
    else
    {
        if (r >= b)
        {
            // Case 5: g > r >= b
            float lg = g, md = r, sm = b;
            float dst_lg = ACR3_Inverse(lg);
            float dst_sm = ACR3_Inverse(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_g = dst_lg; dst_r = dst_md; dst_b = dst_sm;
        }
        else if (b > g)
        {
            // Case 6: b > g > r
            float lg = b, md = g, sm = r;
            float dst_lg = ACR3_Inverse(lg);
            float dst_sm = ACR3_Inverse(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_b = dst_lg; dst_g = dst_md; dst_r = dst_sm;
        }
        else
        {
            // Case 7: g >= b > r
            float lg = g, md = b, sm = r;
            float dst_lg = ACR3_Inverse(lg);
            float dst_sm = ACR3_Inverse(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_g = dst_lg; dst_b = dst_md; dst_r = dst_sm;
        }
    }
}

void main(void)
{
    vec4 src_color = texture2D(rgb_img, v_texcoordOut);

    // Step 1: sRGB Gamma Decode (sRGB → Linear RGB)
    float r_linear = sRGB_to_Linear(src_color.r);
    float g_linear = sRGB_to_Linear(src_color.g);
    float b_linear = sRGB_to_Linear(src_color.b);

    // Step 2: Color Space Conversion (Linear sRGB → Linear ProPhoto RGB)
    vec3 proPhoto = sRGB_to_ProPhoto * vec3(r_linear, g_linear, b_linear);

    // Step 3: ACR3 Tone Curve Inverse (RGB-aware, 保持色相)
    float dst_r, dst_g, dst_b;
    RGBToneLUT(proPhoto.r, proPhoto.g, proPhoto.b, dst_r, dst_g, dst_b);

    gl_FragColor = vec4(dst_r, dst_g, dst_b, 1.0);
//    gl_FragColor = vec4(proPhoto, 1.0);
}

