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
uniform sampler2D acr3_lut_forward;

const mat3 ProPhoto_to_sRGB = mat3(2.0342894558905487, -0.22892475329199691, -0.0084694439045312001,
                                   -0.72730814868845073, 1.2317165835073633, -0.15332600054865642,
                                   -0.30698130720209871, -0.0027918302153664733, 1.1617954444531875
);


float ACR3_Forward(float x)
{
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;

    float index = floor(x * 65535.0);

    float row = floor(index / 256.0);
    float col = mod(index, 256.0);

    float tex_x = (col + 0.5) / 256.0;
    float tex_y = (row + 0.5) / 256.0;

    return texture2D(acr3_lut_forward, vec2(tex_x, tex_y)).g;
}


// sRGB Gamma Encode (Linear → sRGB)
float Linear_to_sRGB(float linear)
{
    if (linear <= 0.0031308)
        return linear * 12.92;
    else
        return 1.055 * pow(linear, 1.0 / 2.4) - 0.055;
}


void RGBToneLUT_Forward(float r, float g, float b, out float dst_r, out float dst_g, out float dst_b)
{
    if (r >= g)
    {
        if (g > b)
        {
            // Case 1: r >= g > b
            float lg = r, md = g, sm = b;
            float dst_lg = ACR3_Forward(lg);
            float dst_sm = ACR3_Forward(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_r = dst_lg; dst_g = dst_md; dst_b = dst_sm;
        }
        else if (b > r)
        {
            // Case 2: b > r >= g
            float lg = b, md = r, sm = g;
            float dst_lg = ACR3_Forward(lg);
            float dst_sm = ACR3_Forward(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_b = dst_lg; dst_r = dst_md; dst_g = dst_sm;
        }
        else if (b > g)
        {
            // Case 3: r >= b > g
            float lg = r, md = b, sm = g;
            float dst_lg = ACR3_Forward(lg);
            float dst_sm = ACR3_Forward(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_r = dst_lg; dst_b = dst_md; dst_g = dst_sm;
        }
        else
        {
            // Case 4: r == g == b
            dst_r = ACR3_Forward(r);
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
            float dst_lg = ACR3_Forward(lg);
            float dst_sm = ACR3_Forward(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_g = dst_lg; dst_r = dst_md; dst_b = dst_sm;
        }
        else if (b > g)
        {
            // Case 6: b > g > r
            float lg = b, md = g, sm = r;
            float dst_lg = ACR3_Forward(lg);
            float dst_sm = ACR3_Forward(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_b = dst_lg; dst_g = dst_md; dst_r = dst_sm;
        }
        else
        {
            // Case 7: g >= b > r
            float lg = g, md = b, sm = r;
            float dst_lg = ACR3_Forward(lg);
            float dst_sm = ACR3_Forward(sm);
            float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
            dst_g = dst_lg; dst_b = dst_md; dst_r = dst_sm;
        }
    }
}

void main(void)
{
    vec4 src_color = texture2D(rgb_img, v_texcoordOut);

    // Step 1: 获取 Linear ProPhoto RGB
    vec3 linear_prophoto = src_color.rgb;

    // Step 2: ACR3 Tone Curve Forward (RGB-aware, 保持色相)
    float acr3_r, acr3_g, acr3_b;
    RGBToneLUT_Forward(linear_prophoto.r, linear_prophoto.g, linear_prophoto.b, acr3_r, acr3_g, acr3_b);

    // Step 3: Color Space Conversion (ProPhoto RGB → Linear sRGB)
    vec3 linear_srgb = ProPhoto_to_sRGB * vec3(acr3_r, acr3_g, acr3_b);
    linear_srgb = clamp(linear_srgb, 0.0, 1.0);

    // Step 4: sRGB Gamma Encode (Linear sRGB → sRGB)
    float srgb_r = Linear_to_sRGB(linear_srgb.r);
    float srgb_g = Linear_to_sRGB(linear_srgb.g);
    float srgb_b = Linear_to_sRGB(linear_srgb.b);

    gl_FragColor = vec4(srgb_r, srgb_g, srgb_b, src_color.a);
//    gl_FragColor = vec4(linear_srgb, src_color.a);
}
