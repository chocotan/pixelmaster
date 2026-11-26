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



uniform sampler2D org_img;
uniform sampler2D curve_img;
uniform sampler2D hp_mask_depth_img; /// hp mask, hp depth, blur(hp mask)
//uniform sampler2D depth_paint_img;


uniform mat4 m_gamma;
uniform mat4 m_gamma_inv;

uniform float degree;
//uniform vec2 gamma_radius_th;



vec2 get_coor(float pos)
{
    float index = clamp(pos, 0.0, 1.0) * 65535.0;
    float y = floor(index / 256.0);
    float x = floor(index - y * 256.0);
    return vec2((x + 0.5) / 256.0, (y + 0.5) / 256.0);
}

vec3 RGBToneFunc(float lg, float md, float sm)
{
    float dst_lg = texture2D(curve_img, get_coor(lg)).g;
    float dst_sm = texture2D(curve_img, get_coor(sm)).g;
    float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
    return vec3(dst_lg, dst_md, dst_sm);
}


vec3 RGBToneFunc2(float lg, float md, float sm)
{
    float dst_lg = texture2D(curve_img, get_coor(lg)).a;
    float dst_sm = texture2D(curve_img, get_coor(sm)).a;
    float dst_md = dst_sm + ((dst_lg - dst_sm) * (md - sm) / (lg - sm));
    return vec3(dst_lg, dst_md, dst_sm);
}

vec3 CPURGBToneLUT(vec3 color)
{
    float r_val = color.r;
    float g_val = color.g;
    float b_val = color.b;

    float dst_r, dst_g, dst_b;
    if(r_val >= g_val)
    {
        if(g_val > b_val)
        {
            /// Case 1: r >= g > b
            vec3 tmp1 = RGBToneFunc(r_val, g_val, b_val);
            dst_r = tmp1.r;
            dst_g = tmp1.g;
            dst_b = tmp1.b;
        }
        else if(b_val > r_val)
        {
            /// Case 2: b > r >= g
            vec3 tmp2 = RGBToneFunc(b_val, r_val, g_val);
            dst_b = tmp2.r;
            dst_r = tmp2.g;
            dst_g = tmp2.b;
        }
        else if(b_val > g_val)
        {
            /// Case 3: r >= b > g
            vec3 tmp3 = RGBToneFunc(r_val, b_val, g_val);
            dst_r = tmp3.r;
            dst_b = tmp3.g;
            dst_g = tmp3.b;
        }
        else
        {
            /// Case 4: r == g == b
            dst_r = texture2D(curve_img, get_coor(r_val)).g;
            dst_g = texture2D(curve_img, get_coor(g_val)).g;
            dst_b = dst_g;
        }
    }
    else
    {
        if(r_val >= b_val)
        {
            /// Case 5: g > r >= b
            vec3 tmp4 = RGBToneFunc(g_val, r_val, b_val);
            dst_g = tmp4.r;
            dst_r = tmp4.g;
            dst_b = tmp4.b;
        }
        else if(b_val > g_val)
        {
            /// Case 6: b > g > r
            vec3 tmp5 = RGBToneFunc(b_val, g_val, r_val);
            dst_b = tmp5.r;
            dst_g = tmp5.g;
            dst_r = tmp5.b;
        }
        else
        {
            /// Case 7: g >= b > r
            vec3 tmp6 = RGBToneFunc(g_val, b_val, r_val);
            dst_g = tmp6.r;
            dst_b = tmp6.g;
            dst_r = tmp6.b;
        }
    }


    return vec3(dst_r, dst_g, dst_b);
}

vec3 CPURGBToneLUT2(vec3 color)
{
    float r_val = color.r;
    float g_val = color.g;
    float b_val = color.b;

    float dst_r, dst_g, dst_b;
    if(r_val >= g_val)
    {
        if(g_val > b_val)
        {
            /// Case 1: r >= g > b
            vec3 tmp1 = RGBToneFunc2(r_val, g_val, b_val);
            dst_r = tmp1.r;
            dst_g = tmp1.g;
            dst_b = tmp1.b;
        }
        else if(b_val > r_val)
        {
            /// Case 2: b > r >= g
            vec3 tmp2 = RGBToneFunc2(b_val, r_val, g_val);
            dst_b = tmp2.r;
            dst_r = tmp2.g;
            dst_g = tmp2.b;
        }
        else if(b_val > g_val)
        {
            /// Case 3: r >= b > g
            vec3 tmp3 = RGBToneFunc2(r_val, b_val, g_val);
            dst_r = tmp3.r;
            dst_b = tmp3.g;
            dst_g = tmp3.b;
        }
        else
        {
            /// Case 4: r == g == b
            dst_r = texture2D(curve_img, get_coor(r_val)).a;
            dst_g = texture2D(curve_img, get_coor(g_val)).a;
            dst_b = dst_g;
        }
    }
    else
    {
        if(r_val >= b_val)
        {
            /// Case 5: g > r >= b
            vec3 tmp4 = RGBToneFunc2(g_val, r_val, b_val);
            dst_g = tmp4.r;
            dst_r = tmp4.g;
            dst_b = tmp4.b;
        }
        else if(b_val > g_val)
        {
            /// Case 6: b > g > r
            vec3 tmp5 = RGBToneFunc2(b_val, g_val, r_val);
            dst_b = tmp5.r;
            dst_g = tmp5.g;
            dst_r = tmp5.b;
        }
        else
        {
            /// Case 7: g >= b > r
            vec3 tmp6 = RGBToneFunc2(g_val, b_val, r_val);
            dst_g = tmp6.r;
            dst_b = tmp6.g;
            dst_r = tmp6.b;
        }
    }


    return vec3(dst_r, dst_g, dst_b);
}

vec4 gamma(vec4 org_color)
{
    vec4 color = vec4(0.0, 0.0, 0.0, 1.0);
    color.r = texture2D(curve_img, get_coor(org_color.r)).r;
    color.g = texture2D(curve_img, get_coor(org_color.g)).r;
    color.b = texture2D(curve_img, get_coor(org_color.b)).r;


    vec4 color2 = m_gamma * color;
    color.rgb = CPURGBToneLUT(color2.rgb);
    color.rgb = clamp(color.rgb, vec3(0.0), vec3(1.0));
    return color;
}

vec4 boost(vec4 org_color, float mask)
{
//    float r = org_color.r / 65535.0;
//    float g = org_color.g / 65535.0;
//    float b = org_color.b / 65535.0;

    float gray = 0.299 * org_color.r + 0.587 * org_color.g + 0.114 * org_color.b;
    float th = (1.0 - degree) * 0.45 + 0.4;
    float color_weight = clamp((gray - th) / (1.0 - th), 0.0, 1.0);
    color_weight = (3.0 - color_weight - color_weight) * color_weight * color_weight;


    // float radius_weight = clamp((depth - gamma_radius_th.r) * gamma_radius_th.g, 0.0, 1.0);
    float radius_weight = 1.0;


    float mask_weight = 1.0 - mask;


    float weight = color_weight * radius_weight * mask_weight * degree * 5.0 + 1.0;
//    weight *= 8192.0;

    return vec4(org_color.rgb * weight, 1.0);

}


vec4 gamma_inv(vec4 gamma_inv_color)
{
    vec3 color = clamp(gamma_inv_color.rgb, vec3(0.0), vec3(1.0));
    vec3 dst_color = CPURGBToneLUT2(color);
    vec4 color2 = m_gamma_inv * vec4(dst_color, 1.0);


    dst_color.r = texture2D(curve_img, get_coor(color2.r)).b;
    dst_color.g = texture2D(curve_img, get_coor(color2.g)).b;
    dst_color.b = texture2D(curve_img, get_coor(color2.b)).b;

    dst_color = clamp(dst_color, vec3(0.0), vec3(1.0));


    return vec4(dst_color.rgb, 1.0);
}


void main(void)
{
    float mask = texture2D(hp_mask_depth_img, v_texcoordOut).r;
    vec4 org_color = texture2D(org_img, v_texcoordOut);


    vec4 gamma_color = gamma(org_color);
    vec4 boost_color = boost(gamma_color, mask);
    vec4 gamma_inv_color = gamma_inv(boost_color);



    gl_FragColor = vec4(gamma_inv_color.rgb, 1.0);
//    gl_FragColor = vec4(depth, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(boost_color.rgb, 1.0);
}

