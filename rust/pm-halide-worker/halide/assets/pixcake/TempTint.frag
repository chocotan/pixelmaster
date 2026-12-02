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
uniform sampler2D gamma_map_texture;
uniform sampler2D invconstrast_texture;
uniform sampler2D constrast_texture;
uniform sampler2D invgamma_map_texture;

uniform float r_gain1;
uniform float g_gain1;
uniform float b_gain1;
uniform float r_gain2;
uniform float g_gain2;
uniform float b_gain2;
uniform float r_gain3;
uniform float g_gain3;
uniform float b_gain3;
uniform float r_gain4;
uniform float g_gain4;
uniform float b_gain4;
uniform float u_temp;
uniform float u_tint;

uniform float u_cmat[9];

float CalMiddleMapRes(float max_val, float mid_val, float min_val, float map_max_val, float map_min_val)
{
    float diff_val = max_val - min_val;
    float res_map_mid_val = 0.0;
    if (map_max_val > map_min_val)
    {
        res_map_mid_val = map_min_val + (mid_val - min_val) * (map_max_val - map_min_val) / diff_val;
    }
    else
    {
        res_map_mid_val = map_max_val + (mid_val - max_val) * (map_min_val - map_max_val) / diff_val;
    }
    return res_map_mid_val;
}

void main()
{
    vec3 org_color = texture2D(s_texture, v_texcoord).rgb;
    float __srcA = texture2D(s_texture, v_texcoord).a;
    //float数据根据映射表更新
    float f_gamma_map_r = texture2D(gamma_map_texture, vec2(org_color.r, 0.5)).r;
    float f_gamma_map_g = texture2D(gamma_map_texture, vec2(org_color.g, 0.5)).r;
    float f_gamma_map_b = texture2D(gamma_map_texture, vec2(org_color.b, 0.5)).r;

    //加权计算更新最终的rgbfloat数据
    float raw_r = f_gamma_map_r * 0.529258310 + f_gamma_map_g * 0.33015621 + f_gamma_map_b * 0.140585480;
    float raw_g = f_gamma_map_r * 0.098386407 + f_gamma_map_g * 0.87345207 + f_gamma_map_b * 0.028161526;
    float raw_b = f_gamma_map_r * 0.016864598 + f_gamma_map_g * 0.11764175 + f_gamma_map_b * 0.865493660;


    float max_val = max(raw_r, max(raw_g, raw_b));
    float min_val = min(raw_r, min(raw_g, raw_b));

    vec3 res_color = vec3(0.0, 0.0, 0.0);
    if (max_val == min_val)
    {
        float cur_val = min_val * 65535.0;
        vec2 map_coord;
        map_coord.y = max(min(256.0, floor(floor(cur_val) / 256.0)), 0.0) / 256.0;
        map_coord.x = max(min(256.0, floor(cur_val) - (map_coord.y * 256.0)),0.0) / 256.0;

        float res_val = texture2D(invconstrast_texture, map_coord).r;
        res_color = vec3(res_val, res_val, res_val);
    }
    else
    {
        float cur_val = max_val * 65535.0;
        vec2 map_coord;
        map_coord.y = max(min(256.0, floor(floor(cur_val) / 256.0)), 0.0) / 256.0;
        map_coord.x = max(min(256.0, floor(cur_val) - (map_coord.y * 256.0)),0.0) / 256.0;
        float max_map_val = texture2D(invconstrast_texture, map_coord).r;

        cur_val = min_val * 65535.0;
        map_coord.y = max(min(256.0, floor(floor(cur_val) / 256.0)), 0.0) / 256.0;
        map_coord.x = max(min(256.0, floor(cur_val) - (map_coord.y * 256.0)),0.0) / 256.0;
        float min_map_val = texture2D(invconstrast_texture, map_coord).r;

        if (max_val == raw_r)
        {
            res_color.r = max_map_val;
            if (min_val == raw_g)
            {
                // r > b > g
                res_color.b = CalMiddleMapRes(max_val, raw_b, min_val, max_map_val, min_map_val);
                res_color.g = min_map_val;
            }
            else
            {
                // r > g > b
                res_color.g = CalMiddleMapRes(max_val, raw_g, min_val, max_map_val, min_map_val);
                res_color.b = min_map_val;
            }
        }
        else if(max_val == raw_g)
        {
            res_color.g = max_map_val;
            if (min_val == raw_r)
            {
                // g > b > r
                res_color.b = CalMiddleMapRes(max_val, raw_b, min_val, max_map_val, min_map_val);
                res_color.r = min_map_val;
            }
            else
            {
                // g > r > b
                res_color.r = CalMiddleMapRes(max_val, raw_r, min_val, max_map_val, min_map_val);
                res_color.b = min_map_val;
            }
        }
        else
        {
            res_color.b = max_map_val;
            if (min_val == raw_g)
            {
                // b > r > g
                res_color.r = CalMiddleMapRes(max_val, raw_r, min_val, max_map_val, min_map_val);
                res_color.g = min_map_val;
            }
            else
            {
                // b > g > r
                res_color.g = CalMiddleMapRes(max_val, raw_g, min_val, max_map_val, min_map_val);
                res_color.r = min_map_val;
            }
        }
    }


    vec3 res_color1 = vec3(res_color.r*r_gain1,res_color.g*g_gain1,res_color.b*b_gain1);
    vec3 res_color2 = vec3(res_color.r*r_gain2,res_color.g*g_gain2,res_color.b*b_gain2); //change tint
    vec3 res_color3 = vec3(res_color.r*r_gain3,res_color.g*g_gain3,res_color.b*b_gain3); //change temp
    vec3 res_color4 = vec3(res_color.r*r_gain4,res_color.g*g_gain4,res_color.b*b_gain4);//change tint temp

    vec3 dst_color1 =  vec3(0.0, 0.0, 0.0);
    vec3 dst_color2 =  vec3(0.0, 0.0, 0.0);
    vec3 dst_color3 =  vec3(0.0, 0.0, 0.0);
    vec3 dst_color4 =  vec3(0.0, 0.0, 0.0);
    dst_color1.r = u_cmat[0] * res_color1.r + u_cmat[1] * res_color1.g + u_cmat[2] * res_color1.b;
    dst_color1.g = u_cmat[3] * res_color1.r + u_cmat[4] * res_color1.g + u_cmat[5] * res_color1.b;
    dst_color1.b = u_cmat[6] * res_color1.r + u_cmat[7] * res_color1.g + u_cmat[8] * res_color1.b;
    dst_color2.r = u_cmat[0] * res_color2.r + u_cmat[1] * res_color2.g + u_cmat[2] * res_color2.b;
    dst_color2.g = u_cmat[3] * res_color2.r + u_cmat[4] * res_color2.g + u_cmat[5] * res_color2.b;
    dst_color2.b = u_cmat[6] * res_color2.r + u_cmat[7] * res_color2.g + u_cmat[8] * res_color2.b;
    dst_color3.r = u_cmat[0] * res_color3.r + u_cmat[1] * res_color3.g + u_cmat[2] * res_color3.b;
    dst_color3.g = u_cmat[3] * res_color3.r + u_cmat[4] * res_color3.g + u_cmat[5] * res_color3.b;
    dst_color3.b = u_cmat[6] * res_color3.r + u_cmat[7] * res_color3.g + u_cmat[8] * res_color3.b;
    dst_color4.r = u_cmat[0] * res_color4.r + u_cmat[1] * res_color4.g + u_cmat[2] * res_color4.b;
    dst_color4.g = u_cmat[3] * res_color4.r + u_cmat[4] * res_color4.g + u_cmat[5] * res_color4.b;
    dst_color4.b = u_cmat[6] * res_color4.r + u_cmat[7] * res_color4.g + u_cmat[8] * res_color4.b;

    float xtemp = (u_temp * 20.0  - (floor(u_temp * 20.0) ));
    float xtint = (u_tint * 20.0  - (floor(u_tint * 20.0) ));

    res_color = ((1.0 - u_temp) * (1.0 - u_tint) * dst_color1) + ((1.0 - u_temp) * (u_tint) * dst_color2) + ((u_temp) * (1.0 - u_tint) * dst_color3) +
                ((u_temp) * (u_tint) * dst_color4);

//    res_color = dst_color1;
    float dst_r = res_color.r;
    float dst_g = res_color.g;
    float dst_b = res_color.b;


    max_val = max(dst_r, max(dst_g, dst_b));
    min_val = min(dst_r, min(dst_g, dst_b));

    if (max_val == min_val)
    {
        float cur_val = min_val * 65535.0;
        vec2 map_coord;
        map_coord.y = max(min(256.0, floor(floor(cur_val) / 256.0)), 0.0) / 256.0;
        map_coord.x = max(min(256.0, floor(cur_val) - (map_coord.y * 256.0)),0.0) / 256.0;

        float res_val = texture2D(constrast_texture, map_coord).r;
        res_color = vec3(res_val, res_val, res_val);
    }
    else
    {
        float cur_val = max_val * 65535.0;
        vec2 map_coord;
        map_coord.y = max(min(256.0, floor(floor(cur_val) / 256.0)), 0.0) / 256.0;
        map_coord.x = max(min(256.0, floor(cur_val) - (map_coord.y * 256.0)),0.0) / 256.0;
        float max_map_val = texture2D(constrast_texture, map_coord).r;

        cur_val = min_val * 65535.0;
        map_coord.y = max(min(256.0, floor(floor(cur_val) / 256.0)), 0.0) / 256.0;
        map_coord.x = max(min(256.0, floor(cur_val) - (map_coord.y * 256.0)),0.0) / 256.0;
        float min_map_val = texture2D(constrast_texture, map_coord).r;

        if (max_val == dst_r)
        {
            res_color.r = max_map_val;
            if (min_val == dst_g)
            {
                // r > b > g
                res_color.b = CalMiddleMapRes(max_val, dst_b, min_val, max_map_val, min_map_val);
                res_color.g = min_map_val;
            }
            else
            {
                // r > g > b
                res_color.g = CalMiddleMapRes(max_val, dst_g, min_val, max_map_val, min_map_val);
                res_color.b = min_map_val;
            }
        }
        else if(max_val == dst_g)
        {
            res_color.g = max_map_val;
            if (min_val == dst_r)
            {
                // g > b > r
                res_color.b = CalMiddleMapRes(max_val, dst_b, min_val, max_map_val, min_map_val);
                res_color.r = min_map_val;
            }
            else
            {
                // g > r > b
                res_color.r = CalMiddleMapRes(max_val, dst_r, min_val, max_map_val, min_map_val);
                res_color.b = min_map_val;
            }
        }
        else
        {
            res_color.b = max_map_val;
            if (min_val == dst_g)
            {
                // b > r > g
                res_color.r = CalMiddleMapRes(max_val, dst_r, min_val, max_map_val, min_map_val);
                res_color.g = min_map_val;
            }
            else
            {
                // b > g > r
                res_color.g = CalMiddleMapRes(max_val, dst_g, min_val, max_map_val, min_map_val);
                res_color.r = min_map_val;
            }
        }
    }

    float res_r = res_color.r;
    float res_g = res_color.g;
    float res_b = res_color.b;

    //float数据根据反3A
    float inv_raw_r = res_r * 2.03448720 + res_g * (-0.72769541) + res_b * (-0.30679179);
    float inv_raw_g = res_r * (-0.22889137) + res_g * 1.23179183 + res_b * (-0.00290047);
    float inv_raw_b = res_r * (-0.00853112) + res_g * (-0.15325110) + res_b * 1.16178221;

    float cur_val = inv_raw_r * 65535.0;
    vec2 map_coord;
    map_coord.y = max(min(256.0, floor(floor(cur_val) / 256.0)), 0.0) / 256.0;
    map_coord.x = max(min(256.0, floor(cur_val) - (map_coord.y * 256.0)),0.0) / 256.0;
    res_color.r = texture2D(invgamma_map_texture, map_coord).r;

    cur_val = inv_raw_g * 65535.0;
    map_coord.y = max(min(256.0, floor(floor(cur_val) / 256.0)), 0.0) / 256.0;
    map_coord.x = max(min(256.0, floor(cur_val) - (map_coord.y * 256.0)),0.0) / 256.0;
    res_color.g = texture2D(invgamma_map_texture, map_coord).r;

    cur_val = inv_raw_b * 65535.0;
    map_coord.y = max(min(256.0, floor(floor(cur_val) / 256.0)), 0.0) / 256.0;
    map_coord.x = max(min(256.0, floor(cur_val) - (map_coord.y * 256.0)),0.0) / 256.0;
    res_color.b = texture2D(invgamma_map_texture, map_coord).r;


    gl_FragColor = vec4(res_color,__srcA);
}

