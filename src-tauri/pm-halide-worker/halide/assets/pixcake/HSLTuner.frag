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

uniform sampler2D huelut_texture;
uniform sampler2D saturationlut_texture;
uniform sampler2D lumalut_texture;

uniform sampler2D constrast_texture;
uniform sampler2D invgamma_map_texture;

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


vec3 rgb2hsl(vec3 rgb)
{
    bool isGreater1;
    bool isGreater2;
    bool isGreater3;

    float fMinVal = rgb.r;
    float fMidVal = rgb.g;
    float fMaxVal = rgb.b;
    if (fMaxVal <= fMidVal)
    {
        isGreater1 = false;
        fMaxVal = rgb.g;
        fMidVal = rgb.b;
    }
    else
    {
        isGreater1 = true;
    }

    if (fMidVal <= fMinVal)
    {
        isGreater2 = false;
        float fTmpVal = fMidVal;
        fMidVal = fMinVal;
        fMinVal = fTmpVal;
    }
    else
    {
        isGreater2 = true;
    }
    if (fMaxVal <= fMidVal)
    {
        isGreater3 = false;
        float fTmpVal = fMaxVal;
        fMaxVal = fMidVal;
        fMidVal = fTmpVal;
    }
    else
    {
        isGreater3 = true;
    }

    vec3 res_color;
    if (fMaxVal == fMinVal)
    {
        res_color.r = 0.0;
    }
    else
    {
        res_color.r = (fMidVal - fMinVal) / (fMaxVal - fMinVal);
    }
    if (isGreater3)
    {
        res_color.r = 2.0 - res_color.r;
    }
    if (isGreater2)
    {
        res_color.r = 4.0 - res_color.r;
    }
    if (isGreater1)
    {
        res_color.r = 6.0 - res_color.r;
    }
    res_color.g = fMaxVal;
    res_color.b = fMinVal;

    return res_color;
}

vec3 hsl2rgb(vec3 hsl)
{
    float fMinVal = hsl.b;
    float fMaxVal = hsl.g;
    float fHue = hsl.r;
    float fMidVal;

    bool isGreater1;
    bool isGreater2;
    bool isGreater3;

    if (fHue > 6.0)
    {
        fHue = fHue - 6.0;
        if (fHue > 6.0)
        {
            fHue = fHue - 6.0;
        }
    }
    if (fHue <= 3.0)
    {
        isGreater1 = false;
    }
    else
    {
        isGreater1 = true;
        fHue = 6.0 - fHue;
    }
    if (fHue <= 2.0)
    {
        isGreater2 = false;
    }
    else
    {
        isGreater2 = true;
        fHue = 4.0 - fHue;
    }

    if (fHue <= 1.0)
    {
        isGreater3 = false;
    }
    else
    {
        isGreater3 = true;
        fHue = 2.0 - fHue;
    }
    fMidVal = fHue * (fMaxVal - fMinVal) + fMinVal;
    if (isGreater3)
    {
        float fTmpVal = fMidVal;
        fMidVal = fMaxVal;
        fMaxVal = fTmpVal;
    }
    if (isGreater2)
    {
        float fTmpVal = fMinVal;
        fMinVal = fMaxVal;
        fMaxVal = fTmpVal;
    }
    if (isGreater1)
    {
        float fTmpVal = fMidVal;
        fMidVal = fMinVal;
        fMinVal = fTmpVal;
    }
    vec3 res_color;
    res_color.r = fMaxVal;
    res_color.g = fMidVal;
    res_color.b = fMinVal;

    return res_color;
}

vec3 hsltuner(vec3 hsl)
{
    float min_val = hsl.b;
    float max_val = hsl.g;
    float diff_val = max_val - min_val;
    vec3 res_hsl = hsl;
    if (diff_val != 0.0)
    {
        float fHue = hsl.r * 12.0;

        //先计算色相的小数与整数部分，用于mapping的插值计算
        vec2 coord;
        coord.x = fHue / 73.0;
        coord.y = 0.5;
        //插值出色相、饱和度、亮度
        //映射表插值得到的色相值
        float fHueMapping = texture2D(huelut_texture, coord).r;

        //映射表插值得到的饱和度
        float fSaturationMapping = texture2D(saturationlut_texture, coord).r;

        //映射表插值得到的亮度值
        float fLumaMapping = texture2D(lumalut_texture, coord).r;

        if (fLumaMapping != 0.0)
        {
            //差值的四次方
            float fBiquadraticDiff;

            fBiquadraticDiff = (2.0 - diff_val) * diff_val * (2.0 - (2.0 - diff_val) * diff_val);
            fLumaMapping = fLumaMapping * (fBiquadraticDiff * (2.0 - fBiquadraticDiff));
            float fMindiff = min_val * ((1.0 - min_val) * fLumaMapping + 1.0);
            float fMaxdiff = max_val * ((1.0 - max_val) * fLumaMapping + 1.0);
            min_val = fMindiff * (fLumaMapping * (1.0 - fMindiff) + 1.0);
            max_val = fMaxdiff * (fLumaMapping * (1.0 - fMaxdiff) + 1.0);
        }
        if (fSaturationMapping >= 0.0)
        {
            if (fSaturationMapping > 0.0)
            {
                //通过公式 (max-min)/max计算得到的饱和度
                float fSaturVal = (max_val - min_val) / max_val;
                float fMultiplMax = max_val * 16.0;
                if (fMultiplMax > 1.0)
                {
                    fMultiplMax = 1.0;
                }

                min_val = max_val - fSaturVal / (1.0 - (1.0 - min_val) * (fSaturationMapping * 0.83333331) * ((2.0 - fMultiplMax) * fMultiplMax) * (1.0 - fSaturVal)) * max_val;
            }
        }
        else
        {
            float fAvgVal = (min_val + max_val) * 0.5;
            min_val = min_val + (min_val - fAvgVal) * fSaturationMapping;
            max_val = max_val + (max_val - fAvgVal) * fSaturationMapping;
        }
        res_hsl.b = min_val;
        res_hsl.g = max_val;
        res_hsl.r = fHueMapping;
    }

    return res_hsl;
}


void main()
{
    vec4 org_color = texture2D(s_texture,v_texcoord);
    //gl_FragColor = org_color;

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


    vec3 hsl = rgb2hsl(res_color);

    vec3 tuner_hsl = hsltuner(hsl);

    res_color = hsl2rgb(tuner_hsl);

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

    gl_FragColor = vec4(res_color, org_color.a);

}
