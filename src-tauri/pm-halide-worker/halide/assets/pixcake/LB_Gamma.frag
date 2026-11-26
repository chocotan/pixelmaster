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
varying vec2 v_src_coord;

uniform sampler2D s_texture;
uniform sampler2D depth_texture;
uniform vec3 gamma_degree1; /// gamma, saturation, enable
uniform vec3 gamma_degree2;
uniform vec3 gamma_degree3; /// gamma2.2, BokehBoost, enable


vec3 saturation_func(vec3 rgb, float depth, float degree) 
{
    if (abs(degree) < 0.0001)
    {
        return rgb;
    }

    float saturation = degree * depth + 1.0;

    float gray = dot(rgb, vec3(0.2125f, 0.7154f, 0.0721f));
    rgb = mix(vec3(gray), rgb, saturation);
    rgb = clamp(rgb, vec3(0.0), vec3(1.0));
    return rgb;
}

vec3 gammaCorrectToLinear(vec3 color) {
    vec3 linearColor;
    for (int i = 0; i < 3; ++i) {
        if (color[i] <= 0.04045)
            linearColor[i] = color[i] / 12.92;
        else
            linearColor[i] = pow((color[i] + 0.055) / 1.055, 2.4);
    }
    return linearColor;
}

vec3 rgbToXyz(vec3 rgb)
{
    vec3 linearRgb = gammaCorrectToLinear(rgb);

    // sRGB to XYZ conversion matrix
    const mat3 rgbToXyzMatrix = mat3(
        0.4124564, 0.3575761, 0.1804375,
        0.2126729, 0.7151522, 0.0721750,
        0.0193339, 0.1191920, 0.9503041
    );

    return rgbToXyzMatrix * linearRgb;
}


//float ConvertXYZToLuv(float Y)
//{
//    if ( Y <= 216.0/24389.0 )
//        return Y * 24389.0/27.0 * 0.01;
//
//    float L = pow(Y, 1.0/3.0) * 116.0 - 16.0;
//    return L * 0.01;
//}


//float get_hight_light_weight(float gray, float degree)
//{
//    float w = (1.0 - degree) * 0.45 + 0.4;
//    w = (gray - w) / (1.0 - w);
//    w = min(max(w, 0.0), 1.0);
//    w = (3.0 - 2.0 * w) * w * w * degree * 5.0 + 1.0;
//    return w;
//}

vec3 get_highlight_weight(vec3 gray, float degree)
{
    float edge0 = (1.0 - degree) * 0.45 + 0.4;
    vec3 weight = smoothstep(vec3(edge0), vec3(1.0), gray) * degree * 5.0 + 1.0;
    return weight * gray;
}

vec3 get_highlight_weight_gb(vec3 gray, float degree, float depth)
{
    float th = (1.0 - degree) * 0.45 + 0.4;
    vec3 tmp = clamp((gray - th) / (1.0 - th), vec3(0.0), vec3(1.0));
    vec3 ratio = degree * tmp * tmp * 5.0;
//    ratio *= (3.0 - tmp);
    gray = gray + ratio;
    return gray;
}


void main(void)
{
    vec4 color = texture2D(s_texture, v_src_coord);
    float depth = texture2D(depth_texture, v_src_coord).r;
    vec3 dst = color.rgb;
    
    
    
    
    if (gamma_degree1.b > 0.5)
    {
        dst.rgb = saturation_func(dst.rgb, depth, gamma_degree1.g);

        dst.r = pow(color.r, gamma_degree1.r);
        dst.g = pow(color.g, gamma_degree1.r);
        dst.b = pow(color.b, gamma_degree1.r);
    }
    if (gamma_degree2.b > 0.5f)
    {
        dst.rgb = dst.rgb / (gamma_degree2.r * (1.0 - dst.rgb) + gamma_degree2.g);
    }
    if (gamma_degree3.b > 0.5)
    {
        dst.r = pow(dst.r, gamma_degree3.r);
        dst.g = pow(dst.g, gamma_degree3.r);
        dst.b = pow(dst.b, gamma_degree3.r);
        

        dst = get_highlight_weight_gb(dst, gamma_degree3.g, depth);
        
        
//        float Y = 0.0;
//        float L = ConvertXYZToLuv(Y);
//        dst = get_highlight_weight(dst, gamma_degree3.g);
    }
    
    

    
    gl_FragColor = vec4(dst, 1.0);
}

