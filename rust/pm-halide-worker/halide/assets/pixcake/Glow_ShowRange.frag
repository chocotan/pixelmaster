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

uniform vec4 adjust;

const lowp float flt_epsilon=0.001;
vec3 RGBtoHCV(vec3 rgb)
{
    vec4 p = (rgb.g < rgb.b) ? vec4(rgb.bg, -1.0, 0.66666667) : vec4(rgb.gb, 0.0, -0.33333333);
    vec4 q = (rgb.r < p.x) ? vec4(p.xyw, rgb.r) : vec4(rgb.r, p.yzx);
    float c = q.x - min(q.w, q.y);
    float h = abs((q.w - q.y) / (6.0 * c + flt_epsilon) + q.z);
    return vec3(h, c, q.x);
}

vec3 RGBtoHSL(vec3 rgb)
{
    vec3 hcv = RGBtoHCV(rgb);
    float l = hcv.z - hcv.y * 0.5;
    float s = hcv.y / (1.0 - abs(l * 2.0 - 1.0) + flt_epsilon);
    return vec3(hcv.x, s, l);
}

vec3 HSLtoRGB(vec3 hsl)
{
    vec3 rgb;
    float x= hsl.x * 6.0;
    rgb.r = abs(x - 3.0) - 1.0;
    rgb.g = 2.0 - abs(x - 2.0);
    rgb.b = 2.0 - abs(x - 4.0);
    rgb = clamp(rgb, 0.0, 1.0);
    float c = (1.0 - abs(2.0 * hsl.z - 1.0)) * hsl.y;
    rgb = clamp((rgb - vec3(0.5)) * vec3(c) + vec3(hsl.z), 0.0, 1.0);
    return rgb;
}


vec3 HueSaturation(vec3 color)
{
    float delta_H = adjust.r / 360.0; /// [-180, 180]
    float delta_S = adjust.g / 100.0; /// [-100, 100]
    float delta_L = adjust.b / 100.0; /// [-100, 100]
    
    vec3 new_rgb = color;
    float gray;
    if (delta_L > 0.0)
    {
        gray = delta_L;
        new_rgb = vec3(1.0) - (vec3(1.0) - color) * (1.0 - gray); /// Screen blend
    }
    else
    {
        gray = 1.0 + delta_L;
        new_rgb = color * gray;
    }
    vec3 hsl = RGBtoHSL(new_rgb);
    
    
    /// H
    hsl.r = hsl.r + delta_H;
    if (hsl.r > 1.0)
    {
        hsl.r = hsl.r - 1.0;
    }
    if (hsl.r < 0.0)
    {
        hsl.r = hsl.r + 1.0;
    }
    
    /// S
    if (delta_S >= 0.0)
    {
        hsl.g = hsl.g / (1.0 - delta_S);
    }
    else
    {
        hsl.g = hsl.g * (1.0 + delta_S);
    }
    hsl.g = max(hsl.g, 0.0);
    hsl.g = min(hsl.g, 1.0);
    
    color = HSLtoRGB(hsl);
    return color;
}

vec3 blend3(vec3 color, float pos)
{
    if (pos < 0.0)
    {
        color = mix(vec3(0.0), color, pos + 1.0);
    }
    else if(pos > 0.0)
    {
        color = mix(color, vec3(1.0), pos);
    }
    return color;
}


vec3 HueSaturationWithColorized(vec3 color)
{
    vec3 hsl = RGBtoHSL(color);
    hsl.r = adjust.r / 360.0;  /// [0, 360]
    

    vec3 hue_rgb = HSLtoRGB(vec3(hsl.r, 100.0/100.0, 50.0/100.0));

    
    /// S
    float alpha = adjust.g / 100.0; /// [0, 100]
    vec3 mixed_rgb = mix(vec3(0.5), hue_rgb, alpha);
                            
      
    /// L
    float factor = adjust.b / 100.0; /// [-100.0, 100.0]
    if (factor <= -1.0)
    {
        color = vec3(0.0);
    }
    else if(factor >= 1.0)
    {
        color = vec3(1.0);
    }
    else if(factor >= 0.0)
    {
        factor = 2.0 * (1.0 - factor) * (hsl.b - 1.0) + 1.0;
        color = blend3(mixed_rgb, factor);
    }
    else
    {
        factor = 2.0 * (1.0 + factor) * hsl.b - 1.0;
        color = blend3(mixed_rgb, factor);
    }
    return color;
}




void main(void)
{
    vec4 src_color = texture2D(rgb_img, v_texcoordOut);
    
    
//    vec3 hsl = RGBtoHSL(src_color.rgb);
//    hsl.r = 0.25f;
//    hsl.g = 1.0;
//    hsl.b = hsl.b * 0.7f;
//    src_color.rgb = HSLtoRGB(hsl);
    
    
    if ( adjust.a <= 0.5 )
    {
        src_color.rgb = HueSaturation(src_color.rgb);
    }
    else
    {
        src_color.rgb = HueSaturationWithColorized(src_color.rgb);
    }
    
    
    gl_FragColor = src_color;
}

