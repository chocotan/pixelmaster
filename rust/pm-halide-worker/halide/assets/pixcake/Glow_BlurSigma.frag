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

uniform int u_sample;
uniform float u_sigma;
uniform vec2 u_step;
uniform vec4 adjust;
uniform float intensity_ratio;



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


void main()
{
    vec4 src_color = texture2D(s_texture, v_texcoord);
    float weightSum = 1.0;
    vec4 blurColor = src_color;
    
 
    for (int i = 1; i <= 1000; i++)
    {
        if (i > u_sample) break;
        float i_f = float(i);
        float weight = exp(i_f * i_f * u_sigma);
    
        vec2 offset = u_step * i_f;
        blurColor += texture2D(s_texture, v_texcoord - offset) * weight;
        blurColor += texture2D(s_texture, v_texcoord + offset) * weight;
        weightSum += 2.0 * weight;
    }
    blurColor /= weightSum;
    
    
    if (adjust.a > 0.5)
    {
//        blurColor.rgb = fract(blurColor.rgb * 255.0);
//        blurColor.rgb = fract(blurColor.rgb * 255.0);
//        blurColor.rgb = fract(blurColor.rgb * 255.0);
        
        blurColor.rgb = HueSaturationWithColorized(blurColor.rgb);
    }
    
    blurColor.rgb = blurColor.rgb * intensity_ratio;
    /// 保留原图 alpha
    gl_FragColor = vec4(blurColor.rgb, src_color.a);
}
