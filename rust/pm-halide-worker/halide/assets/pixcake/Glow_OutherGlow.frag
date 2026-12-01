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
uniform sampler2D user_mask;
   

uniform float threshold;
uniform float Levels_min;
uniform float use_mask;
uniform float is_new;
uniform float brightness_ratio;


float BlackAndWhite(vec4 src_color)
{
    float gray = dot(src_color.rgb, vec3(0.298912, 0.586611, 0.114478));
    gray = clamp(gray, 0.0, 1.0);
    return gray;
}


float LevelsB(float value)
{
//    if (threshold <= 0.0)
//    {
//        return value;
//    }
    float dst = pow(value, threshold);
    return dst;
}

vec3 LevelsB3(vec3 value)
{
//    if (threshold <= 0.0)
//    {
//        return value;
//    }
    vec3 dst3;
    dst3.r = pow(value.r, threshold);
    dst3.g = pow(value.g, threshold);
    dst3.b = pow(value.b, threshold);
    return dst3;
}

vec3 LevelsMin(vec3 value)
{
    vec3 tmp = value - vec3(Levels_min);
    tmp = max(tmp, vec3(0.0));
    float scale = 1.0 / (1.0 - Levels_min);
    tmp = tmp * vec3(scale);
    return tmp;
}



void main(void)
{
    vec4 src_color = texture2D(rgb_img, v_texcoordOut);
    
    vec3 outherGlow;
    if (is_new < 0.5)
    {
        outherGlow = LevelsB3(src_color.rgb);
        
        float luminosityMask = BlackAndWhite(src_color);
        if (use_mask > 0.5)
        {
            float user_mask_value = texture2D(user_mask, v_texcoordOut).r;
            luminosityMask = luminosityMask * user_mask_value;  // MULTIPLY: luminosityMask × userMask
        }
        luminosityMask = LevelsB(luminosityMask);
        outherGlow = outherGlow * luminosityMask; /// MultiplyBlend
        outherGlow = LevelsMin(outherGlow);
    }
    else
    {
        outherGlow = src_color.rgb * brightness_ratio;
    }
    
    
    
//    outherGlow = src_color.rgb;
//    outherGlow = fract(outherGlow * 255.0);
//    outherGlow = fract(outherGlow * 255.0);
//    outherGlow = fract(outherGlow * 255.0);
    
    
    gl_FragColor = vec4(outherGlow, 1.0);
//    gl_FragColor = vec4(fg_color.a, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(bg_color_small.rgb, 1.0);
    
    
}


