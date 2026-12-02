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

uniform sampler2D core_img;
uniform sampler2D blur_img;

uniform float intensity;
uniform float brightness_ratio;
uniform vec4 ContrastBrightness;
uniform float chromaticAberration;
uniform float dodge_ratio;



#define BlendColorDodgef(base, blend)     ((blend == 1.0) ? blend : min(base / (1.0 - blend), 1.0))
#define BlendColorDodge(base, blend)          vec3(BlendColorDodgef(base.r, blend.r), BlendColorDodgef(base.g, blend.g), BlendColorDodgef(base.b, blend.b))

vec3 BlackAndWhite(vec3 src_color)
{
    float gray = dot(src_color.rgb, vec3(0.298912, 0.586611, 0.114478));
    gray = clamp(gray, 0.0, 1.0);
    return vec3(gray, gray, gray);
}


vec3 Exposure(vec3 coreGlow)
{
    coreGlow = coreGlow * brightness_ratio;
    coreGlow = min(coreGlow, vec3(1.0));
    return coreGlow;
}


//uniform float u_Width;
//uniform float u_Height;
//vec4 SampleTextureCatmullRom(sampler2D tex, vec2 uv, vec2 texSize)
//{
//    vec2 samplePos = uv * texSize;
//    vec2 texPos1 = floor(samplePos - 0.5) + 0.5;
////    texPos1.g = texPos1.g;
//    vec2 f = samplePos - texPos1;
//    vec2 w0 = f * ( -0.5 + f * (1.0 - 0.5*f));
//    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5*f);
//    vec2 w2 = f * ( 0.5 + f * (2.0 - 1.5*f) );
//    vec2 w3 = f * f * (-0.5 + 0.5 * f);
//    vec2 w12 = w1 + w2;
//    vec2 offset12 = w2 / (w1 + w2);
//    vec2 texPos0 = texPos1 - vec2(1.0);
//    vec2 texPos3 = texPos1 + vec2(2.0);
//    vec2 texPos12 = texPos1 + offset12;
//    texPos0 /= texSize;
//    texPos3 /= texSize;
//    texPos12 /= texSize;
//    vec4 result = vec4(0.0);
//    result += texture2D(tex, vec2(texPos0.x,  texPos0.y)) * w0.x * w0.y;
//    result += texture2D(tex, vec2(texPos12.x, texPos0.y)) * w12.x * w0.y;
//    result += texture2D(tex, vec2(texPos3.x,  texPos0.y)) * w3.x * w0.y;
//    result += texture2D(tex, vec2(texPos0.x,  texPos12.y)) * w0.x * w12.y;
//    result += texture2D(tex, vec2(texPos12.x, texPos12.y)) * w12.x * w12.y;
//    result += texture2D(tex, vec2(texPos3.x,  texPos12.y)) * w3.x * w12.y;
//    result += texture2D(tex, vec2(texPos0.x,  texPos3.y)) * w0.x * w3.y;
//    result += texture2D(tex, vec2(texPos12.x, texPos3.y)) * w12.x * w3.y;
//    result += texture2D(tex, vec2(texPos3.x,  texPos3.y)) * w3.x * w3.y;
//    return result;
//}


//vec3 random(vec3 color, vec2 st)
//{
//    float r = fract(sin(dot(st, vec2(12.9898, 78.233))) * 43758.5453123); /// [0.0, 1.0]
//    float g = fract(sin(dot(st, vec2(23.4567, 89.123))) * 87654.5678123);
//    float b = fract(sin(dot(st, vec2(34.5678, 90.234))) * 12345.6789123);
//
//    vec3 noise = (vec3(r, g, b) - 0.5) / 127.5;
////    noise = noise / 255.0;
////    noise = noise * color;
//    color = clamp(color + noise, vec3(0.0), vec3(1.0));
//    return color;
//}



float ApplyForwardCurve(vec3 para, float value)
{
    float m0 = para.r;
    float m1 = para.g;
    float midpoint_input = para.b;
    
    if (value <= midpoint_input)
    {
        return value * m0;
    }

    float x0 = midpoint_input;
    float x1 = 1.0;
    float y0 = x0 * m0;
    float y1 = 1.0;

    float range = x1 - x0;
     m0 = m0 * range;
     m1 = m1 * range;

    float t = (value - x0) / range;
    float t2 = t * t;
    float t3 = t2 * t;


    float h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    float h10 = t3 - 2.0 * t2 + t;
    float h01 = -2.0 * t3 + 3.0 * t2;
    float h11 = t3 - t2;

    float result = h00 * y0 + h01 * y1 + h10 * m0 + h11 * m1;
    return result;
}


vec3 ApplyBrightnessAdjustment(vec3 value)
{
    if (ContrastBrightness.r == 0.0)
    {
        return value;
    }

    value.r = ApplyForwardCurve(ContrastBrightness.gba, value.r);
    value.g = ApplyForwardCurve(ContrastBrightness.gba, value.g);
    value.b = ApplyForwardCurve(ContrastBrightness.gba, value.b);
    return value;
}




void main(void)
{
    vec3 coreGlow = texture2D(core_img, v_texcoordOut).rgb;
    coreGlow = Exposure(coreGlow);
    coreGlow = BlackAndWhite(coreGlow);
    if (brightness_ratio > 1.0)
    {
        coreGlow = Exposure(coreGlow);
    }
    coreGlow = coreGlow * intensity;  /// boom 模式才有, intensity 只有在执行混合操作前才需要乘以

    
    
    
    
    
    
    vec3 outherGlow = texture2D(blur_img, v_texcoordOut).rgb;
    vec3 dodge_color = BlendColorDodge(outherGlow, coreGlow);
    outherGlow = mix(outherGlow, dodge_color, dodge_ratio);
    vec3 outherGlow2 = outherGlow;
    
    
    
    if (brightness_ratio > 0.0)
    {
        outherGlow = Exposure(outherGlow);
        outherGlow = ApplyBrightnessAdjustment( outherGlow );
    }
    
    
    if (chromaticAberration > 0.5)
    {
        
    }


    outherGlow = min(outherGlow, vec3(1.0));
    
//    outherGlow.rgb = fract(outherGlow.rgb * 255.0);
    
    gl_FragColor = vec4(outherGlow, 1.0);
//    gl_FragColor = vec4(coreGlow, 1.0);
    gl_FragColor = vec4(outherGlow2, 1.0);
}

