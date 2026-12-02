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

uniform sampler2D s_texture;
uniform sampler2D s_noise_tex;
uniform sampler2D s_hsm_weight_tex;
uniform vec4 width_height;
uniform vec4 strength;
uniform vec4 threshold;


vec3 ConvertRGB2YUV(vec3 color)
{
    float R = color.r;
    float G = color.g;
    float B = color.b;
    
    float Y = 0.257 * R + 0.504 * G + 0.098 * B;    /// [0, 219/255]
    float V = 0.439 * R - 0.368 * G - 0.071 * B;    /// [-112/255, 112/255]
    float U = -0.148 * R -0.291 * G + 0.439 * B;  /// [-112/255, 112/255]
    return vec3(Y, V, U);
}


vec3 ConvertYUV2RGB(vec3 color)
{
    float Y = color.r;
    float V = color.g;
    float U = color.b;
    color.r = 1.164 * Y + 1.596 * V;
    color.g = 1.164 * Y - 0.813 * V - 0.391 * U;
    color.b = 1.164 * Y + 2.018 * U;
    color = clamp(color, 0.0, 1.0);
    return color;
}


vec4 SampleTextureCatmullRom(sampler2D tex, vec2 uv, vec2 texSize)
{
    vec2 samplePos = uv * texSize;
    vec2 texPos1 = floor(samplePos - 0.5) + 0.5;
    vec2 f = samplePos - texPos1;
    vec2 w0 = f * ( -0.5 + f * (1.0 - 0.5*f));
    vec2 w1 = 1.0 + f * f * (-2.5 + 1.5*f);
    vec2 w2 = f * ( 0.5 + f * (2.0 - 1.5*f) );
    vec2 w3 = f * f * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2;
    vec2 offset12 = w2 / (w1 + w2);
    vec2 texPos0 = texPos1 - vec2(1.0);
    vec2 texPos3 = texPos1 + vec2(2.0);
    vec2 texPos12 = texPos1 + offset12;
    texPos0 /= texSize;
    texPos3 /= texSize;
    texPos12 /= texSize;
    vec4 result = vec4(0.0);
    result += texture2D(tex, vec2(texPos0.x,  texPos0.y)) * w0.x * w0.y;
    result += texture2D(tex, vec2(texPos12.x, texPos0.y)) * w12.x * w0.y;
    result += texture2D(tex, vec2(texPos3.x,  texPos0.y)) * w3.x * w0.y;
    result += texture2D(tex, vec2(texPos0.x,  texPos12.y)) * w0.x * w12.y;
    result += texture2D(tex, vec2(texPos12.x, texPos12.y)) * w12.x * w12.y;
    result += texture2D(tex, vec2(texPos3.x,  texPos12.y)) * w3.x * w12.y;
    result += texture2D(tex, vec2(texPos0.x,  texPos3.y)) * w0.x * w3.y;
    result += texture2D(tex, vec2(texPos12.x, texPos3.y)) * w12.x * w3.y;
    result += texture2D(tex, vec2(texPos3.x,  texPos3.y)) * w3.x * w3.y;
    return result;
}

void main(void)
{
    
    ///
    vec4 rgba = texture2D(s_texture, v_texcoordOut);
    vec3 yuv = ConvertRGB2YUV(rgba.rgb);
    
    
    ///
    vec4 noise = SampleTextureCatmullRom(s_noise_tex, v_texcoordOut, width_height.rg);
    noise = (noise - vec4(0.5, 0.5, 0.5, 0.5)) * 2.0 * threshold; /// [-threshold_y, threshold_y]
//    noise.r = noise.r + noise.a;
    
    

    ///
    float hsm_index = yuv.r / (219.0/255.0);
    vec3 hsm_weight = texture2D(s_hsm_weight_tex, vec2(hsm_index, 0.5)).rgb;
    

    noise.r = noise.r * strength.r * hsm_weight.r;
    noise.g = noise.g * strength.g * hsm_weight.g;
    noise.b = noise.b * strength.b * hsm_weight.b;
    
    
    /// out
    vec3 out_color = yuv;
    out_color.r = clamp(yuv.r + noise.r, 0.0, 219.06/255.0);
    out_color.g = clamp(yuv.g + noise.g, -111.96/255.0, 111.96/255.0);
    out_color.b = clamp(yuv.b + noise.b, -111.92/255.0, 111.92/255.0);
    
    
    
    /// yvu2rgb
    out_color = ConvertYUV2RGB(out_color);
    gl_FragColor = vec4(out_color, rgba.a);
}

