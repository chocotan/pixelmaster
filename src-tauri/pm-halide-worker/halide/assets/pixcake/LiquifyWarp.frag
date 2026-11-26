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

#if defined(USE_WARP_FILED_TEX)
uniform sampler2D s_texWarpFiled;
uniform float u_magFactor;          // RunWarp 跑出来的 diff 的放大因子，解决部分 iOS 设备 float 相减后出现零值的问题
#endif

#if defined(DEF_CATMULL_ROM)
uniform float u_Width;
uniform float u_Height;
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
#endif

vec4 RenderTexture(vec2 texCoord)
{
#if defined(DEF_CATMULL_ROM)
    return SampleTextureCatmullRom(s_texture, texCoord, vec2(u_Width, u_Height));
#else
    return texture2D(s_texture, texCoord);
#endif
}

void main()
{
    vec2 texCoord = v_texcoordOut;
#if defined(USE_WARP_FILED_TEX)
    texCoord += texture2D(s_texWarpFiled, v_texcoordOut).xy / u_magFactor;
#endif

#if defined(DEF_PIN_EDGES)
    // TODO maybe this isn't the best way
    gl_FragColor = RenderTexture(texCoord);
#else
    #if defined(ONLY_FILL_EDGES)
    if (texCoord.x > 0.0 && texCoord.x < 1.0
    && texCoord.y > 0.0 && texCoord.y < 1.0) {
        gl_FragColor = RenderTexture(v_texcoordOut);
    }
    else {
        gl_FragColor = vec4(vec3(1.0), 1.0);
    }
    #else
    if (texCoord.x > 0.0 && texCoord.x < 1.0
    && texCoord.y > 0.0 && texCoord.y < 1.0) {
        gl_FragColor = RenderTexture(texCoord);
    } else {
        gl_FragColor = vec4(vec3(1.0), 1.0);
    }
    #endif

#endif
}