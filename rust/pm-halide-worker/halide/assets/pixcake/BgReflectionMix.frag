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

varying vec2 v_texcoordSrc;
uniform sampler2D effectTexture;
uniform sampler2D portraitTexture;

uniform sampler2D reflectionTexture;
uniform sampler2D originTexture;
uniform int IsTransparent;
uniform int IsMono;

float CalcItem(float foregroundColor, float reflectionColor, float foregroundAlpha, float reflectionAlpha)
{
    float first = foregroundAlpha * foregroundColor + reflectionAlpha * reflectionColor * (1.0 - foregroundAlpha);
    float second = 1.0 - (1.0 - foregroundAlpha) * (1.0 - reflectionAlpha);
    return first / max(second, 1e-5);
}

vec3 CalcRgb(vec3 foregroundColor, vec3 reflectionColor, float foregroundAlpha, float reflectionAlpha)
{
    float finalR = CalcItem(foregroundColor.r, reflectionColor.r, foregroundAlpha, reflectionAlpha);
    float finalG = CalcItem(foregroundColor.g, reflectionColor.g, foregroundAlpha, reflectionAlpha);
    float finalB = CalcItem(foregroundColor.b, reflectionColor.b, foregroundAlpha, reflectionAlpha);
    return vec3(finalR, finalG, finalB);
}

vec3 convertToGray(vec3 color)
{
    float gray = 0.299 * color.r + 0.587 * color.g + 0.114 * color.b;
    return vec3(gray, gray, gray);
}

void main()
{
    vec4 effect = texture2D(effectTexture, v_texcoordSrc);
    float portraitMask = texture2D(portraitTexture, v_texcoordSrc).r;
    vec4 reflection = texture2D(reflectionTexture, v_texcoordSrc);
    if (IsMono == 1) {
        reflection.rgb = convertToGray(reflection.rgb);
    }
    float reflectionMask = texture2D(reflectionTexture, v_texcoordSrc).a;
    vec4 origin = texture2D(originTexture, v_texcoordSrc);

    if (IsTransparent == 1) {
        vec3 finalRgb = CalcRgb(effect.rgb, reflection.rgb, portraitMask, reflectionMask);
        float finalAlpha = 1.0 - (1.0 - portraitMask) * (1.0 - reflectionMask);
        gl_FragColor = vec4(finalRgb, finalAlpha);
        return;
    }

    vec4 background_mix_reflection;
    if(reflectionMask * (1.0 - portraitMask) > 0.0)
    {
        background_mix_reflection = vec4(mix(effect * effect.a, vec4(reflection.rgb, 1.0), reflectionMask));
        // step 1 back mix reflection
//        if (1.0 - portraitMask <= 0.996)
//        {
////            vec4 back = ((effect - (origin * portraitMask)) / (1.0 - portraitMask));
//            vec4 back = effect;
//            background_mix_reflection = vec4(mix(back * back.a, vec4(reflection.rgb, 1.0), reflectionMask));
//        }
//        else
//        {
//            background_mix_reflection = vec4(mix(effect * effect.a, vec4(reflection.rgb, 1.0), reflectionMask));
//        }

        if (reflectionMask > 0.003922) 
        {
            background_mix_reflection.r =  clamp(background_mix_reflection.r, 0.0, 1.0);
            background_mix_reflection.g =  clamp(background_mix_reflection.g, 0.0, 1.0);
            background_mix_reflection.b =  clamp(background_mix_reflection.b, 0.0, 1.0);
        }

        // step 2 mix background_mix_reflection and portrait
        vec4 result = mix(background_mix_reflection, origin, portraitMask);
        gl_FragColor = result;
    } else {
        gl_FragColor = effect;
    }
}