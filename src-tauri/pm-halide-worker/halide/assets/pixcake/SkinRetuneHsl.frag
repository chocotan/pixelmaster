#if defined(FRAMEBUFFER_FETCH_ADRENO)
#extension GL_EXT_shader_framebuffer_fetch : require
#define FRAMEBUFFER_FETCH
#elif defined(FRAMEBUFFER_FETCH_MALI)
#extension GL_ARM_shader_framebuffer_fetch : enable
#define FRAMEBUFFER_FETCH
#endif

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

#ifndef FRAMEBUFFER_FETCH
uniform sampler2D s_src_texture;
varying vec2 v_src_texcoord_out;
#endif

uniform sampler2D s_mask_texture;
uniform sampler2D s_texGammaMap;

uniform float u_arrHueMap[74];
uniform float u_arrSaturationMap[74];
uniform float u_arrLightnessMap[74];
uniform mat3 u_matsRGB2ProPhoto;
uniform mat3 u_matProPhoto2sRGB;

varying vec2 v_mask_texcoord_out;
uniform float u_alpha;

vec3 ApplyInv(float maxVal, float medVal, float minVal)
{
    float orgMax = maxVal;
    float orgMed = medVal;
    float orgMin = minVal;
    maxVal = texture2D(s_texGammaMap, vec2(orgMax, 0.5)).a;
    minVal = texture2D(s_texGammaMap, vec2(orgMin, 0.5)).a;
    medVal = minVal + ((maxVal - minVal) * (orgMed - orgMin) / (orgMax - orgMin));
    return vec3(maxVal, medVal, minVal);
}

vec3 Apply(float maxVal, float medVal, float minVal)
{
    float orgMax = maxVal;
    float orgMed = medVal;
    float orgMin = minVal;
    maxVal = texture2D(s_texGammaMap, vec2(orgMax, 0.5)).b;
    minVal = texture2D(s_texGammaMap, vec2(orgMin, 0.5)).b;
    medVal = minVal + ((maxVal - minVal) * (orgMed - orgMin) / (orgMax - orgMin));
    return vec3(maxVal, medVal, minVal);
}

vec3 RunInv(vec3 srcColor)
{
    float r = clamp(srcColor.r, 0.0, 1.0);
    float g = clamp(srcColor.g, 0.0, 1.0);
    float b = clamp(srcColor.b, 0.0, 1.0);
    vec3 ret;
    if(r >= g){
        if(g > b){
            ret = ApplyInv(r, g, b);
            return ret;
        }
        else if(b > r){
            ret = ApplyInv(b, r, g);
            return vec3(ret.y, ret.z, ret.x);
        }
        else if(b > g){
            ret = ApplyInv(r, b, g);
            return vec3(ret.x, ret.z, ret.y);
        }
        else{
            ret.r = texture2D(s_texGammaMap, vec2(r, 0.5)).a;
            ret.g = texture2D(s_texGammaMap, vec2(g, 0.5)).a;
            ret.b = ret.g;
            return ret;
        }
    }
    else{
        if(r >= b){
            ret = ApplyInv(g, r, b);
            return vec3(ret.y, ret.x, ret.z);
        }
        else if(b > g){
            ret = ApplyInv(b, g, r);
            return vec3(ret.z, ret.y, ret.x);
        }
        else{
            ret = ApplyInv(g, b, r);
            return vec3(ret.z, ret.x, ret.y);
        }
    }
}

vec3 Run(vec3 srcColor)
{
    float r = clamp(srcColor.r, 0.0, 1.0);
    float g = clamp(srcColor.g, 0.0, 1.0);
    float b = clamp(srcColor.b, 0.0, 1.0);
    vec3 ret;
    if(r >= g){
        if(g > b){
            ret = Apply(r, g, b);
            return ret;
        }
        else if(b > r){
            ret = Apply(b, r, g);
            return vec3(ret.y, ret.z, ret.x);
        }
        else if(b > g){
            ret = Apply(r, b, g);
            return vec3(ret.x, ret.z, ret.y);
        }
        else{
            ret.r = texture2D(s_texGammaMap, vec2(r, 0.5)).b;
            ret.g = texture2D(s_texGammaMap, vec2(g, 0.5)).b;
            ret.b = ret.g;
            return ret;
        }
    }
    else{
        if(r >= b){
            ret = Apply(g, r, b);
            return vec3(ret.y, ret.x, ret.z);
        }
        else if(b > g){
            ret = Apply(b, g, r);
            return vec3(ret.z, ret.y, ret.x);
        }
        else{
            ret = Apply(g, b, r);
            return vec3(ret.z, ret.x, ret.y);
        }
    }
}

vec3 RGB2HSL(float r, float g, float b)
{
    float fMax = max(max(r, g), b);
    float fMin = min(min(r, g), b);
    vec3 ret;
    if(fMax == fMin)
        ret.x = 0.0;
    else if(fMax == r)
        ret.x = (g - b) / (fMax - fMin);
    else if(fMax == g)
        ret.x = (b - r) / (fMax - fMin) + 2.0;
    else
        ret.x = (r - g) / (fMax - fMin) + 4.0;

    while(ret.x < 0.0)
        ret.x  = ret.x + 6.0;

    ret.y = fMax;
    ret.z = fMin;

    return ret;
}

vec3 HSL2RGB(float hueVal, float maxVal, float minVal)
{
    float r;
    float g;
    float b;

    float fHue = hueVal;
    float fMax = maxVal;
    float fMin = minVal;

    float fDiff = fMax - fMin;

    while(fHue > 6.0){
        fHue = fHue - 6.0;
    }

    if((fHue >= 3.0) && (fHue <= 5.0)){
        b = fMax;
        if(fHue <= 4.0){
            r = fMin;
            g = r - (fHue - 4.0) * fDiff;
        }
        else{
            g = fMin;
            r = g + (fHue - 4.0) * fDiff;
        }
    }
    else if((fHue >= 1.0) && (fHue < 3.0)){
        g = fMax;
        if(fHue <= 2.0){
            b = fMin;
            r = b - (fHue - 2.0) * fDiff;
        }
        else{
            r = fMin;
            b = r + (fHue - 2.0) * fDiff;
        }
    }
    else{
        r = fMax;
        if(fHue > 5.0){
            g = fMin;
            b = g - (fHue - 6.0) * fDiff;
        }
        else{
            b = fMin;
            g = b + fHue * fDiff;
        }
    }

    return vec3(r, g, b);
}

vec3 sRGB2ProPhoto2HSL(vec3 srcColor)
{
    // Inv sRGB Gamma
    float r = texture2D(s_texGammaMap, vec2(srcColor.r, 0.5)).g;
    float g = texture2D(s_texGammaMap, vec2(srcColor.g, 0.5)).g;
    float b = texture2D(s_texGammaMap, vec2(srcColor.b, 0.5)).g;
    // Linear sRGB 2 Linear ProPhoto
    vec3 lp_rgb = vec3(r, g, b) * u_matsRGB2ProPhoto;
    // Inv Tone Curve
    vec3 tcColor = RunInv(lp_rgb);
    // ProPhoto 2 HSL
    vec3 hsl = RGB2HSL(tcColor.r, tcColor.g, tcColor.b);
    return hsl;
}

vec3 HSL2ProPhoto2sRGB(vec3 hslColor)
{
    // HSL 2 ProPhoto
    vec3 rgb = HSL2RGB(hslColor.r, hslColor.g, hslColor.b);
    // Tone Curve
    vec3 tcColor = Run(rgb);
    // Linear ProPhoto 2 Linear sRGB
    vec3 ls_rgb = tcColor * u_matProPhoto2sRGB;

    float r = clamp(ls_rgb.r, 0.0, 1.0);
    float g = clamp(ls_rgb.g, 0.0, 1.0);
    float b = clamp(ls_rgb.b, 0.0, 1.0);
    r = texture2D(s_texGammaMap, vec2(r, 0.5)).r;
    g = texture2D(s_texGammaMap, vec2(g, 0.5)).r;
    b = texture2D(s_texGammaMap, vec2(b, 0.5)).r;
    return vec3(r, g, b);
}

vec3 RunHslTuner(vec3 hslColor)
{
    float fDiff = hslColor.y - hslColor.z;
    if(fDiff != 0.0){
        float fHue = hslColor.x;
        float fMax = hslColor.y;
        float fMin = hslColor.z;

        fHue = hslColor.x * 12.0;
        int nHueInteger = int(fHue);
        float fHueDecimal = fHue - float(nHueInteger);
        float fHueMapping = u_arrHueMap[nHueInteger] + fHueDecimal * (u_arrHueMap[nHueInteger + 1] - u_arrHueMap[nHueInteger]);
        float fLightnessMapping = u_arrLightnessMap[nHueInteger] + fHueDecimal * (u_arrLightnessMap[nHueInteger + 1] - u_arrLightnessMap[nHueInteger]);
        if(fLightnessMapping != 0.0){
            float fBiquadraticDiff = (2.0 - fDiff) * fDiff * (2.0 - (2.0 - fDiff) * fDiff);
            fLightnessMapping = fLightnessMapping * (fBiquadraticDiff * (2.0 - fBiquadraticDiff));
             fMin = fMin * ((1.0 - fMin) * fLightnessMapping + 1.0);
             fMin = fMin * ((1.0 - fMin) * fLightnessMapping + 1.0);
             fMax = fMax * ((1.0 - fMax) * fLightnessMapping + 1.0);
             fMax = fMax * ((1.0 - fMax) * fLightnessMapping + 1.0);
        }
        float fSaturationMapping = u_arrSaturationMap[nHueInteger] + fHueDecimal * (u_arrSaturationMap[nHueInteger + 1] - u_arrSaturationMap[nHueInteger]);
        if(fSaturationMapping > 0.0){
            float fSatur = (fMax - fMin) / fMax;
            float fMultiplMax = min(fMax * 16.0, 1.0);

            float k = 1.0 -
                      (1.0 - fMin) * (fSaturationMapping * 0.83333331) * ((2.0 - fMultiplMax) * fMultiplMax) *
                      (1.0 - fSatur);

            fMin = fMax - fSatur / k * fMax;
        }
        else{
            float fAvg = (fMin + fMax) * 0.5;
            fMin = fMin + (fMin - fAvg) * fSaturationMapping;
            fMax = fMax + (fMax - fAvg) * fSaturationMapping;
        }

        return vec3(fHueMapping, fMax, fMin);
    }
    return hslColor;
}

float GetMaskWeight()
{
    vec4 mask_color = texture2D(s_mask_texture, v_mask_texcoord_out);
#if defined MASK_R
    return mask_color.r;
#elif defined MASK_G
    return mask_color.g;
#elif defined MASK_B
    return mask_color.b;
#elif defined MASK_A
    return mask_color.a;
#elif defined MASK_RG
    return clamp(mask_color.r + mask_color.g, 0.0, 1.0);
#elif defined MASK_RB
    return clamp(mask_color.r + mask_color.b, 0.0, 1.0);
#elif defined MASK_RA
    return clamp(mask_color.r + mask_color.a, 0.0, 1.0);
#elif defined MASK_GB
    return clamp(mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined MASK_GA
    return clamp(mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined MASK_BA
    return clamp(mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_RGB
    return clamp(mask_color.r + mask_color.g + mask_color.b, 0.0, 1.0);
#elif defined MASK_RGA
    return clamp(mask_color.r + mask_color.g + mask_color.a, 0.0, 1.0);
#elif defined MASK_RBA
    return clamp(mask_color.r + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_GBA
    return clamp(mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#elif defined MASK_RGBA
    return clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
#else
    return mask_color.r;
#endif
}

void main()
{
#ifdef FRAMEBUFFER_FETCH

#if defined(FRAMEBUFFER_FETCH_ADRENO)
    vec4 src_color = gl_LastFragData[0];
#elif defined(FRAMEBUFFER_FETCH_MALI)
    vec4 src_color = gl_LastFragColorARM;
#endif

#else
    vec4 src_color = texture2D(s_src_texture, v_src_texcoord_out);
#endif

    float mask_weight = GetMaskWeight();

    if(mask_weight > 0.001){
        vec3 hsl = sRGB2ProPhoto2HSL(src_color.rgb);
        vec3 tuned = RunHslTuner(hsl);
        vec3 rgb = HSL2ProPhoto2sRGB(tuned);
        vec3 res_color = clamp(src_color.rgb + (rgb - src_color.rgb) * u_alpha, 0.0, 1.0);
        gl_FragColor = vec4(mix(src_color.rgb, res_color.rgb, mask_weight), src_color.a);
    }
    else{
        gl_FragColor = src_color;
    }
}