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


uniform sampler2D s_texture;
uniform sampler2D s_texMask;
#if defined HAVE_FACE_PARSING_MASK_TEXTURE
uniform sampler2D s_texFPMask;
uniform sampler2D s_texFaceMask;
varying vec2 v_faceTextureCoord;
#endif

#if defined HAVE_BRIGHTNESS_VALUE_ONLY || defined HAVE_BRIGHTNESS_AND_CONTRAST_VALUES
    uniform sampler2D s_texBrightness;
#endif
#if defined HAVE_CONTRAST_VALUE_ONLY || defined HAVE_BRIGHTNESS_AND_CONTRAST_VALUES
    uniform sampler2D s_texContrast;
#endif

varying vec2 v_texCoord;

void main()
{
    vec4 srcColor = texture2D(s_texture, v_texCoord);
    float maskAlpha = texture2D(s_texMask, v_texCoord).r;

#if defined HAVE_FACE_PARSING_MASK_TEXTURE
    vec4 fpMaskColor = texture2D(s_texFPMask, v_faceTextureCoord);
    vec4 faceMaskColor = texture2D(s_texFaceMask, v_faceTextureCoord);
    maskAlpha = clamp(fpMaskColor.a * 0.39 + fpMaskColor.g * 0.39 + fpMaskColor.b * 0.39 + faceMaskColor.g * 0.39 + maskAlpha, 0.0, 1.0);
#endif

    if(maskAlpha > 0.001){
        float w = 1.0 - (max(max(srcColor.r, srcColor.g), srcColor.b) + min(min(srcColor.r, srcColor.g), srcColor.b)) * 0.5;
        w = clamp(w, 0.0, 1.0);

        vec3 dstColor = srcColor.rgb;

#if defined HAVE_BRIGHTNESS_VALUE_ONLY || defined HAVE_BRIGHTNESS_AND_CONTRAST_VALUES
        dstColor.r = texture2D(s_texBrightness, vec2(dstColor.r, 0.5)).r;
        dstColor.g = texture2D(s_texBrightness, vec2(dstColor.g, 0.5)).r;
        dstColor.b = texture2D(s_texBrightness, vec2(dstColor.b, 0.5)).r;
#endif
#if defined HAVE_CONTRAST_VALUE_ONLY || defined HAVE_BRIGHTNESS_AND_CONTRAST_VALUES
        dstColor.r = texture2D(s_texContrast, vec2(dstColor.r, 0.5)).r;
        dstColor.g = texture2D(s_texContrast, vec2(dstColor.g, 0.5)).r;
        dstColor.b = texture2D(s_texContrast, vec2(dstColor.b, 0.5)).r;
#endif
        dstColor = mix(srcColor.rgb, dstColor, w);
        gl_FragColor = vec4(mix(srcColor.rgb, dstColor, maskAlpha), srcColor.a);
    }
    else{
        gl_FragColor = vec4(srcColor.rgb, srcColor.a);
    }
}