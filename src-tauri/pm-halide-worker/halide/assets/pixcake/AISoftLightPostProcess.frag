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
uniform sampler2D s_texture_src;
uniform sampler2D s_texture_blur_orig;
uniform sampler2D s_texture_blur_soft;
uniform float u_blendDegree;
uniform float u_softlight_alpha;
varying vec2 v_texcoord;

void main()
{
    float slider = clamp(u_blendDegree, 0.0, 1.0);
    float s = slider * slider;
    vec3 orig      = texture2D(s_texture,           v_texcoord).rgb;
    vec3 softFloat = texture2D(s_texture_src,       v_texcoord).rgb;
    vec3 blurOrig  = texture2D(s_texture_blur_orig, v_texcoord).rgb;
    vec3 blurSoft  = texture2D(s_texture_blur_soft, v_texcoord).rgb;
    vec3 detail    = (orig - blurOrig) * u_softlight_alpha;
    vec3 lowfreq   = mix(blurOrig, blurSoft, s);
    vec3 faceRelight = detail + lowfreq;
    float t = clamp((slider - 0.8) / 0.2, 0.0, 1.0);
    gl_FragColor = vec4(clamp(mix(faceRelight, softFloat, t), 0.0, 1.0), 1.0);
}
