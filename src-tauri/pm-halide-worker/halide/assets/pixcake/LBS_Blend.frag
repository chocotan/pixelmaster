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

uniform sampler2D s_small_tex;
uniform sampler2D s_big_tex;
uniform sampler2D s_mask_tex;

uniform float depth_mid;
uniform float depth_th;
uniform float extend_ratio;


void main(void)
{
    vec4 small_rgba = texture2D(s_small_tex, v_texcoordOut);
    vec4 big_rgb = texture2D(s_big_tex, v_texcoordOut);
    float depth = texture2D(s_mask_tex, v_texcoordOut).r;
    
    float depth_diff = abs(depth - depth_mid);
    float alpha = clamp((depth_diff - depth_th) * extend_ratio, 0.0f, 1.0f);
    vec3 dst_rgb = mix(big_rgb.rgb, small_rgba.rgb, alpha);
    
    gl_FragColor = vec4(dst_rgb, big_rgb.a);
//    gl_FragColor = small_rgba;
}

