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
uniform float show_alpha;


void main(void)
{
    vec4 small_rgba = texture2D(s_small_tex, v_texcoordOut);
    vec4 big_rgb = texture2D(s_big_tex, v_texcoordOut);
    vec3 dst_rgb = mix(big_rgb.rgb, small_rgba.rgb, small_rgba.a);
    

    /// for debug
    dst_rgb = mix(dst_rgb, vec3(small_rgba.a, 0.0, 0.0), show_alpha);
    gl_FragColor = vec4(dst_rgb, big_rgb.a);
//    gl_FragColor = vec4(big_rgb, 1.0);
    gl_FragColor = vec4(small_rgba.rgb, 1.0);
//    gl_FragColor = vec4(small_rgba.a, 0.0, 0.0, 1.0);
}

