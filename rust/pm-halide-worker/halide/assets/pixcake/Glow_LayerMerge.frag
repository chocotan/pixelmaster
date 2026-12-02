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

uniform sampler2D small_img;
uniform sampler2D big_img;

vec3 ScreenBlend(vec3 base, vec3 over)
{
    return vec3(1.0) - (vec3(1.0) - base) * (vec3(1.0) - over);
}

void main(void)
{
    vec4 small_color = texture2D(small_img, v_texcoordOut);
    vec4 big_color = texture2D(big_img, v_texcoordOut);
    vec3 dst_color = ScreenBlend(big_color.rgb, small_color.rgb);
    gl_FragColor = vec4(dst_color, big_color.a);
}

