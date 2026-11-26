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

uniform sampler2D color_img;

uniform vec2 offset_r;
uniform vec2 offset_g;
uniform vec2 offset_b;

void main(void)
{
    float r = texture2D(color_img, v_texcoordOut + offset_r).r;
    float g = texture2D(color_img, v_texcoordOut + offset_g).g;
    float b = texture2D(color_img, v_texcoordOut + offset_b).b;
    gl_FragColor = vec4(r, g, b, 1.0);
}

