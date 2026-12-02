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

uniform sampler2D rgb_img;

uniform float brightness_ratio;
//uniform float intensity_ratio;



void main(void)
{
    vec3 color = texture2D(rgb_img, v_texcoordOut).rgb;

//    color = color * intensity_ratio;
    color = color * brightness_ratio;
    color = min(color, vec3(1.0));
    gl_FragColor = vec4(color, 1.0);
}

