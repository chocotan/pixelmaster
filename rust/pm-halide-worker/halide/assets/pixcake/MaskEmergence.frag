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
uniform float u_radius;
uniform float u_width;
uniform float u_height;
uniform int u_type;
varying vec2 v_texcoord;

const float PI = 6.283;

float gaussian(float x, float sigma) {
    return exp(-(x * x) / (2.0 * sigma * sigma));
}

void main() {
    vec2 texelSize = 1.0 / vec2(u_width, u_height);
    float sigma = u_radius;
    float kernelSum = 0.5;
    float stepf = sigma/100.0;
    stepf = stepf>1.0?stepf:1.0;
    if(sigma < 1.0)
    {
        gl_FragColor = texture2D(s_texture, v_texcoord);
        return;
    }
    for (float i = stepf; i <= sigma; i+=stepf) {
        kernelSum += gaussian(i, sigma);
    }
    kernelSum*=2.0;
    vec4 color = texture2D(s_texture, v_texcoord);
    vec2 step = vec2(0.0);
    vec2 dis = vec2(0.0);
    if(u_type>0)
    {
        // Apply horizontal blur
        step =  vec2(stepf * texelSize.x, 0.0);
    }else{
        // Apply vertical blur
        step =  vec2(0.0, stepf * texelSize.y);
    }
    for (float j = stepf; j <= sigma; j+=stepf) {
        dis += step;
        color += (texture2D(s_texture, v_texcoord + dis) + texture2D(s_texture, v_texcoord - dis)) * gaussian(j, sigma);
    }
    gl_FragColor = color/kernelSum;
}