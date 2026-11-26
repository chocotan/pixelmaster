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
varying vec2 v_src_coord;

uniform sampler2D s_texture;
uniform vec2 gamma_degree;



vec3 get_highlight_weight_gb(vec3 gray, float degree)
{
    float th = (1.0 - degree) * 0.45 + 0.4;
    vec3 tmp = clamp((gray - th) / (1.0 - th), vec3(0.0), vec3(1.0));
    vec3 ratio = degree * tmp * tmp * 5.0;
//    ratio *= (3.0 - tmp);
    gray = gray + ratio;
    return gray;
}


void main(void)
{
    vec4 color = texture2D(s_texture, v_src_coord);
    vec3 dst = color.rgb;
    
    dst.r = pow(dst.r, gamma_degree.r);
    dst.g = pow(dst.g, gamma_degree.r);
    dst.b = pow(dst.b, gamma_degree.r);

    dst = get_highlight_weight_gb(dst, gamma_degree.g);
    
    gl_FragColor = vec4(dst, 1.0);
}

