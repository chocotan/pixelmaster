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
uniform sampler2D s_radius_image_tex;

uniform vec3 gamma_degree1;
uniform vec3 gamma_degree2;
uniform vec3 gamma_degree3;

uniform float xTransverse;
uniform float yTransverse;
uniform float ca_max_offset;
uniform float distortion;
uniform vec2 viewportSize;



//vec3 linearToGammaCorrect(vec3 color) {
//    vec3 gammaColor;
//    for (int i = 0; i < 3; ++i) {
//        if (color[i] <= 0.0031308)
//            gammaColor[i] = 12.92 * color[i];
//        else
//            gammaColor[i] = 1.055 * pow(color[i], 1.0/2.4) - 0.055;
//    }
//    return gammaColor;
//}

//vec3 xyzToRgb(vec3 xyz) {
//    // XYZ to linear RGB conversion matrix
//    const mat3 xyzToRgbMatrix = mat3(
//        3.2404542, -1.5371385, -0.4985314,
//       -0.9692660,  1.8760108,  0.0415560,
//        0.0556434, -0.2040259,  1.0572252
//    );
//
//    // Convert XYZ to linear RGB
//    vec3 linearRgb = xyzToRgbMatrix * xyz;
//
//    // Apply gamma correction to get final sRGB
//    return linearToGammaCorrect(linearRgb);
//}


//float get_highlight_weight(float gray, float degree)
//{
//    float edge0 = (1.0 - degree) * 0.45 + 0.4;
//    float weight = smoothstep(edge0, 1.0, gray) * degree * 5.0 + 1.0;
//    return weight;
//}


vec3 get_highlight_weight_inv_gb(vec3 color, float degree, vec3 org_color)
{
    if (degree == 0.0)
    {
        return color;
    }

    float th = (1.0 - degree) * 0.45 + 0.4;
    float BOOST_TEMP = (1.0 - th) * (1.0 - th) / (degree * 5.0);
    vec3 dst = th - 0.5 * BOOST_TEMP + sqrt(BOOST_TEMP * (color - th) + 0.25 * BOOST_TEMP * BOOST_TEMP);

    vec3 ret = color;
    if (org_color.r > th)
    {
        ret.r = dst.r;
    }
    if (org_color.g > th)
    {
        ret.g = dst.g;
    }
    if (org_color.b > th)
    {
        ret.b = dst.b;
    }
    return ret;
}


vec2 ff(vec2 st, float i) 
{
    float dis = distance(st, vec2(0.0));
    return st - st /(dis + 1.0) * i;
}

vec2 ff2(vec2 st, float i)
{
    float dis = distance(st, vec2(0.0));
    return st - st * dis * dis * i;
}

vec2 fisheye(vec2 uv, float distortion) 
{
    vec2 dif = (uv - vec2(0.5)) * 2.0;
    if (distortion >= 0.0)
    {
        uv = sign(dif) * ff(abs(dif), distortion/5.0);
    }
    else
    {
        uv = ff2(dif, -distortion/20.0);
    }
    uv = uv / 2.0 + vec2(0.5);
    return uv;
}


vec3 getColorFromBokeh(vec4 color, vec4 dst)
{
    if (gamma_degree3.b > 0.5f)
    {
        dst.rgb = get_highlight_weight_inv_gb(color.rgb, gamma_degree3.g, dst.rgb);
        
        dst.r = pow(dst.r, gamma_degree3.r);
        dst.g = pow(dst.g, gamma_degree3.r);
        dst.b = pow(dst.b, gamma_degree3.r);
    }
    if (gamma_degree2.b > 0.5f)
    {
        dst.rgb = (gamma_degree2.r + gamma_degree2.b) * dst.rgb / (1.0 + gamma_degree2.r * dst.rgb);
    }
    if (gamma_degree1.b > 0.5f)
    {
//        dst.rgb = xyzToRgb(dst.rgb);
        dst.r = pow(dst.r, gamma_degree1.r);
        dst.g = pow(dst.g, gamma_degree1.r);
        dst.b = pow(dst.b, gamma_degree1.r);
    }
    return dst.rgb;
}

void main(void)
{
    vec2 uv = v_src_coord;
    if (distortion != 0.0)
    {
        uv = fisheye(uv, distortion);
    }


    
    vec4 color = texture2D(s_texture, uv);
    vec3 dst;
    if (xTransverse > 0.0 || yTransverse > 0.0)
    {
        float focus = abs(texture2D(s_radius_image_tex, uv).g);
        float limit = ca_max_offset * focus;
        vec2 uvInPixels = uv * viewportSize;
        vec2 rUV = clamp((uvInPixels + vec2( xTransverse*limit, yTransverse*limit)) / viewportSize, 0.0, 1.0);
        vec2 gUV = clamp((uvInPixels + vec2(-xTransverse*limit,-yTransverse*limit)) / viewportSize, 0.0, 1.0);
        
        dst.r = getColorFromBokeh(color, texture2D(s_texture, rUV)).r;
        dst.g = getColorFromBokeh(color, texture2D(s_texture, gUV)).g;
        dst.b = getColorFromBokeh(color, color).b;
    }
    else
    {
        dst = getColorFromBokeh(color, color);
    }
    
    gl_FragColor = vec4(dst, color.a);
}

