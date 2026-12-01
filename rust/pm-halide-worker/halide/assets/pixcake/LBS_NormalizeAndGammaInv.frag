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

uniform sampler2D s_src_tex;
uniform sampler2D s_src_org_tex;
uniform sampler2D s_lut_tex;
uniform float fLutMaxValue;


void main(void)
{
    vec4 src_rgb = texture2D(s_src_tex, v_texcoordOut);
    vec4 src_rgb_org = texture2D(s_src_org_tex, v_texcoordOut);
    
    vec3 dst;
    if (src_rgb.a > 0.0)
    {
        dst = src_rgb.rgb / src_rgb.a;
        
        vec3 idx_i = floor(dst);
        vec3 idx_x = dst - idx_i;
        idx_i = idx_i * fLutMaxValue;
        
        dst.r = texture2D(s_lut_tex, vec2(idx_x.r, idx_i.r)).r;
        dst.g = texture2D(s_lut_tex, vec2(idx_x.g, idx_i.g)).g;
        dst.b = texture2D(s_lut_tex, vec2(idx_x.b, idx_i.b)).b;
    }
    else
    {
        dst = src_rgb_org.rgb;
    }
    gl_FragColor = vec4(dst, src_rgb_org.a);
}

