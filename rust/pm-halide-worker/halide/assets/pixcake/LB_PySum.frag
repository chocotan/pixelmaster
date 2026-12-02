//#if __VERSION__ >= 130
//#define texture2D texture
//#define varying in
//#define gl_FragColor FragColor
//out vec4 FragColor;
//#endif


varying vec2 v_texcoordOut;
varying vec2 v_src_coord;

uniform sampler2D s_pre_sum_tex;
uniform sampler2D s_new_tex;
uniform vec2 alpha; /// 分前景和后景
//uniform vec2 img_size;


void main(void)
{
    vec4 sum = texture2D(s_pre_sum_tex, v_src_coord);
    vec4 rgba = texture2D(s_new_tex, v_src_coord);
    
    
    rgba = rgba * alpha;
    if (rgba.a > 1.0)
    {
        rgba.rgb = rgba.rgb / rgba.a;
        rgba.a = 1.0;
    }
    
    float max_val = max(rgba.r, max(rgba.g, rgba.b));
    if (max_val > 1.0)
    {
        rgba.rgb = rgba.rgb / max_val;
    }
    
    float weight = 1.0 - sum.a;
    sum += rgba * weight;
    gl_FragColor = sum;
}

