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
uniform sampler2D s_mask_tex;
uniform float alpha;
uniform float type;
uniform vec4 debug_para;




void main(void)
{
    vec4 rgba = texture2D(s_texture, v_src_coord);
    vec3 mask = texture2D(s_mask_tex, v_texcoordOut).rgb;
    
    
    gl_FragColor = debug_para;
    
    
    
    if (type == 3.0) /// kernel
    {
//        float idx = debug_para.r * 10.0;
//        mask = textureLod(s_mask_tex, v_texcoordOut, idx).rgb;
//        mask = mask * debug_para.g * 255.0 * 255.0;
    }
    
    if (type == 4.0) /// RadiusImage
    {
        mask.rgb = mask.rgb * 2.0;
    }
    
    vec3 new_color = mix(rgba.rgb, mask, alpha);
    gl_FragColor = vec4(new_color, rgba.a);
}

