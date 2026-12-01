#ifdef GL_ES//for discriminate GLES & GL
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
varying vec2 v_texcoord_out;
varying vec2 v_sample_offset[8];

void main()
{
	vec4 res_color = texture2D(s_texture, v_texcoord_out) * 0.18;
	
    res_color += texture2D(s_texture, v_sample_offset[0]) * 0.05;
    res_color += texture2D(s_texture, v_sample_offset[1]) * 0.09;
    res_color += texture2D(s_texture, v_sample_offset[2]) * 0.12;
    res_color += texture2D(s_texture, v_sample_offset[3]) * 0.15;
    
	res_color += texture2D(s_texture, v_sample_offset[4]) * 0.15;
    res_color += texture2D(s_texture, v_sample_offset[5]) * 0.12;
    res_color += texture2D(s_texture, v_sample_offset[6]) * 0.09;
    res_color += texture2D(s_texture, v_sample_offset[7]) * 0.05;
	
    gl_FragColor = res_color;
}


