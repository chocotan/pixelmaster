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

varying vec2 v_texcoordOut;
uniform sampler2D s_texture;

varying highp vec4 v_textureShift_1;
varying highp vec4 v_textureShift_2;
varying highp vec4 v_textureShift_3;
varying highp vec4 v_textureShift_4;

void main()
{
#if defined(USE_ALPHA_WEIGHT)
	vec4 cur_color = texture2D(s_texture, v_texcoordOut);
	float org_mask_weight = cur_color.a;
    vec3 org_color = cur_color.rgb;
	
	vec3 sum_color = org_color * org_mask_weight;
    float sum_weight = org_mask_weight;
    
	cur_color = texture2D(s_texture, v_textureShift_1.xy);
    sum_color += cur_color.rgb * cur_color.a;
    sum_weight += cur_color.a;
    
	cur_color = texture2D(s_texture, v_textureShift_1.zw);
    sum_color += cur_color.rgb * cur_color.a;
    sum_weight += cur_color.a;
	
	cur_color = texture2D(s_texture, v_textureShift_2.xy);
    sum_color += cur_color.rgb * cur_color.a;
    sum_weight += cur_color.a;
    
	cur_color = texture2D(s_texture, v_textureShift_2.zw);
    sum_color += cur_color.rgb * cur_color.a;
    sum_weight += cur_color.a;
	
    cur_color = texture2D(s_texture, v_textureShift_3.xy);
    sum_color += cur_color.rgb * cur_color.a;
    sum_weight += cur_color.a;
    
	cur_color = texture2D(s_texture, v_textureShift_3.zw);
    sum_color += cur_color.rgb * cur_color.a;
    sum_weight += cur_color.a;
	
	cur_color = texture2D(s_texture, v_textureShift_4.xy);
    sum_color += cur_color.rgb * cur_color.a;
    sum_weight += cur_color.a;
    
	cur_color = texture2D(s_texture, v_textureShift_4.zw);
    sum_color += cur_color.rgb * cur_color.a;
    sum_weight += cur_color.a;

    sum_weight += 0.00001;
    gl_FragColor = vec4(mix(org_color, sum_color / sum_weight, org_mask_weight), 1.0);
#else
	vec3 sum = texture2D(s_texture, v_texcoordOut).rgb; 
	sum += texture2D(s_texture, v_textureShift_1.xy).rgb; 
	sum += texture2D(s_texture, v_textureShift_1.zw).rgb; 
	sum += texture2D(s_texture, v_textureShift_2.xy).rgb; 
	sum += texture2D(s_texture, v_textureShift_2.zw).rgb; 
	sum += texture2D(s_texture, v_textureShift_3.xy).rgb; 
	sum += texture2D(s_texture, v_textureShift_3.zw).rgb; 
	sum += texture2D(s_texture, v_textureShift_4.xy).rgb; 
	sum += texture2D(s_texture, v_textureShift_4.zw).rgb; 
	
	gl_FragColor = vec4(sum * 0.1111, 1.0);
#endif
}