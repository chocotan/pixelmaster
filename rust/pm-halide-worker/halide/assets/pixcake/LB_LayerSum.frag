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
uniform sampler2D s_mask_tex;
uniform sampler2D s_radius_tex;
uniform vec2 img_size;


float GetBlendAlpha(float radius)
{
    int search_radius = int(radius);
    float sum_mask = 0.0;
    for (int local_y = -search_radius; local_y <= search_radius; ++local_y)
    {
        for (int local_x = -search_radius; local_x <= search_radius; ++local_x)
        {
            vec2 local_coord = v_texcoordOut + vec2(local_x, local_y) / img_size.rg;
            float mask = texture2D(s_mask_tex, local_coord).r;
            sum_mask += mask;
        }
    }
    
    float lens = search_radius * 2.0 + 1.0;
    float alpha = sum_mask / (lens * lens);
    alpha = min(alpha, 1.0);
    return alpha;
}


//float GetBlendAlpha(float radius)
//{
//    int search_radius = int(radius);
////    search_radius = 50;
//    float sum_mask = 0.0;
//    for (int local_y = -search_radius; local_y <= search_radius; ++local_y)
//    {
//        for (int local_x = -search_radius; local_x <= search_radius; ++local_x)
//        {
//            vec2 local_coord = v_texcoordOut + vec2(local_x, local_y) / img_size.rg;
//            float mask = texture2D(s_mask_tex, local_coord).r;
//            
//            
//            float dis = sqrt(local_x * local_x + local_y * local_y);
//            float radius = texture2D(s_radius_tex, local_coord).b;
//            
//            sum_mask += mask;
//        }
//    }
//    
//    float lens = search_radius * 2.0 + 1.0;
//    float alpha = sum_mask / (lens * lens);
//    alpha = min(alpha, 1.0);
//    return alpha;
//}



void main(void)
{
    vec4 rgba1 = texture2D(s_pre_sum_tex, v_src_coord);
    vec4 rgba2 = texture2D(s_new_tex, v_src_coord);
    float radius = texture2D(s_radius_tex, v_texcoordOut).b;
    float alpha = GetBlendAlpha(radius);
    vec4 sum_rgb = mix(rgba2, rgba1, alpha);
    
    
//    float alpha1 = rgba1.a;
//    float alpha2 = (1.0 - alpha1);// * rgba2.a;
//    
//    vec3 sum_rgb = rgba1.rgb * vec3(alpha1) + rgba2.rgb * vec3(alpha2);
//    float sum_alpha = alpha1 + alpha2;
//    sum_rgb = sum_rgb / sum_alpha;
    
    
//    sum_rgb = mix(rgba2.rgb, rgba1.rgb, alpha1);
//    sum_rgb = rgba2.rgb * vec3(alpha2);
//    sum_rgb = rgba1.rgb * vec3(alpha1);
//    sum_rgb = vec3(rgba1.a, 0.0, 0.0);
//    sum_rgb = rgba1.rgb;
//    sum_rgb = rgba2.rgb;
    
    
    float ratio = sum_rgb.a;
//    ratio = smoothstep(0.0, 1, ratio);
//    ratio = rgba1.a;
//    ratio = rgba2.a;
//    ratio = alpha;
//    ratio = 1.0;
    

    gl_FragColor = vec4(sum_rgb.rgb, ratio);
//    gl_FragColor = vec4(rgba1.rgb, 1.0);
//    gl_FragColor = vec4(rgba2.rgb, 1.0);
//    gl_FragColor = vec4(alpha, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(ratio, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(radius, 0.0, 0.0, 1.0);
    
//    float mask = texture2D(s_mask_tex, v_texcoordOut).r;
//    gl_FragColor = vec4(mask, 0.0, 0.0, 1.0);
}

