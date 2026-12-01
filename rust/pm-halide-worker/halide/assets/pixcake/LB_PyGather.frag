//#if __VERSION__ >= 130
//#define texture2D texture
//#define varying in
//#define gl_FragColor FragColor
//out vec4 FragColor;
//#endif


varying vec2 v_texcoordOut;
varying vec2 v_src_coord;

uniform sampler2D s_texture;
uniform sampler2D s_max_radius_tex;
uniform sampler2D s_radius_image_tex;
uniform sampler2D s_kernel_tex;
uniform sampler2D s_mask_tex;
uniform float fMaxRadius;
uniform vec4 img_size;  /// img_width, img_height, kernel_width, kernel_height
uniform float degree;
uniform float hight_light_degree;
uniform float kernel_level_num;
uniform float image_scale_ratio;
uniform vec3 gamma_degree;
uniform vec4 debug_para;



float get_dis_weights(float radius_q, float dis)
{
    if (dis <= 0.0)
    {
        return 1.0;
    }
    float weights = 1.0 - smoothstep(radius_q * 0.9, radius_q, dis);
    return weights;
}


float soft_occlusion(float center_disp, float neighbour_disp, float center_radius, float is_center)
{
    if(is_center > 0.5)
    {
        return neighbour_disp;
    }

    float rel_dis = neighbour_disp - center_disp;
//    float center_radius = abs(center_disp) * lens_effects;

    float in_focal = 1.0 - exp(-center_radius * center_radius * 3.0);
    float rel_occ = 0.5 + 0.5 * tanh(10.0 * (rel_dis - 0.1));

    float occlusion = (1.0 - in_focal) * rel_occ + in_focal;
    return occlusion;
}



void main(void)
{
    vec4 src = texture2D(s_texture, v_src_coord);
    vec4 dst = vec4(src.rgb, 1.0);
    dst = vec4(0.0, 0.0, 0.0, 1.0);
    
    vec4 radius_image_p = texture2D(s_radius_image_tex, v_src_coord); /// depth, degree, radius, int(radius)
    float depth_p = radius_image_p.r;
    float degree_p = radius_image_p.g;
    float radius_p = radius_image_p.a;
    vec4 max_radius_tex_p = texture2D(s_max_radius_tex, v_src_coord);
    float max_radius_p = max_radius_tex_p.r;
    float min_degree_p = max_radius_tex_p.g;
    float degree_range_p = max_radius_tex_p.b;
    float degree_blur_p = max_radius_tex_p.a;
    
    float in_focal = 1.0 - exp(-radius_p * radius_p * 3.0);
    
    
    /// for debug
    dst.a = debug_para.r;
    dst.a = src.a;
    dst.a = fMaxRadius;
    dst.a = image_scale_ratio;
    dst.a = degree;
    dst.a = kernel_level_num;
    
    
    float sum1 = 0.0;
    float sum2 = 0.0;

    float tmp = 0.0;
    vec3 sum_rgb = vec3(0.0, 0.0, 0.0);
    vec3 sum_weight = vec3(0.0, 0.0, 0.0);
    int search_radius = int(max_radius_p);
    for (int local_y_i = -search_radius; local_y_i <= search_radius; ++local_y_i)
    {
        for (int local_x_i = -search_radius; local_x_i <= search_radius; ++local_x_i)
        {
            float local_x = float(local_x_i);
            float local_y = float(local_y_i);
            vec2 local_coord = v_src_coord + vec2(local_x, local_y) / img_size.rg;
            
            
            vec4 radius_image_q = texture2D(s_radius_image_tex, local_coord);
            float depth_q = radius_image_q.r;
            float degree_q = radius_image_q.g;
            float radius_q = radius_image_q.a;
            vec4 max_radius_tex_q = texture2D(s_max_radius_tex, local_coord);
            float max_radius_q = max_radius_tex_q.r;
            float min_degree_q = max_radius_tex_q.g;
            float degree_range_q = max_radius_tex_q.b;
            float degree_blur_q = max_radius_tex_q.a;
            
        
            float weight = 1.0;
            
            
            /// step1. dis weight
            float dis = distance(vec2(local_x, local_y), vec2(0.0));
            weight *= get_dis_weights(radius_q, dis);
            if (weight <= 0.0)
            {
                continue;
            }
            
        

            
            
            /// step2. humam parsing mask
            float hp_mask = texture2D(s_mask_tex, local_coord).r;
            weight *= hp_mask;
            if (weight <= 0.0)
            {
                continue;
            }
            
            
    
            /// step3. occlusion weight
            float occlusion_weight = 1.0;
//            if (local_x != 0.0 || local_y != 0.0)
//            {
//                float diff_depth = degree_p - degree_q;
//                float rel_occ = 0.5 + 0.5 * tanh(10.0 * (diff_depth - 0.1));
//                occlusion_weight = (1.0 - in_focal) * rel_occ + in_focal;
//            }
            occlusion_weight = 1.0;
            weight *= occlusion_weight;
//            if (weight <= 0.0)
//            {
//                continue;
//            }
            

            weight = 1.0;
            
            
            
            /// step.
            if (debug_para.r < 0.5)
            {
                float offset_start = min_degree_p;// + degree_range_q * 0.2;/// + abs(min_degree_p) * 0.2;
                float offset_end = degree_p;//min(degree_p, min_degree_p + degree_range_q * 0.6);///min_degree_p + abs(min_degree_p) * 0.2;
                offset_end = min(max(degree_p, degree_blur_p), min_degree_p + 0.1);
                offset_end = min_degree_p + 0.1;
                if (offset_start < offset_end)
                {
                    ///      offset_start    offset_end   offset_end+0.05
                    ///   2       2              1                0           0
//                    float layer_weight1 = (1.0 - smoothstep(offset_start, offset_end, degree_q)) + 1.0; /// [1.0, 2.0]
//                    float layer_weight2 = 1.0 - smoothstep(offset_end, offset_end+0.05, degree_q);
                    
                    float layer_weight1 = (1.0 - smoothstep(offset_start, offset_end, degree_q)); /// [1.0, 2.0]
                    float layer_weight2 = (1.0 - step(0.0, layer_weight1)) * (1.0 - smoothstep(offset_end, offset_end+0.05, degree_q));
                    float layer_weight = layer_weight1 * layer_weight2;
    //                layer_weight2 = smoothstep(1.0, 0.0, layer_weight2);
//                    layer_weight = 1.0 - smoothstep(offset_end-0.05, offset_end+0.05, degree_q);
                    layer_weight = layer_weight1;
                    weight *= layer_weight;
                    
                    
                    
                    sum1 += layer_weight;
                    if (layer_weight1 > 1.0)
                    {
                        sum2 += layer_weight;
                    }
                    
                    
                    if (weight <= 0.0)
                    {
                        continue;
                    }
                }
            }
            
            
            
            
            
            /// step4. kernel weight
            float kernel_len = (radius_q * 2.0) + 1.0;
            vec2 kernel_coord = vec2(radius_q - local_x, radius_q - local_y) / kernel_len;
            float lod_idx = kernel_level_num - log2(kernel_len);
            lod_idx = 0.0;
            vec3 kernel_value = textureLod(s_kernel_tex, kernel_coord, lod_idx).rgb;
            vec3 weight_rgb = kernel_value * weight;

            
            
            vec3 rgb = texture2D(s_texture, local_coord).rgb;
            sum_rgb += rgb * weight_rgb;
            sum_weight += weight_rgb;
        }
    }
    
    
    ///
    if (sum_weight.r > 0.0)
    {
        dst.r = sum_rgb.r / sum_weight.r;
    }
    if (sum_weight.g > 0.0)
    {
        dst.g = sum_rgb.g / sum_weight.g;
    }
    if (sum_weight.b > 0.0)
    {
        dst.b = sum_rgb.b / sum_weight.b;
    }
    
    
    if (gamma_degree.b > 0.5f)
    {
        dst.rgb = (gamma_degree.r + gamma_degree.b) * dst.rgb / (1.0 + gamma_degree.r * dst.rgb);
    }
    if (abs(hight_light_degree - 1.0f) > 0.0001)
    {
        dst.r = pow(dst.r, hight_light_degree);
        dst.g = pow(dst.g, hight_light_degree);
        dst.b = pow(dst.b, hight_light_degree);
    }
    
    
    
    gl_FragColor = vec4(dst.rgb, 1.0);
//    gl_FragColor = src;
//    gl_FragColor = vec4(depth_p, depth_p, depth_p, 1.0);
//    gl_FragColor = vec4(radius_p / 30.0, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(search_radius / fMaxRadius, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(max_radius_p / 25.0, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(max_radius_p, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(tmp, 0.0, 0.0, 1.0);
    
//    gl_FragColor = vec4(sum2 / sum1, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(-min_degree_p, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(-degree_p, 0.0, 0.0, 1.0);
    

//    if (min_degree_p == degree_p)
//    {
//        gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0);
//    }
//    else
//    {
//        gl_FragColor = vec4(0.0, 1.0, 0.0, 1.0);
//    }
    
}

