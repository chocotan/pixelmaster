//#if __VERSION__ >= 130
//#define texture2D texture
//#define varying in
//#define gl_FragColor FragColor
//out vec4 FragColor;
//#endif


varying vec2 v_texcoordOut;
varying vec2 v_src_coord;

uniform sampler2D s_texture;
uniform sampler2D s_radius_image_tex;
uniform sampler2D s_kernel_tex;
uniform sampler2D s_hp_mask_tex;
uniform sampler2D s_max_radius_tex;
uniform sampler2D s_pre_dst_tex;
uniform float fMaxRadius;
uniform vec4 img_size;  /// img_width, img_height, kernel_width, kernel_height
uniform float degree;
uniform float is_portrait;
uniform float hight_light_degree;
uniform float kernel_level_num;
uniform float image_scale_ratio;
uniform float py_scale;
uniform vec4 radius_range; /// start_pad, end_pad, start, end
uniform vec3 gamma_degree;
uniform vec4 debug_para;
uniform vec2 PyState;


float tanh_approx(float x)
{
    float e = exp(2.0 * x);
    return (e - 1.0) / (e + 1.0);
}

vec4 MIRBokeh_lod(sampler2D t, vec2 pos, int textureW, int textureH, int sampleW, int sampleH) {
    float px = float(textureW) / float(sampleW);
    float py = float(textureH) / float(sampleH);
    float lod = max(0.5 * log2(max(px * px, py * py)), 0.0);
    return textureLod(t, pos, lod);
}

//float MIRBokeh_sdSample(vec2 uv, vec2 st, vec2 xy, int xyRadius) {
//    vec2 pos = xy / 2. + 0.5;
//    float sd = MIRBokeh_lod(shapeTexture, pos, params.shapeTextureW, params.shapeTextureH, xyRadius*2, xyRadius*2).a;
//    return sd;
//}


float get_dis_weights(float radius_q, float dis)
{
    radius_q = radius_q / image_scale_ratio;
    dis = dis / image_scale_ratio;
    
    radius_q = radius_q * 10.0 / fMaxRadius;
    dis = dis * 10.0 / fMaxRadius;
    
    

    float x = radius_q - dis;
    float y = exp(1.0 * x);
    y = (y - 1.0) / (y + 1.0);
    y = max(y, 0.0);
    
//    float width = radius_q * 2.0 + 1.0;
//    y = y / (width * width);
    return y;
}


float soft_step(float radius_q, float dis)
{
    float s = 0.1;
    float g = 3.0;
    float d = -1.0;
    return s / (s + exp(-(radius_q - dis + d) * g));
}


float dis_weights(float radius_q, float dis)
{
//    return get_dis_weights(radius_q, dis);
    
    
//    radius_q = radius_q / image_scale_ratio;
//    dis = dis / image_scale_ratio;
    float width = radius_q * 2.0 + 1.0;

    float weights = soft_step(radius_q, dis) / (width * width);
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
    vec4 dst = vec4(0.0, 0.0, 0.0, 0.0);
    float cur_max_radius = texture2D(s_max_radius_tex, v_texcoordOut).r;
    
    vec4 pre_dst = vec4(0.0, 0.0, 0.0, 0.0);
    if (PyState.r > 0.5)
    {
        pre_dst = texture2D(s_pre_dst_tex, v_texcoordOut);
    }
    
    vec4 radius_image_p = vec4(0.0, 0.0, 0.0, 0.0);
    
    if ((cur_max_radius >= radius_range.r && cur_max_radius <= radius_range.g) || (pre_dst.a > 0.0 && pre_dst.a < 1.0))
    {
        vec4 src = texture2D(s_texture, v_src_coord);
        dst = vec4(src.rgb, 1.0);
        
        radius_image_p = texture2D(s_radius_image_tex, v_texcoordOut);
        float depth_p = radius_image_p.r;
        float degree_p = radius_image_p.g;
        float radius_p = radius_image_p.b * py_scale;
       
        
        
        float in_focal = 1.0 - exp(-radius_p * radius_p * 3.0);
        
        
        /// for debug
        dst.a = debug_para.r;
        dst.a = fMaxRadius;
        dst.a = image_scale_ratio;
        dst.a = py_scale;
        
        
    
        vec3 sum_rgb = vec3(0.0, 0.0, 0.0);
        vec3 sum_weight = vec3(0.0, 0.0, 0.0);
        float search_radius = fMaxRadius;
        if (is_portrait < 0.5)
        {
            search_radius = radius_p;
        }
//        search_radius = fMaxRadius;
        for (float local_y = -search_radius; local_y <= search_radius; ++local_y)
        {
            for (float local_x = -search_radius; local_x <= search_radius; ++local_x)
            {
                vec2 local_coord = v_src_coord + vec2(local_x, local_y) / img_size.rg;
                
                
                /// ===================================================
                /// humam parsing mask
                /// ===================================================
                float hp_mask = 1.0;
                if (is_portrait > 0.5)
                {
                    hp_mask = texture2D(s_hp_mask_tex, local_coord).r;
                }
//                hp_mask = 1.0;
                if (hp_mask <= 0.0)
                {
                    continue;
                }
                
                
                
                vec3 radius_image_q = texture2D(s_radius_image_tex, local_coord).rgb;
                float depth_q = radius_image_q.r;
                float degree_q = radius_image_q.g;
                float radius_q = radius_image_q.b * py_scale;
                
                
                
                /// ===================================================
                /// dis weight
                /// ===================================================
                float dis = sqrt(local_x * local_x + local_y * local_y);
                float dis_w = dis_weights(radius_q, dis); /// TODO
//                dis_w = 1.0;
                if (dis_w <= 0.0)
                {
                    continue;
                }
                
                
                
            
                
            
    
                /// ===================================================
                /// occlusion weight
                /// ===================================================
                float occlusion_weight = depth_q;
                if (local_y != 0.0 || local_x != 0.0)
                {
                    float diff_depth = depth_q - depth_p;
                    float rel_occ = 0.5 + 0.5 * tanh(10.0 * (diff_depth - 0.1));
                    occlusion_weight = (1.0 - in_focal) * rel_occ + in_focal;
                }
//                occlusion_weight = 1.0;
                if (occlusion_weight <= 0.0)
                {
                    continue;
                }
               
                

                
                /// ===================================================
                /// kernel weight
                /// ===================================================
                float kernel_len = (radius_q * 2.0) + 1.0;
                vec2 kernel_coord;
                kernel_coord.r = (radius_q - local_x) / kernel_len;
                kernel_coord.g = (radius_q - local_y) / kernel_len;
                float lod_idx = kernel_level_num - log2(kernel_len);
//                    lod_idx = min(lod_idx, 6.0);
//                lod_idx = 1.0;
                vec3 kernel_value = textureLod(s_kernel_tex, kernel_coord, lod_idx).rgb;
//                    vec3 kernel_value = texture(s_kernel_tex, kernel_coord).rgb;
                
                
                
                float weight = degree * hp_mask * dis_w * occlusion_weight;
                vec3 weight_rgb = vec3(weight) * kernel_value;
                
                
                vec3 rgba = texture2D(s_texture, local_coord).rgb;
                sum_weight += weight_rgb;
                sum_rgb += rgba * weight_rgb;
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
        dst.a = 1.0;
        
//        dst = vec4(1.0, 0.0, 0.0, 0.0);
    }
    
    

    if (PyState.r > 0.5)
    {
        float blend_alpha = step(0.99, pre_dst.a);
//        float blend_alpha = smoothstep(0.8, 1.0, pre_dst.a);
        dst = mix(dst, pre_dst, blend_alpha);
    }
    
    if (PyState.g > 0.5)
    {
        if (dst.a < 1.0)
        {
            vec4 src = texture2D(s_texture, v_src_coord);
            dst = vec4(src.rgb, 1.0);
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
        }


        
        dst.a = 1.0;
        dst.a = smoothstep(0, 3, radius_image_p.b);
    }
    
    gl_FragColor = dst;
//    gl_FragColor = vec4(depth_p, depth_p, depth_p, 1.0);
//    gl_FragColor = vec4(cur_max_radius / fMaxRadius, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(dst.a, 0.0, 0.0, 0.0);
//    gl_FragColor = vec4(radius_p / 255.0 * 10.0, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(radius_p, 0.0, 0.0, 1.0);
    
//    gl_FragColor = vec4((cur_max_radius >= radius_range.r && cur_max_radius <= radius_range.g) || (pre_dst.a > 0.0 && pre_dst.a < 1.0), 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(step(10.0, cur_max_radius), 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(cur_max_radius, 0.0, 0.0, 1.0);
    
    
//    if (radius_range.g > 50)
//    {
//        gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0);
//    }
//    else
//    {
//        gl_FragColor = vec4(0.0, 1.0, 0.0, 1.0);
//    }
}

