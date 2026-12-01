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
uniform float fMaxRadius;
uniform vec4 img_size;  /// img_width, img_height, kernel_width, kernel_height
uniform float degree;
uniform float kernel_level_num;
uniform float image_scale_ratio;
uniform float rotate;
uniform float vignetting; /// erosion
uniform vec2 smoothing;
uniform float softFocus;
uniform float OffsetRotate;
uniform float OffsetRadiation;
uniform vec4 debug_para;




float tanh_approx(float x)
{
    float e = exp(2.0 * x);
    return (e - 1.0) / (e + 1.0);
}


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
//    float d = -1.0;
    float d = 0.0;
    
    return s / (s + exp(-(radius_q - dis + d) * g));
}


float dis_weights(float radius_q, float dis)
{
//    return get_dis_weights(radius_q, dis);
    
    
//    radius_q = radius_q / image_scale_ratio;
//    dis = dis / image_scale_ratio;
    float width = radius_q * 2.0 + 1.0;
    width = 1.0;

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

//mat4 mir_rotate(vec3 axis, float angle) 
//{
//    vec3 unitAxis = normalize(axis);
//    float ct = cos(angle);
//    float st = sin(angle);
//    float ci = 1.0 - ct;
//    float x = unitAxis.x, y = unitAxis.y, z = unitAxis.z;
//    return mat4(ct + x * x * ci, y * x * ci + z * st, z * x * ci - y * st, 0.0,
//    x * y * ci - z * st, ct + y * y * ci, z * y * ci + x * st, 0.0,
//    x * z * ci + y * st, y * z * ci - x * st, ct + z * z * ci, 0.0,
//    0.0, 0.0, 0.0, 1.0
//    );
//}

vec2 shape(vec2 uv)
{
    if (OffsetRotate > 0.0 || OffsetRadiation > 0.0)
    {
//        vec3 axis = vec3(uvInPixels.x, uvInPixels.y, 0.0) - vec3(size.x / 2.0, size.y / 2.0, 0.0);
//        vec3 rotateAxis = normalize(vec3(-1.0*(axis.y/abs(axis.y)), axis.x/axis.y*(axis.y/abs(axis.y)), 0.0));
//        vec3 radiateAxis = normalize(axis);
//        float maxRadian = M_PI_F;
//        float dist = distance(axis.xy / size, vec2(0.0));
//        float rotateT = maxRadian * OffsetRotate;
//        float radiateT = maxRadian * OffsetRadiation;
//
//        vec4 xyzw = vec4(newXy.x, newXy.y, 0.0, 1.0);
//        mat4 r = mir_rotate(normalize(rotateAxis*rotateT + radiateAxis*radiateT), min(rotateT+radiateT, maxRadian) * dist);
//        vec4 rxyzw = r * xyzw;
//
//        newXy.x = 2.0*newXy.x - rxyzw.x;
//        newXy.y = 2.0*newXy.y - rxyzw.y;
    }
    
    
    /// Rotation
    if (rotate != 0.0)
    {
        uv -= vec2(0.5);
        float theta = 2.0 * 3.1415926 * rotate;
        uv = mat2(cos(theta), -sin(theta), sin(theta), cos(theta)) * uv;
        uv += vec2(0.5);
    }
    return uv;
}



void main(void)
{
    vec4 src = texture2D(s_texture, v_src_coord);
    vec4 dst = vec4(src.rgb, 1.0);
    
    vec3 radius_image_p = texture2D(s_radius_image_tex, v_texcoordOut).rgb;
    float depth_p = radius_image_p.r;
    float defocus_p = radius_image_p.g;
    float radius_p = abs(radius_image_p.b);
    float in_focal = 1.0 - exp(-radius_p * radius_p * 3.0); /// in_focal = radius_p != 0
    
    
    /// for debug
    dst.a = debug_para.r;
    dst.a = src.a;
    dst.a = fMaxRadius;
    dst.a = image_scale_ratio;
    dst.a = kernel_level_num;
    dst.a = vignetting;
    dst.a = rotate;
    dst.a = OffsetRotate;
    dst.a = OffsetRadiation;
    

    vec3 sum_rgb = vec3(0.0, 0.0, 0.0);
    vec3 sum_weight = vec3(0.0, 0.0, 0.0);
//        float search_radius = radius_p;
    float search_radius = fMaxRadius;
    for (float local_y = -search_radius; local_y <= search_radius; ++local_y)
    {
        for (float local_x = -search_radius; local_x <= search_radius; ++local_x)
        {
            vec2 local_coord = (v_src_coord.rg * img_size.rg + vec2(local_x, local_y)) / img_size.rg; /// [0.0, 1.0]

            
            vec3 radius_image_q = texture2D(s_radius_image_tex, local_coord).rgb;
            float depth_q = radius_image_q.r;
            float defocus_q = radius_image_q.g;
            float radius_q = abs(radius_image_q.b);
            float radius_vaild_q = abs(min(radius_image_p.b, radius_image_q.b));
            float kernel_len = (radius_q * 2.0) + 1.0;
            

            
        
            float weight = degree;
            
            
            /// step1. dis weight
            float dis = distance(vec2(local_x, local_y), vec2(0.0));
            dis *= step(dis, radius_vaild_q);
//            dis *= smoothstep(dis, dis+0.0001, radius_vaild_q);
//            weight *= dis_weights(radius_q, dis); /// TODO
            if (weight <= 0.0)
            {
                continue;
            }
            
//            weight *= 1.0/(3.1415926 * radius_q * radius_q + 1.0);

            
            
            /// step2. humam parsing mask
            
            
            
            /// step.
            if (smoothing.r > 0.0)
            {
                float smooth_weight = smoothstep(-0.001, smoothing.r * 0.9 + 0.1, weight);
                smooth_weight *= max(pow(1.001 - weight, smoothing.g * 4.0), 0.1);
                weight *= smooth_weight;
            }

            
            
            
            /// step3. occlusion weight
            float occlusion_weight = 1.0;//depth_q;
            if (local_x != 0.0 || local_y != 0.0) /// ???
            {
                float diff_depth = defocus_p - defocus_q;
                float rel_occ = 0.5 + 0.5 * tanh(10.0 * (diff_depth - 0.1));  /// rel_occ = defocus_p > defocus_q
                occlusion_weight = (1.0 - in_focal) * rel_occ + in_focal;
//                        occlusion_weight = rel_occ;
//                        occlusion_weight = step(defocus_p, defocus_q); /// occlusion_weight = defocus_p < defocus_q;
            }
            occlusion_weight = 1.0;
            weight *= occlusion_weight;
            if (weight <= 0.0)
            {
                continue;
            }
            
            
            
            /// step. erosion
            if (vignetting != 0.0)
            {
                vec2 local_q = (local_coord - vec2(0.5)) * 2.0 * 1.414 * vignetting; /// [-1.0, 1.0]
                vec2 local_p_in_q = vec2(-local_x,  -local_y) / kernel_len;  /// [-1.0, 1.0]
                weight *= 1.0 - smoothstep(1.414-0.1, 1.414, distance(local_q, local_p_in_q));
                if (weight <= 0.0)
                {
                    continue;
                }
            }
        
            
            
            
            /// step.
            if (debug_para.r > 0.5)
            {
                weight *= 0.001 /(abs(depth_p - depth_q) + 0.3);
            }
            
            
            
            
            /// step. kernel weight
            vec2 kernel_coord = vec2(radius_q - local_x, radius_q - local_y) / kernel_len; /// [0, 1]

            kernel_coord = shape(kernel_coord);
            float lod_idx = kernel_level_num - log2(kernel_len);
//            vec3 kernel_value = textureLod(s_kernel_tex, kernel_coord, lod_idx).rgb;
            vec3 kernel_value = texture(s_kernel_tex, kernel_coord).rgb;
            vec3 weight_rgb = weight * kernel_value;
            
        
            
            
            /// step. soft
            vec3 rgb = texture2D(s_texture, local_coord).rgb;
            if (softFocus > 0.0)
            {
                vec3 tmp = mix(src.rgb, rgb, smoothstep(vec3(0.0), vec3(softFocus * 1.25+0.001), kernel_value));
                rgb = mix(rgb, tmp, softFocus);
            }
            
            

            
            /// sum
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

        
    
    gl_FragColor = vec4(dst.rgb, 1.0);
//    gl_FragColor = src;
//    gl_FragColor = vec4(depth_p, depth_p, depth_p, 1.0);
//    gl_FragColor = vec4(radius_p / 30.0, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(radius_p, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(0.0, 1.0, 0.0, 1.0);
    
    
//    float aaa = radius_p / 30.0;
//    gl_FragColor = vec4(aaa, aaa, aaa, 1.0);
}

