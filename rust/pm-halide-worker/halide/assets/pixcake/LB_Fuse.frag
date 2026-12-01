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


uniform sampler2D fg_img;
uniform sampler2D bg_img;
uniform sampler2D org_img;
uniform sampler2D hp_mask_depth_img; /// hp mask, hp depth, blur(hp mask)
uniform sampler2D depth_paint_img;
uniform sampler2D p_hsm;
uniform sampler2D pNoiseTex;
uniform sampler2D alpha_img;



uniform vec2 dst_size;
uniform vec2 ratio_width_height;
uniform vec2 new_width_height;
uniform vec3 strength_rgb;
uniform vec4 depth_para;
uniform float fNoise;

uniform vec2 radius_min_ratio;


uniform vec3 up_para;




vec4 UpImg(float index, float depth, float mask_value, vec4 blur, vec4 org)
{
    float blend_depth_mid = up_para.r;
    float blend_depth_th = up_para.g;
    float blend_extend_ratio = up_para.b;
    
//    float depth = texture2D(depth_img, v_texcoordOut).r * 255.0;
    float depth_diff = abs(depth - blend_depth_mid);
    float alpha = clamp((depth_diff - blend_depth_th) * blend_extend_ratio, 0.0, 1.0);
    
    if (index < 0.5)
    {
        float fg_alpha = texture2D(alpha_img, v_texcoordOut).r > 0.0 ? 1.0 : 0.0;
        alpha = max(alpha, fg_alpha);
    }
    else
    {
//        float mask = mask_value > 0.0 ? 1.0 : 0.0;
//        alpha = max(alpha, mask);
        alpha = max(alpha, mask_value);
    }


//    vec4 blur = texture2D(blur_img, v_texcoordOut);
//    vec4 org = texture2D(src_img_org, v_texcoordOut);
    vec4 dst = mix(org, blur, alpha);
    dst = clamp(dst, vec4(0.0), vec4(1.0));
    dst.a = blur.a;
    return dst;
}


vec3 AddNoise(vec3 rgb, float x, float y, float radius_alpha)
{
    float Y = 0.257 * rgb.r + 0.504 * rgb.g + 0.098 * rgb.b;
    float V = 0.439 * rgb.r - 0.368 * rgb.g - 0.071 * rgb.b;
    float U = -0.148 * rgb.r - 0.291 * rgb.g + 0.439 * rgb.b;

    float hsm_index_f = clamp(Y / (219.0 / 255.0), 0.0, 1.0);
    vec3 hsm_weight = texture2D(p_hsm, vec2(hsm_index_f, 0.5)).rgb;
    float hsm_weight_r = hsm_weight.r;
    float hsm_weight_g = hsm_weight.g;
    float hsm_weight_b = hsm_weight.b;


    float noise_x = clamp(x * ratio_width_height.r, 0.0, new_width_height.r - 1.0);
    float noise_y = clamp(y * ratio_width_height.g, 0.0, new_width_height.g - 1.0);
                
    
    noise_x = mod(noise_x, 1024.0);
    noise_y = mod(noise_y, 1024.0);
    vec3 noise_rgb = texture2D(pNoiseTex, vec2(noise_x/1024.0, noise_y/1024.0)).rgb;


    noise_rgb.r = (noise_rgb.r - 0.5) * strength_rgb.r * radius_alpha * hsm_weight_r;
    noise_rgb.g = (noise_rgb.g - 0.5) * strength_rgb.g * radius_alpha * hsm_weight_g;
    noise_rgb.b = (noise_rgb.b - 0.5) * strength_rgb.b * radius_alpha * hsm_weight_b;


    Y = clamp(Y + noise_rgb.r, 0.0, 219.06 / 255.0);
    V = clamp(V + noise_rgb.g, -111.96 / 255.0, 111.96 / 255.0);
    U = clamp(U + noise_rgb.b, -111.92 / 255.0, 111.92 / 255.0);

    rgb.r = 1.164 * Y + 1.596 * V;
    rgb.g = 1.164 * Y - 0.813 * V - 0.391 * U;
    rgb.b = 1.164 * Y + 2.018 * U;
    
    rgb = clamp(rgb, vec3(0.0), vec3(1.0));
    return rgb;
}


void main(void)
{
    float depth_min = depth_para.r;
    float depth_max = depth_para.g;
    float depth_mid = (depth_min + depth_max) * 0.5;
    float depth_base = depth_para.b;
    float depth_ratio = depth_para.a;
    
    vec4 fg_color_small = texture2D(fg_img, v_texcoordOut);
    vec4 bg_color_small = texture2D(bg_img, v_texcoordOut);
    vec4 org_color = texture2D(org_img, v_texcoordOut);
    
    

    
    vec4 hp_mask_depth = texture2D(hp_mask_depth_img, v_texcoordOut);
    float hp_depth = hp_mask_depth.g * 255.0;
    
    vec2 depth_paint = texture2D(depth_paint_img, v_texcoordOut).rg;
    float depth = depth_paint.r;
    float paint_weight = depth_paint.g;
//    float mask_weight2 = paint_weight;
    
    
    
    float mask = hp_mask_depth.r;
    float mask_weight = min(mask * 1.1, 1.0);
    mask_weight = (3.0 - mask_weight - mask_weight) * mask_weight * mask_weight;
    
    
    vec4 fg_color = UpImg(0.0, depth * 255.0, hp_mask_depth.b, fg_color_small, org_color);
    vec4 bg_color = UpImg(1.0, depth * 255.0, hp_mask_depth.b, bg_color_small, org_color);
    
    
    
    fg_color.a = (3.0 - fg_color.a - fg_color.a) * fg_color.a * fg_color.a;
    if( fg_color.a > 0.0)
    {
        float ratio2 = 0.0;
        ratio2 = (abs(hp_depth - depth_mid) - depth_base) * depth_ratio;
        ratio2 = clamp(ratio2, 0.0, 1.0);
        mask_weight = mask_weight * (1.0 - ratio2) + fg_color.a * ratio2;
    }
    mask_weight = max(mask_weight, paint_weight);
    
    
    
    float ratio = ((hp_depth - depth_mid) - depth_base) * depth_ratio;
    ratio = clamp(ratio, 0.0, 1.0);
    
    
    vec3 new_color = mix(bg_color.rgb, fg_color.rgb, mask_weight);
    vec3 dst_color = mix(new_color, fg_color.rgb, ratio);
    
    
    dst_color = clamp(dst_color, vec3(0.0), vec3(1.0));
    if(fNoise > 0.0)
    {
        float radius_alpha = (abs(depth * 255.0 - depth_mid) - radius_min_ratio.r) * radius_min_ratio.g;
        radius_alpha = clamp(radius_alpha, 0.0, 1.0);
        if( depth < depth_min)
        {
            radius_alpha *= 0.5;
        }

        float x = v_texcoordOut.r * dst_size.r;
        float y = v_texcoordOut.g * dst_size.g;
        dst_color = AddNoise(dst_color, x, y, radius_alpha);
    }
    
    
    gl_FragColor = vec4(dst_color, 1.0);
//    gl_FragColor = vec4(fg_color.a, 0.0, 0.0, 1.0);
//    gl_FragColor = vec4(bg_color_small.rgb, 1.0);
}

