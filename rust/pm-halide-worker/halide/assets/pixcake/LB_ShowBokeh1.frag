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


uniform vec4 viewSize;    /// w, h, offset_x, offset_y
uniform vec4 processSize; /// w, h, tile_width
uniform float fBlurAmount;
uniform float field;
uniform vec2 astigmatism;
uniform vec4 CA_Longitudinal;
uniform vec2 CA_Longitudinal_Front; /// 色差模式并且focus小于0时才生效
uniform float vignetting;
uniform float focus_points; /// 对焦点[-1.0, 1.0]
uniform vec4 fTiltShift;
 

mat4 mir_rotate(vec3 axis, float angle) {
    vec3 unitAxis = normalize(axis);
    float ct = cos(angle);
    float st = sin(angle);
    float ci = 1.0 - ct;
    float x = unitAxis.x;
    float y = unitAxis.y;
    float z = unitAxis.z;
    return mat4(ct + x * x * ci, y * x * ci + z * st, z * x * ci - y * st, 0.0,
    x * y * ci - z * st, ct + y * y * ci, z * y * ci + x * st, 0.0,
    x * z * ci + y * st, y * z * ci - x * st, ct + z * z * ci, 0.0,
    0.0, 0.0, 0.0, 1.0
    );
}


/// st  在kernel中的坐标 [-1.0, 1.0], Q点
/// uvInPixels  在图像中的坐标. [0, w/h], Q点
/// size 图像宽高
vec2 AstigmatismProcess(vec2 st, vec2 uvInPixels, vec2 size)
{
    vec2 newXy = st;
    if (astigmatism.r > 0.0 || astigmatism.g > 0.0)
    {
        vec3 axis = vec3(uvInPixels.x, uvInPixels.y, 0.0) - vec3(size.x / 2.0, size.y / 2.0, 0.0);  /// uvInPixels 表示在图像中的坐标, axis表示中心点到当前点的向量
        vec3 rotateAxis = normalize(vec3(-1.0*(axis.y/abs(axis.y)), axis.x/axis.y*(axis.y/abs(axis.y)), 0.0));/// 旋转轴, 垂直于放射轴，并且逆时针方向的单位向量
        vec3 radiateAxis = normalize(axis); /// 放射轴, 中心点到该点的单位向量
        float maxRadian = 3.1415926;
        float dist = distance(axis.xy / size, vec2(0.0)); /// 当前点到原点的距离, 归一化
        float rotateT = maxRadian * astigmatism.r;
        float radiateT = maxRadian * astigmatism.g;
        vec3 rotate_axis = normalize(rotateAxis*rotateT + radiateAxis*radiateT);
        float angle = min(rotateT+radiateT, maxRadian) * dist;
        mat4 r = mir_rotate(rotate_axis, angle);

        vec4 xyzw = vec4(newXy.x, newXy.y, 0.0, 1.0);
        vec4 rxyzw = r * xyzw;

        /// step1 移动到中心
        /// newXy.x = newXy.x - (size.x / 2.0);
        /// newXy.y = newXy.y - (size.y / 2.0);
        /// step2 旋转 等到rxyzw
        /// step3 y移动到原来位置
        /// newXy.x = 2.0 * (newXy.x - (size.x / 2.0)) - rxyzw.x + (size.x / 2.0);
        /// newXy.y = 2.0 * (newXy.y - (size.y / 2.0)) - rxyzw.y + (size.y / 2.0);
        /// y以上过程简化为下面这个公式
        newXy.x = 2.0*newXy.x - rxyzw.x;
        newXy.y = 2.0*newXy.y - rxyzw.y;
    }
    return newXy;
}


int mod_int(int a, int b) {
    return a - b * (a / b);
}

void main(void)
{
    vec3 color = vec3(0.0, 0.0, 0.0);
    vec3 color2 = vec3(0.0, 0.0, 0.0);
    
    
    ivec2 global_xy = ivec2(v_texcoordOut * viewSize.rg);
    if (global_xy.x > int(viewSize.b) &&
        global_xy.x < int(viewSize.r - viewSize.b) &&
        global_xy.y > int(viewSize.a) &&
        global_xy.y < int(viewSize.g - viewSize.a))
    {
        global_xy = ivec2((vec2(global_xy) - viewSize.ba) / viewSize.rg * processSize.rg); /// [0, processSize.rg]
        
        ivec2 tile_width = ivec2(processSize.b);
        ivec2 local_center = (global_xy / tile_width) * tile_width + tile_width / 2; /// [0, processSize.rg]
        vec2 global_center = vec2(local_center) / processSize.rg * 2.0 - 1.0; /// [-1.0, 1.0]
        float dis_center = distance(global_center, vec2(0.0));
        vec2 local_q_in_image = v_texcoordOut * 2.0 - 1.0; /// q点在图像中的位置[-1.0, 1.0]
        
        ivec2 local_xy;// = global_xy % tile_width;
        local_xy.r = mod_int(global_xy.r, tile_width.r);
        local_xy.g = mod_int(global_xy.g, tile_width.g);
        vec2 local_xy_f = vec2(local_xy) / vec2(tile_width); /// [0, 1.0]
        
        
        
        /// 边缘比中心大
        float focus = focus_points;
        if (field > 0.0)
        {
            float dis = clamp(0.7071 - dis_center * 0.5, 0.0, 1.0);
            focus *= 1.0 - field * dis * dis;
        }
        
    
        
        
        
        local_xy_f = local_xy_f * 2.0 - 1.0; /// [-1.0, 1.0]
        vec2 local_xy_f_01 = local_xy_f;

    
        
        /// 旋转&&放射
        local_xy_f = AstigmatismProcess(local_xy_f, vec2(global_xy), processSize.rg);
        local_xy_f /= fBlurAmount;
        
        
        
        /// 移轴
        if ( fTiltShift.x != 0.0 )
        {
            local_xy_f.x *= abs(local_q_in_image.x) * fTiltShift.x + fTiltShift.y;
        }
        if ( fTiltShift.z != 0.0 )
        {
            local_xy_f.y *= abs(local_q_in_image.y) * fTiltShift.z + fTiltShift.w;
        }
        
        
        
        
        
        if (CA_Longitudinal.r != 0.0)
        {
            /// 色散.同心圆
            float is_back = step(0.0, focus); /// focus [-1.0, 1.0]
            float focus_r = focus + CA_Longitudinal.r * (1.0 + CA_Longitudinal_Front.r * (1.0 - is_back));
            focus_r = abs(focus_r * (1.0 + abs(focus_r) * CA_Longitudinal.g * is_back));
            float focus_g = abs(focus);
            float focus_b = focus + CA_Longitudinal.b;
            focus_b = abs(focus_b * (1.0 + abs(focus_b) * CA_Longitudinal.a * is_back));
            float focus_max = max(focus_r, max(focus_g, focus_b));
            if (focus_max > 1.0)
            {
                focus_r /= focus_max;
                focus_g /= focus_max;
                focus_b /= focus_max;
            }
            
            if (focus < 0.0 && CA_Longitudinal_Front.g < 0.5)
            {
                float tmp = focus_r;
                focus_r = focus_b;
                focus_b = tmp;
            }
            

            vec2 coord_r = vec2(local_xy_f) / focus_r;
            vec2 coord_g = vec2(local_xy_f) / focus_g;
            vec2 coord_b = vec2(local_xy_f) / focus_b;
            
            
//            /// 色散.4角
//            float fCA_Lateral = dis_center * ca.b;
//            vec2 offset_ca = global_center * fCA_Lateral;
////            vec2 offset_ca = vec2(fCA_Lateral);
//            
//
//            coord_r = coord_r + offset_ca;
//            coord_b = coord_b - offset_ca;
            
            
            coord_r = (coord_r + 1.0) * 0.5;
            coord_g = (coord_g + 1.0) * 0.5;
            coord_b = (coord_b + 1.0) * 0.5;
            
            color.r = texture2D(s_texture, coord_r).r;
            color.g = texture2D(s_texture, coord_g).g;
            color.b = texture2D(s_texture, coord_b).b;
        }
        else
        {
            local_xy_f /= abs(focus);
            local_xy_f = (local_xy_f + 1.0) * 0.5;
            color = texture2D(s_texture, local_xy_f).rgb;
        }
    
    
        
        
        
        float weight = 1.0;
    
        
        /// 猫眼
        if (vignetting > 0.0)
        {
            local_q_in_image = local_q_in_image * vignetting * 1.414;// * smoothstep(0.5, 2.0, fBlurAmount);
            float dis = distance(local_q_in_image, local_xy_f_01); /// local_xy_f_01 表示 q点在kernel中的位置[-1.0, 1.0]
            dis = clamp(dis, 0.0, 1.0);
            weight *= 1.0 - smoothstep(1.414 - 0.4, 1.414, dis);
        }
        color = color * weight;
        
        
        
//        /// for debug
//        ivec2 tmp = global_xy / tile_width;
//        color.r = float(tmp.r) / 11.0;
//        color.g = float(tmp.g) / 11.0;
//        if (abs(global_xy.r - local_center.r) < 3 && abs(global_xy.g - local_center.g) < 3)
//        {
//            color = vec3(1.0, 1.0, 1.0);
//            color = vec3(0.0, 1.0, 1.0);
//        }
    }
    

    
    gl_FragColor = vec4(color, 1.0);
}

