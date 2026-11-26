//#if __VERSION__ >= 130
//#define texture2D texture
//#define varying in
//#define gl_FragColor FragColor
//out vec4 FragColor;
//#endif


varying vec2 v_texcoordOut;
varying vec2 v_src_coord;

uniform sampler2D s_radius_image_tex;
uniform float fMaxRadius;
uniform vec4 img_size;  /// img_width, img_height, kernel_width, kernel_height


void main(void)
{
    vec4 radius_image_p = texture2D(s_radius_image_tex, v_src_coord);
//    float depth_p = radius_image_p.r;
    float degree_p = radius_image_p.g;
    float radius_p = radius_image_p.b;
    
    float max_radius = 0.0;
    float min_degree = degree_p;
    float max_degree = degree_p;
    
    
    int search_radius = int(fMaxRadius);
    for (int local_y_i = -search_radius; local_y_i <= search_radius; ++local_y_i)
    {
        for (int local_x_i = -search_radius; local_x_i <= search_radius; ++local_x_i)
        {
            float local_x = float(local_x_i);
            float local_y = float(local_y_i);
            vec2 local_coord = v_src_coord + vec2(local_x, local_y) / img_size.rg;
            vec4 radius_image_q = texture2D(s_radius_image_tex, local_coord);
//            float depth_q = radius_image_q.r;
            float degree_q = radius_image_q.g;
            float radius_q = radius_image_q.a;
            
            
            float dis = distance(vec2(local_x, local_y), vec2(0.0));
            if (dis <= radius_q && max_radius < radius_q)
            {
                max_radius = radius_q;
            }
            
            
            if (dis <= radius_q && degree_q < min_degree)
            {
                min_degree = degree_q;
            }
            
            if (dis <= radius_q && max_degree < degree_q)
            {
                max_degree = degree_q;
            }
        }
    }
    
    float degree_range = max(0.0, max_degree - min_degree);
    
//    gl_FragColor = vec4(radius_image_p.rgb, max_radius);
//    gl_FragColor = vec4(max_radius, 0.0, 0.0, 1.0);
    gl_FragColor = vec4(max_radius, min_degree, degree_range, degree_p);
}

