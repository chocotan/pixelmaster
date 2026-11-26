//#ifdef GL_ES
//#ifdef GL_FRAGMENT_PRECISION_HIGH
//precision highp float;
//#else
//precision mediump float;
//#endif
//#else
//#define highp
//#define mediump
//#define lowp
//#endif
//
//varying vec2 v_texcoordOut;
//varying vec2 v_src_coord;
//
//uniform sampler2D s_texture;
//uniform sampler2D s_depth_tex;
//uniform sampler2D s_color_tex;
//uniform float blend_alpha;
//uniform vec4 focal_val;
//
//
//void main(void)
//{
//    float show_in_focus = focal_val.r;
//    float focal_min = focal_val.g;
//    float focal_max = focal_val.b;
//    float focal_offset = focal_val.a;
//
//    vec4 rgba = texture2D(s_texture, v_src_coord);
//    float depth = texture2D(s_depth_tex, v_texcoordOut).r;
//    vec3 new_color = texture2D(s_color_tex, vec2(depth, 0.5)).rgb;
//    
//    if (show_in_focus > 0.5f)
//    {
//        float white_alpha = smoothstep(focal_min - focal_offset, focal_min, depth) * smoothstep(focal_max + focal_offset, focal_max, depth);
//        new_color = mix(new_color, vec3(1.0f, 1.0f, 1.0f), white_alpha);
//    }
//    
//    new_color = mix(rgba.rgb, new_color, blend_alpha);
//    gl_FragColor = vec4(new_color, rgba.a);
//}
//
