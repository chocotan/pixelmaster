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

uniform sampler2D s_radius_image_tex;
uniform sampler2D s_mask_tex;

uniform vec2 img_size;  /// img_width, img_height


void main(void)
{
    float radius = texture2D(s_radius_image_tex, v_texcoordOut).b;
    float cur_mask = texture2D(s_mask_tex, v_src_coord).r;

    float sum_mask = 0.0;
    for (float local_y = -radius; local_y <= radius; ++local_y)
    {
        for (float local_x = -radius; local_x <= radius; ++local_x)
        {
            vec2 local_coord = v_src_coord + vec2(local_x, local_y) * img_size.rg;

            float mask = texture2D(s_mask_tex, local_coord).r;
            sum_mask += mask;
        }
    }
    
    float lens = radius * 2.0 + 1.0;
    sum_mask /= (lens * lens);
    
//    sum_mask = radius * 5.0;
    gl_FragColor = vec4(sum_mask, sum_mask, sum_mask, 1.0);
}

