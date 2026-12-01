//#if __VERSION__ >= 130
//#define texture2D texture
//#define varying in
//#define gl_FragColor FragColor
//out vec4 FragColor;
//#endif


varying vec2 v_texcoordOut;
varying vec2 v_src_coord;

uniform sampler2D s_radius_tex;
uniform vec4 focal_range;


void main(void)
{
    vec4 radius_image = texture2D(s_radius_tex, v_src_coord);
    float degree = radius_image.g;
    float radius = radius_image.b;
    if (degree < 0.0)
    {
        radius = -radius;
    }
    float mask = smoothstep(focal_range.r, focal_range.g, radius) - smoothstep(focal_range.b, focal_range.a, radius);
    gl_FragColor = vec4(mask, 0.0, 0.0, 1.0);
    gl_FragColor = vec4(-radius, 0.0, 0.0, 1.0);
}

