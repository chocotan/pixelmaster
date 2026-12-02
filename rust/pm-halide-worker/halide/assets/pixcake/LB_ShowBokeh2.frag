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

uniform vec2 viewportSize;
uniform vec4 CA_Lateral;

void main(void)
{
    vec2 xy = v_src_coord * 2.0 - 1.0; /// [-1.0, 1.0]
    vec2 uvInPixels = v_src_coord * viewportSize;
    vec3 color = texture2D(s_texture, v_src_coord).rgb;
    vec3 dst = color;
    
    if (CA_Lateral.r != 0.0)
    {
        float dis = distance(xy, vec2(0.0));
        float limit = dis * dis;
        
        vec2 xy_normal = normalize(xy) * limit;
        vec2 rUV = clamp((uvInPixels + xy_normal * CA_Lateral.r) / viewportSize, vec2(0.0), vec2(1.0));
        vec2 bUV = clamp((uvInPixels + xy_normal * CA_Lateral.g) / viewportSize, vec2(0.0), vec2(1.0));
        
        dst.r = texture2D(s_texture, rUV).r;
        dst.g = color.g;
        dst.b = texture2D(s_texture, bUV).b;
    }
    
    gl_FragColor = vec4(dst, 1.0);
}

