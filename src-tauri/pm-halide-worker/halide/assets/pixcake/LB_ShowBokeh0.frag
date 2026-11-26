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

uniform vec2 fAspectRatio;
uniform float fRotation;

 
void main(void)
{
    vec4 color = vec4(0.0, 0.0, 0.0, 1.0);
    
    vec2 local_xy = v_texcoordOut * 2.0 - 1.0; /// [-1.0, 1.0]
//    if (distance(local_xy, vec2(0.0)) < 1.0)
    {
        local_xy.y = -local_xy.y;
        
        float x = local_xy.x * cos(fRotation) - local_xy.y * sin(fRotation);
        float y = local_xy.x * sin(fRotation) + local_xy.y * cos(fRotation);
        local_xy = vec2(x, y);
        
        local_xy = local_xy * fAspectRatio;
        
        
        local_xy.y = -local_xy.y;
        local_xy = (local_xy + 1.0) * 0.5;
        color = texture2D(s_texture, local_xy);
    }
    gl_FragColor = color;
}

