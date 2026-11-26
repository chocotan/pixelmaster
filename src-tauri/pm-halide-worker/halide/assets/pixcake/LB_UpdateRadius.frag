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

uniform sampler2D s_depth_tex;
uniform sampler2D s_radius_tex;
uniform float field;

void main(void)
{
    float depth = texture2D(s_depth_tex, v_texcoordOut).r;
    vec3 radius = texture2D(s_radius_tex, vec2(depth, 0.5)).gba;
    
    if (field > 0.0)
    {
        float dis = distance(v_texcoordOut, vec2(0.5));
        dis = clamp(0.7071 - dis, 0.0, 1.0);
        radius *= 1.0 - field * dis * dis;
    }
    
    
    /// depth, defocus, (float)r, (int)r
    gl_FragColor = vec4(depth, radius);
}

