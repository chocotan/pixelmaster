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

varying vec4 v_texcoordOutR;
varying vec4 v_texcoordOutG;
varying vec4 v_texcoordOutB;

uniform sampler2D s_texture;


void main()
{
    vec2 ra = texture2D(s_texture, v_texcoordOutR.xy).ra;
    float g = texture2D(s_texture, v_texcoordOutG.xy).g;
    float b = texture2D(s_texture, v_texcoordOutB.xy).b;

    vec2 coord_r = clamp(v_texcoordOutR.zw, vec2(0.0), vec2(1.0, 1.0));
    vec2 coord_g = clamp(v_texcoordOutG.zw, vec2(0.0), vec2(1.0, 1.0));
    vec2 coord_b = clamp(v_texcoordOutB.zw, vec2(0.0), vec2(1.0, 1.0));
    vec2 diff = abs(v_texcoordOutR.zw - coord_r) + abs(v_texcoordOutG.zw - coord_g) + abs(v_texcoordOutB.zw - coord_b);
    if((diff.x + diff.y) < 0.001)
    {
        gl_FragColor = vec4(ra.x,g,b, ra.y);
    }
    else
    {
        gl_FragColor = vec4(1.0,1.0,1.0,1.0);
    }
}