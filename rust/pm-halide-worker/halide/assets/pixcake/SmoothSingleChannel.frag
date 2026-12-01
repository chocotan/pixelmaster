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
uniform highp float u_alpha;
uniform highp float u_emergenceRadius;

void main()
{
    float mask = 1.0;
    float distance = 0.5 - sqrt((v_texcoordOut.x-0.5)*(v_texcoordOut.x-0.5)+(v_texcoordOut.y-0.5)*(v_texcoordOut.y-0.5));
    float emergenceRadius = u_emergenceRadius * 0.5;
    if(emergenceRadius > distance)
    {
        mask = smoothstep(0.0,emergenceRadius,distance);
        mask *= mask;
    }
    gl_FragColor = vec4(mask * u_alpha,0.0,0.0,1.0);
}
