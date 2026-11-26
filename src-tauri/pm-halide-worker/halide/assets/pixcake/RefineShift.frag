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

varying vec2 v_coord;

void main(void)
{
    gl_FragColor = vec4(v_coord, 0.0, 0.0);
}

