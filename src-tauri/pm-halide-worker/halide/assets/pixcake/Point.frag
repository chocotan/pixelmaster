#ifdef GL_ES//for discriminate GLES & GL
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

uniform vec3 u_drawColor;
void main()
{
	gl_FragColor = vec4(u_drawColor,1.0);
}