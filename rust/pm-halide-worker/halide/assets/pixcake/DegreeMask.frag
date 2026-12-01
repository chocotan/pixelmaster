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

varying vec3 v_outColor;

void main()
{
	gl_FragColor = vec4(v_outColor.rgb,1.0);
}