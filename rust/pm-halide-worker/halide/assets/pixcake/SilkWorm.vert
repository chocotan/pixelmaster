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

attribute vec3 a_position;
attribute vec2 a_texcoord;
attribute vec2 a_maskcoord;
uniform mat4 u_mvpMatrix;

varying vec2 v_texcoord;
varying vec2 v_maskcoord;
void main() 
{
	v_maskcoord = a_maskcoord;
	v_texcoord = a_texcoord;
	gl_Position = u_mvpMatrix * vec4(a_position, 1.0);
}