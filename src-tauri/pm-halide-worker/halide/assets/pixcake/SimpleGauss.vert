attribute vec4 a_position;
varying vec2 v_texcoord;

void main()
{
	gl_Position = a_position;
	v_texcoord = (gl_Position.rg + 1.0) * 0.5;
}
