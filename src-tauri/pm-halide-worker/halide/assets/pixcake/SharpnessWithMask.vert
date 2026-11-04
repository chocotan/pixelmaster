attribute vec3 a_position;
attribute vec2 a_roi_texcoord;
attribute vec2 a_mask_texcoord;

varying vec2 v_texcoord;
varying vec2 v_mask_texcoord;
varying vec2 v_roi_texcoord;

uniform mat4 u_mvpMatrix;
#ifdef NOWARPMASK
uniform mat3 u_mvpMaskMatrix;
#endif
void main()
{
	gl_Position = u_mvpMatrix * vec4(a_position, 1.0);
	v_texcoord = (gl_Position.rg + 1.0) * 0.5;
#ifdef NOWARPMASK
    vec3 mask_texcoord  = u_mvpMaskMatrix * vec3(a_mask_texcoord,1.0);
    v_mask_texcoord = mask_texcoord.rg;
#else
    v_mask_texcoord = a_mask_texcoord;
#endif
	v_roi_texcoord = a_roi_texcoord;
}
