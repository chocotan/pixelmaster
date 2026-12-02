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

varying vec2 v_texcoord;
uniform sampler2D s_texture;
uniform sampler2D s_mask;
uniform float u_band;
uniform float u_factor;
uniform float u_imageheight;
float random(vec2 st) {
    return fract(cos(dot(st, vec2(23.14069, 2.665144))) * 12345.6789);
}
void main() {

    vec4 src_color = texture2D(s_texture, v_texcoord);
    vec4 resultColor = src_color;
    if(mod(floor(v_texcoord.y * u_imageheight),u_band*2.0)<u_band)
    {
        float m_random = random(vec2(v_texcoord.y * u_imageheight,v_texcoord.y * u_imageheight))*texture2D(s_mask, v_texcoord).r;
        vec2 UV1 = v_texcoord+vec2(0.01*m_random*u_factor,0.0);
        resultColor = texture2D(s_texture,UV1);
    }
    gl_FragColor = resultColor;
    // alpha 用原图中心未位移坐标，使主体外透明环带保持透明
    gl_FragColor.a = src_color.a;
}