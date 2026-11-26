#ifdef GL_ES //for discriminate GLES & GL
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

varying vec2 v_texcoordSrc;
#ifdef LIQUIFY_MODE
uniform sampler2D s_src_texture;
#endif
uniform sampler2D s_lut_texture;

uniform float u_shiftImageWidth;
uniform float u_shiftImageHeight;

void main()
{
#ifdef LIQUIFY_MODE
    vec4 shift = texture2D(s_lut_texture, v_texcoordSrc);
    float xShift = shift.r / u_shiftImageWidth;
    float yShift = shift.g / u_shiftImageHeight;
    vec2 uvShift = vec2(xShift, yShift);
    vec4 src_color = texture2D(s_src_texture, v_texcoordSrc);
    vec4 warped_src_color = texture2D(s_src_texture, v_texcoordSrc + uvShift);
    gl_FragColor = vec4(src_color.rg, warped_src_color.ba + uvShift);
#elif defined(MERGE_RG_BA)
    vec4 shift1 = texture2D(s_lut_texture, v_texcoordSrc);
    vec2 uvShift1 = vec2(shift1.b / u_shiftImageWidth, shift1.a / u_shiftImageHeight);
    vec4 warped_src_color1 = texture2D(s_lut_texture, v_texcoordSrc + uvShift1);
    gl_FragColor = vec4(warped_src_color1.rg + uvShift1, 0.0, 0.0);
#else
    vec4 shift2 = texture2D(s_lut_texture, v_texcoordSrc);
    float xShift2 = shift2.r / u_shiftImageWidth;
    float yShift2 = shift2.g / u_shiftImageHeight;
    gl_FragColor = vec4(xShift2, yShift2, 0.0, 0.0);
#endif
}
