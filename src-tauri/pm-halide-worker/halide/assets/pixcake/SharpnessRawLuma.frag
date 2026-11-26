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

uniform sampler2D s_texture;
varying vec2 v_texcoord;

/// RGB -> Y, 与 TSRE CPUSharpness 的定点系数一致: {4899, 9617, 1868} / 16384 (即 Rec.601)
void main()
{
    vec4 src_color = texture2D(s_texture, v_texcoord);
    float y_val = dot(src_color.rgb, vec3(4899.0, 9617.0, 1868.0) / 16384.0);
    gl_FragColor = vec4(y_val, 0.0, 0.0, 1.0);
}
