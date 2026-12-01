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

uniform sampler2D s_src_texture;

varying vec2 v_texcoord;
varying vec2 v_src_texcoord;

void main()
{
    vec4 srcColor = texture2D(s_src_texture, v_src_texcoord);

    float d = length(v_texcoord);
    if (d > 1.0) {
        gl_FragColor = srcColor;
        return;
    }

    float alpha = smoothstep(1.0, 0.80, d);
    vec4 maskColor = vec4(1.0, 0.0, 0.0, 1.0);
    gl_FragColor = mix(srcColor, maskColor, alpha * 0.53);
}
