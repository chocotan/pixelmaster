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

varying vec2 v_texcoordOut;
uniform sampler2D s_texture;
uniform float u_threshold;

void main()
{
    float gray = texture2D(s_texture,v_texcoordOut).r;
    if (gray >= u_threshold) {
        gl_FragColor = vec4(1.0);
    }
    else {
        gl_FragColor = vec4(0.0);
    }
}
