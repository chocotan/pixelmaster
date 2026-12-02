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

varying vec2 v_texcoordOut;
uniform sampler2D s_texture;

void main()
{
    vec4 color = texture2D(s_texture, v_texcoordOut);
    if(color.a < 1.0)
    {
        gl_FragColor = vec4(mix(vec3(1.0, 1.0, 1.0), color.rgb, color.a),1.0);

    }else{
        gl_FragColor = color;
    }
}
