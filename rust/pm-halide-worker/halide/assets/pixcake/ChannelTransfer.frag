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
uniform sampler2D s_texture_four;

void main()
{
    vec4 src = texture2D(s_texture, v_texcoord);
    vec4 dst = texture2D(s_texture_four, v_texcoord);
#ifdef TRANSFER_TWO_CHANNELS
    #if defined SRC_RED
        #if defined DST_RED
        dst.rg = src.rg;
        #endif
        #if defined DST_BLUE
        dst.ba = src.rg;
        #endif
    #elif defined SRC_BLUE
        #if defined DST_RED
        dst.rg = src.ba;
        #endif
        #if defined DST_BLUE
        dst.ba = src.ba;
        #endif
    #endif
#else
    float srcValue = 0.0;
    #if defined SRC_RED
        srcValue = src.r;
    #elif defined SRC_GREEN
        srcValue = src.g;
    #elif defined SRC_BLUE
        srcValue = src.b;
    #elif defined SRC_ALPHA
        srcValue = src.a;
    #endif

    #if defined DST_RED
    dst.r = srcValue;
    #endif
    #if defined DST_GREEN
    dst.g = srcValue;
    #endif
    #if defined DST_BLUE
    dst.b = srcValue;
    #endif
    #if defined DST_ALPHA
    dst.a = srcValue;
    #endif
#endif
    gl_FragColor = dst;
}
