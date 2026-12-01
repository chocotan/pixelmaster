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
varying vec2 v_texcoordSrc;

uniform sampler2D s_currentFrameTexture;
uniform sampler2D s_lastFrameTexture;

uniform highp float u_maxValue;

void main()
{
    vec3 curColor = texture2D(s_currentFrameTexture, v_texcoordSrc).rgb;
    vec3 lastColor = texture2D(s_lastFrameTexture, v_texcoordSrc).rgb;
    
    vec3 result = vec3(0.0);
    result.r = clamp(curColor.r,0.0,max(lastColor.r, u_maxValue));
    
    gl_FragColor = vec4(result, 1.0);
}
