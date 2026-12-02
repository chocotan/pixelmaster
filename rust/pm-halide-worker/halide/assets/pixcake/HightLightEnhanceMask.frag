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
uniform float highlightfactor;
uniform float highlightthresholdlow;
uniform float highlightthresholdgigh;
varying vec2 v_texcoord;
uniform float enablegradientmask;
uniform float gradientmaskreverse;
uniform vec2 startPoint1;
uniform vec2 endPoint1;
uniform vec2 startPoint2;
uniform vec2 endPoint2;
uniform float aspect; // 宽高比


float gradient(vec2 texcoord)
{
    vec2 a = startPoint1;
    vec2 b = endPoint1;
    vec2 c = texcoord;
    a.x = a.x*aspect;
    b.x = b.x*aspect;
    c.x = c.x*aspect;
    vec2 ba = b-a;
    vec2 ca = c-a;

    vec2 d = startPoint2;
    vec2 e = endPoint2;
    d.x = d.x*aspect;
    e.x = e.x*aspect;

    vec2 ed = e-d;
    vec2 cd = c-d;
    float t = (dot(ba, ca) / length(ba));
    float r = distance(a,b);
    t = clamp(t/r, 0.0, 1.0);


    float t1 = (dot(ed, cd) / length(ed));
    float r1 = distance(e,d);
    t1 = clamp(t1/r1, 0.0, 1.0);
    return  max(t1,t);
}

void main()
{
    vec4 src_color = texture2D(s_texture, v_texcoord);
    float lum = src_color.r*0.299 + src_color.g*0.587 + src_color.b*0.114;
    float factor = highlightfactor;
    if (enablegradientmask>0.5)
    {
        if(gradientmaskreverse>0.5)
        {
            factor = highlightfactor * (1.0-gradient(v_texcoord));
        }
        else
        {
            factor = highlightfactor * gradient(v_texcoord);
        }
    }
    gl_FragColor = vec4(max(1.0, exp(factor * 10.0 * 0.693147 * (lum - highlightthresholdlow) / (highlightthresholdgigh - highlightthresholdlow))),0.0,0.0,0.0);
}