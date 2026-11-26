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
uniform sampler2D s_mainbodymask;
uniform sampler2D s_radialmask;


varying vec2 v_texcoord;

uniform float u_alpha;
uniform float blurAmount;
uniform vec2 motionVector;

uniform int numSamples;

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
    vec4 mianbodymask = texture2D(s_mainbodymask, v_texcoord);
    vec4 radialmask = texture2D(s_radialmask, v_texcoord);
    float mask = clamp(mianbodymask.r + radialmask.r, 0.0, 1.0);
    float totalWeight = 0.0;
    vec3 accumulatedColor = vec3(0.0);

    float blurfactor = blurAmount;
    if (enablegradientmask>0.5)
    {
        if(gradientmaskreverse>0.5)
        {
            blurfactor = blurAmount * (1.0-gradient(v_texcoord));
        }
        else
        {
            blurfactor = blurAmount * gradient(v_texcoord);
        }
    }
    for (int i = -numSamples/2; i < numSamples/2; ++i)
    {
        float sampleWeight = 1.0 - abs(float(i)) / float(numSamples);
        vec2 offset = motionVector * float(i) * blurfactor / float(numSamples);
        accumulatedColor += texture2D(s_texture, v_texcoord + offset).rgb * sampleWeight;
        totalWeight += sampleWeight;
    }
    gl_FragColor = mix(src_color,vec4(accumulatedColor / totalWeight, src_color.a),u_alpha*(1.0-mask));
}