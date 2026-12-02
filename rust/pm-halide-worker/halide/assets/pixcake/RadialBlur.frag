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
uniform int numSamples;

uniform vec2 center;
uniform float radius; // 圆形区域半径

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
    vec4 mianbodymask = texture2D(s_mainbodymask, v_texcoord);
    vec4 radialmask = texture2D(s_radialmask, v_texcoord);
    float mask = clamp(mianbodymask.r + radialmask.r, 0.0, 1.0);
    vec4 src_color = texture2D(s_texture, v_texcoord);
    vec3 accumulatedColor = vec3(0.0); // 累积颜色
    float totalWeight = 0.0; // 累积权重
    // 计算当前片元到旋转中心的偏移
    vec2 offset = v_texcoord - center;
    vec2 re_texcoord = v_texcoord;
    vec2 re_center = center;
    if(aspect>1.0)
    {
        re_texcoord.x = re_texcoord.x*aspect;
        re_center.x = re_center.x*aspect;
    }
    else
    {
        re_texcoord.y = re_texcoord.y/aspect;
        re_center.y = re_center.y/aspect;
    }
    float distanceToCenter = distance(re_texcoord, re_center) - radius;

    // 如果当前片元非常接近中心，直接采样并返回
    if (distanceToCenter <= 0.0)
    {
        gl_FragColor = texture2D(s_texture, v_texcoord);
        return;
    }

    // 计算模糊方向，沿着从中心到当前片元的径向方向
    vec2 direction = normalize(offset); // 获取从中心到当前像素的方向
    float maxDistance = 1.0; // 最大模糊影响距离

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

    // 逐步沿着径向方向进行多次采样
    for (int i = 0; i < numSamples; ++i)
    {
        // 根据模糊强度和距离逐步增加偏移
        float weight = 1.0  / float(numSamples); // 越远的样本权重越小
        vec2 sampleOffset = direction * distanceToCenter * float(i) * blurfactor / float(numSamples); // 采样偏移

        // 计算采样位置
        vec2 sampleTexCoords = v_texcoord -  sampleOffset;

        // 防止采样超出边界
        sampleTexCoords = clamp(sampleTexCoords, vec2(0.0), vec2(1.0));

        // 采样当前帧的颜色，并加权累积
        accumulatedColor += texture2D(s_texture, sampleTexCoords).rgb * weight;
        totalWeight += weight;
    }

    // 归一化累积颜色并输出
    gl_FragColor = mix(src_color,vec4(accumulatedColor / totalWeight, 1.0),u_alpha*(1.0-mask));
}
