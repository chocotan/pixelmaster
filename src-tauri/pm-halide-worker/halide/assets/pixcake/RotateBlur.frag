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

uniform vec2 center; // 旋转中心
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
    vec4 src_color = texture2D(s_texture, v_texcoord);
    vec4 mianbodymask = texture2D(s_mainbodymask, v_texcoord);
    vec4 radialmask = texture2D(s_radialmask, v_texcoord);
    float mask = clamp(mianbodymask.r + radialmask.r, 0.0, 1.0);
    vec3 accumulatedColor = vec3(0.0); // 累积颜色
    float totalWeight = 0.0; // 累积权重

    // 计算当前片元到旋转中心的距离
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
    float radiusToCenter = distance(re_texcoord, re_center);
    float distanceToCenter = radiusToCenter - radius;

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

    // 只有距离旋转中心在半径范围内的像素才进行旋转模糊
    if (distanceToCenter >= 0.0)
    {
        // 每次采样的角度偏移量
        float angleStep = 1.0;
#ifdef LINEARBLUR
        // 线性模式：弧长 (≈ radiusToCenter * 总扫角) 随 distanceToCenter 线性增长
        // 总扫角 = blurfactor * distanceToCenter / radiusToCenter
        angleStep = blurfactor * distanceToCenter / (max(radiusToCenter, 1e-5) * float(numSamples));
#else
        // 默认（二次）模式：弧长 ≈ blurfactor * radiusToCenter * distanceToCenter
        angleStep = blurfactor * distanceToCenter / float(numSamples);
#endif

        // 对于每个采样点，计算旋转偏移量
        for (int i = 0; i < numSamples; ++i)
        {
            // 计算每个样本的旋转角度
            float angle = float(i) * angleStep;

            // 计算旋转偏移量，基于旋转中心和角度
            vec2 offset;
#ifdef PERFECTCIRCLE
            offset = re_texcoord - re_center; // 计算当前纹理坐标相对于旋转中心的偏移
#else
            offset = v_texcoord - center; // 计算当前纹理坐标相对于旋转中心的偏移
#endif
            float cosTheta = cos(angle);
            float sinTheta = sin(angle);

            // 旋转偏移量
            vec2 rotatedOffset = vec2(
                cosTheta * offset.x - sinTheta * offset.y,
                sinTheta * offset.x + cosTheta * offset.y
            );

            // 计算旋转后的纹理坐标
            vec2 rotatedTexCoords;
#ifdef PERFECTCIRCLE
            rotatedTexCoords = re_center + rotatedOffset;
            if(aspect>1.0)
            {
                rotatedTexCoords.x = rotatedTexCoords.x/aspect;
            }
            else
            {
                rotatedTexCoords.y = rotatedTexCoords.y*aspect;
            }
#else
            rotatedTexCoords = center + rotatedOffset;
#endif
            // 采样当前帧的颜色，并加权累积
            float weight = 1.0 / float(numSamples); // 每个样本的权重
            accumulatedColor += texture2D(s_texture, rotatedTexCoords).rgb * weight;
            totalWeight += weight;
        }
    }
    else
    {
        // 如果当前像素距离旋转中心超过半径，不进行旋转模糊，直接采样
        accumulatedColor = texture2D(s_texture, v_texcoord).rgb;
        totalWeight = 1.0;
    }

    // 归一化累积颜色并输出
    gl_FragColor = mix(src_color,vec4(accumulatedColor / totalWeight, src_color.a),u_alpha*(1.0-mask));
}