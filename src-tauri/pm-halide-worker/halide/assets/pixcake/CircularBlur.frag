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
uniform float radius;     // 模糊半径
uniform float width;      // 图像宽度
uniform float height;     // 图像高度
varying vec2 v_texcoord;

#ifdef LIGHTSOURCEBOKEH
uniform sampler2D s_halftexture;
uniform sampler2D s_onefourthtexture;
uniform sampler2D s_hightlightmask;
uniform sampler2D s_oneeighthtexture;
#endif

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
    vec4 colorSum = vec4(0.0);
    int sampleCount = 0;
    vec4 rescolor = texture2D(s_texture, v_texcoord);
    float __srcA = rescolor.a;
    // 遍历一个圆形范围内的像素
    float gradientradius = radius;
    if (enablegradientmask>0.5)
    {
        if(gradientmaskreverse>0.5)
        {
            gradientradius = radius * (1.0-gradient(v_texcoord));
        }
        else
        {
            gradientradius = radius * gradient(v_texcoord);
        }
    }
#ifdef LIGHTSOURCEBOKEH
    if(gradientradius>48.0)
    {
        float scaleradius = gradientradius/8.0;
        for (int x = -int(scaleradius); x <= int(scaleradius); x++)
        {
            for (int y = -int(scaleradius); y <= int(scaleradius); y++)
            {
                float dist = float(x*x + y*y);// 计算与当前像素的距离
                if (dist <= scaleradius * scaleradius)
                {
                    vec2 offset = vec2(float(x), float(y)) / vec2(width/8.0, height/8.0);// 计算偏移
                    vec2 sampleCoords = v_texcoord + offset;

                    // 处理纹理坐标的边界
                    sampleCoords = clamp(sampleCoords, vec2(0.0), vec2(1.0));
                    colorSum += texture2D(s_oneeighthtexture, sampleCoords);// 累加样本颜色
                    sampleCount++;
                }
            }
        }
    }
    else if(gradientradius<=48.0&&gradientradius>16.0)
    {
        float scaleradius = gradientradius/4.0;
        for (int x = -int(scaleradius); x <= int(scaleradius); x++)
        {
            for (int y = -int(scaleradius); y <= int(scaleradius); y++)
            {
                float dist = float(x*x + y*y);// 计算与当前像素的距离
                if (dist <= scaleradius * scaleradius)
                {
                    vec2 offset = vec2(float(x), float(y)) / vec2(width/4.0, height/4.0);// 计算偏移
                    vec2 sampleCoords = v_texcoord + offset;

                    // 处理纹理坐标的边界
                    sampleCoords = clamp(sampleCoords, vec2(0.0), vec2(1.0));
                    colorSum += texture2D(s_onefourthtexture, sampleCoords);// 累加样本颜色
                    sampleCount++;
                }
            }
        }
    }
    else if(gradientradius<=16.0&&gradientradius>8.0)
    {
        float scaleradius = gradientradius/2.0;
        for (int x = -int(scaleradius); x <= int(scaleradius); x++)
        {
            for (int y = -int(scaleradius); y <= int(scaleradius); y++)
            {
                float dist = float(x*x + y*y);// 计算与当前像素的距离
                if (dist <= scaleradius * scaleradius)
                {
                    vec2 offset = vec2(float(x), float(y)) / vec2(width/2.0, height/2.0);// 计算偏移
                    vec2 sampleCoords = v_texcoord + offset;

                    // 处理纹理坐标的边界
                    sampleCoords = clamp(sampleCoords, vec2(0.0), vec2(1.0));
                    colorSum += texture2D(s_halftexture, sampleCoords);// 累加样本颜色
                    sampleCount++;
                }
            }
        }
    }
    else
    {
        for (int x = -int(gradientradius); x <= int(gradientradius); x++)
        {
            for (int y = -int(gradientradius); y <= int(gradientradius); y++)
            {
                float dist = float(x*x + y*y);// 计算与当前像素的距离
                if (dist <= gradientradius * gradientradius)
                {
                    vec2 offset = vec2(float(x), float(y)) / vec2(width, height);// 计算偏移
                    vec2 sampleCoords = v_texcoord + offset;

                    // 处理纹理坐标的边界
                    sampleCoords = clamp(sampleCoords, vec2(0.0), vec2(1.0));
                    colorSum += texture2D(s_texture, sampleCoords);// 累加样本颜色
                    sampleCount++;
                }
            }
        }
    }
#else
    for (int x = -int(gradientradius); x <= int(gradientradius); x++)
    {
        for (int y = -int(gradientradius); y <= int(gradientradius); y++)
        {
            float dist = float(x*x + y*y);// 计算与当前像素的距离
            if (dist <= gradientradius * gradientradius)
            {
                vec2 offset = vec2(float(x), float(y)) / vec2(width, height);// 计算偏移
                vec2 sampleCoords = v_texcoord + offset;

                // 处理纹理坐标的边界
                sampleCoords = clamp(sampleCoords, vec2(0.0), vec2(1.0));
                colorSum += texture2D(s_texture, sampleCoords);// 累加样本颜色
                sampleCount++;
            }
        }
    }
#endif

#ifdef LIGHTSOURCEBOKEH
    float factor = texture2D(s_hightlightmask, v_texcoord).r;
    if(sampleCount<=1)
    {
        gl_FragColor = rescolor;
    }
    else
    {
        rescolor =  colorSum / float(sampleCount);
        gl_FragColor = clamp(vec4(rescolor.r * factor,rescolor.g * factor,rescolor.b * factor,__srcA),vec4(0.0), vec4(1.0));
    }
#else
    if(sampleCount<=1)
    {
        gl_FragColor = rescolor;
    }
    else
    {
        gl_FragColor = colorSum / float(sampleCount);
    }
#endif
}