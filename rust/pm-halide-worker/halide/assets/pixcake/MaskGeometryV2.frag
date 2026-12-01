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

// common attributes:
varying vec2 fragCoord;
varying mat2 rotateMat;
uniform vec2 iResolution;  // The resolution of the window
uniform int uInvert;
uniform int uGradientType;

// attributes for ellipse:
uniform float uXAxis2;
uniform float uYAxis2;
uniform float ellipseFeather;
uniform vec2 uCentralPoint;
uniform int ellipseUpperFeatherPixels[25];
uniform int ellipseLowerFeatherPixels[25];

// attributes for linear gradient:
uniform vec2 uGradientStartPoint;
uniform vec2 uGradientEndPoint;
uniform int linearFeatherPixels[20];

// attributes for circle gradient:
uniform float centerWeight;
uniform float radius;
uniform vec2 centerPos;
uniform int circleUpperFeatherPixels[24];
uniform int circleLowerFeatherPixels[24];

int myMin(int x, int y){
    return x < y ? x : y;
}

float GetEllipsePixel(int feather, int distancePercentage, bool isUpperFeather)
{
    // 0 到 100 % 羽化值
    float pixel = 0.0;
    if (distancePercentage <= 850)
    {
        int idx = distancePercentage / 50;
        pixel =  float(isUpperFeather ? ellipseUpperFeatherPixels[idx] : ellipseLowerFeatherPixels[idx]);
    }
    else if (distancePercentage <= 975)
    {
        int idx = (distancePercentage - 875) / 25 + 18;
        pixel =  float(isUpperFeather ? ellipseUpperFeatherPixels[idx] : ellipseLowerFeatherPixels[idx]);
    }
    else if (distancePercentage == 985)
    {
        pixel = float(isUpperFeather ? ellipseUpperFeatherPixels[23] : ellipseLowerFeatherPixels[23]);
    }
    else
    {
        pixel = float(isUpperFeather ? ellipseUpperFeatherPixels[24] : ellipseLowerFeatherPixels[24]);
    }
    return pixel * 0.003921568627451;
}

float sdfEllipse(vec2 point, vec2 ellipseRadius) {
    vec2 centerOffset = point;
    float xScaled = centerOffset.x / ellipseRadius.x;
    float yScaled = centerOffset.y / ellipseRadius.y;
    float distanceSquared = xScaled * xScaled + yScaled * yScaled;

    // 椭圆内部的点距离为负数，外部的为正数
    float sdf = sqrt(distanceSquared) - 1.0;
    return sdf;
}

void drawGradientEllipse()
{
    vec2 uv = (fragCoord * 2. - 1.) * vec2(iResolution.x / iResolution.y, 1.) - uCentralPoint;
    uv = rotateMat * uv;

    // 根据羽化参数放大椭圆
    float scale = 0.0;
#ifdef ellipseFeather0And2
    scale = mix(1.00557, 1.00557, ellipseFeather * 50.0);
#elif defined(ellipseFeather3And5)
    scale = mix(1.00557, 1.035, (ellipseFeather - 0.02) / 0.03);
#elif defined(ellipseFeather5And9)
    scale = mix(1.035, 1.0555, (ellipseFeather - 0.05) * 25.0);
#elif defined(ellipseFeather9And17)
    if (ellipseFeather <= 0.13)
    {
        scale = mix(1.0555, 1.0555, (ellipseFeather - 0.09) * 25.0);
    }
    else
    {
        scale = mix(1.0555, 1.113, (ellipseFeather - 0.13) * 25.0);
    }
#elif defined(ellipseFeather17And25)
    scale = mix(1.113, 1.157, (ellipseFeather - 0.17) * 12.5);
#elif defined(ellipseFeather25And37) || defined(ellipseFeather37And50)
    scale = mix(1.157, 1.27, ellipseFeather * 4.0 - 1.0);
#elif defined(ellipseFeather50And75)
    scale = mix(1.27, 1.27, ellipseFeather * 4.0 - 2.0);
#elif defined(ellipseFeather75And100)
    scale = mix(1.27, 1.23, ellipseFeather * 4.0 - 3.0);
#endif

    // 计算sdf
    vec2 ra1 = vec2(uXAxis2, uYAxis2) * scale;
    float sdf = -sdfEllipse(uv, ra1);

    // Initialize color as black
    vec3 col = vec3(0.0);
    vec3 baseColor = vec3(1.0);
    // 点到椭圆中心点距离
    float distancePercentage = 1.0 - sdf;
    int lowerDistancePercentage = 0;
    int upperDistancePercentage = 0;
    float mixWeight = 1.0;

    // 0 到 0.85 每 0.05取一个像素
    if (distancePercentage <= 0.85) {
        lowerDistancePercentage = int(distancePercentage * 1000.0) / 50 * 50;
        upperDistancePercentage = myMin(850, lowerDistancePercentage + 50);
        mixWeight = 20.0 * distancePercentage - float(lowerDistancePercentage * 2 / 100);
    }
    else if (distancePercentage <= 0.975) { // 0.85 到 0.985 每 0.025 取一个像素
        lowerDistancePercentage = int(distancePercentage * 1000.0) / 25 * 25;
        upperDistancePercentage = myMin(975, lowerDistancePercentage + 25);
        mixWeight = (distancePercentage - float(lowerDistancePercentage) / 1000.0) * 40.0;
    }
    else if (distancePercentage <= 0.985) {
        lowerDistancePercentage = 975;
        upperDistancePercentage = 985;
        mixWeight = (distancePercentage - 0.975) * 100.0;
    }
    else {
        lowerDistancePercentage = 985;
        upperDistancePercentage = 1000;
        mixWeight = (distancePercentage - 0.985) * 66.666666667;
    }

    int lowerFeather = 0;
    int upperFeather = 0;
    float featherWeight = 0.0;
    float eFeather = ellipseFeather * 100.0;

#ifdef ellipseFeather0And2
    featherWeight = clamp(eFeather, 0.0, 1.0);
    lowerFeather = 0;
    upperFeather = 2;
#elif defined(ellipseFeather3And5)
    featherWeight = (eFeather - 3.0) * 0.3333333333;
    lowerFeather = 3;
    upperFeather = 5;
#elif defined(ellipseFeather5And9)
    featherWeight = (eFeather - 5.0) * 0.25;
    lowerFeather = 5;
    upperFeather = 9;
#elif defined(ellipseFeather9And17)
    featherWeight = (eFeather - 9.0) * 0.125;
    lowerFeather = 9;
    upperFeather = 17;
#elif defined(ellipseFeather17And25)
    featherWeight = (eFeather - 17.0) * 0.125;
    lowerFeather = 17;
    upperFeather = 25;
#elif defined(ellipseFeather25And37)
    featherWeight = (eFeather - 25.0) * 0.08333333;
    lowerFeather = 25;
    upperFeather = 37;
#elif defined(ellipseFeather37And50)
    featherWeight = (eFeather - 37.0) * 0.07692308;
    lowerFeather = 37;
    upperFeather = 50;
#elif defined(ellipseFeather50And75)
    featherWeight = (eFeather - 50.0) * 0.04;
    lowerFeather = 50;
    upperFeather = 75;
#elif defined(ellipseFeather75And100)
    featherWeight = (eFeather - 75.0) * 0.04;
    lowerFeather = 75;
    upperFeather = 100;
#endif
    float pixelValue1 = mix(GetEllipsePixel(lowerFeather, lowerDistancePercentage, false), GetEllipsePixel(upperFeather, lowerDistancePercentage, true), featherWeight);
    float pixelValue2 = mix(GetEllipsePixel(lowerFeather, upperDistancePercentage, false), GetEllipsePixel(upperFeather, upperDistancePercentage, true), featherWeight);
    baseColor = vec3(mix(pixelValue1, pixelValue2, mixWeight));

    if (sdf >= 0.0) {
        col = baseColor;
    }

    if (uInvert == 0) {
        gl_FragColor = vec4(col, 1.);
    }
    else {
        gl_FragColor = vec4(1. - col, 1.);
    }
}

float GetLinearGradientPixel(float x, float edge0, float edge1) {
    float t = (x - edge0) / (edge1 - edge0);

    if (t <= 0.0)
    {
        return 1.0;
    }

    float onePixel = 0.003921568627451;
    int pixelId1 = 0, pixelId2 = 0;
    float mixWeight = 0.0;

    if (t > 1.0)
    {
        return 0.0;
    }
    else if (t >= 0.9)
    {
        pixelId1 = 0;
        pixelId2 = 0;
    }
    else
    {
        mixWeight = (t - 0.9) * (-20.0);
        pixelId1 = int(mixWeight) + 1;
        pixelId2 = pixelId1 + 1;
        mixWeight -= float(pixelId1) - 1.0;
    }
    return mix(float(linearFeatherPixels[pixelId1]) * onePixel, float(linearFeatherPixels[pixelId2]) * onePixel, mixWeight);
}


vec3 linearGradient(vec2 p, vec2 startPoint, vec2 endPoint)
{
    // Calculate vector from start to end point
    vec2 gradientVec = endPoint - startPoint;

    // Project point onto the gradient vector using dot product
    float t = dot(p - startPoint, gradientVec) / dot(gradientVec, gradientVec);

    // Linearly interpolate between the start and end colors
    vec3 result = vec3(GetLinearGradientPixel(t, 0.0, 1.0));

    return result;
}

void drawLinearGradient()
{
    // Normalize coordinates to -1..1
    vec2 uv = (fragCoord * 2. - 1.) * vec2(iResolution.x / iResolution.y, 1.);
    uv = rotateMat * uv;             // Rotate the point

    // Define start and end points of the gradient
    vec2 startPoint = vec2(uGradientStartPoint.x, uGradientStartPoint.y);  // Start point in normalized coordinates
    vec2 endPoint = vec2(uGradientEndPoint.x, uGradientEndPoint.y);        // End point in normalized coordinates

    vec3 color = linearGradient(uv, startPoint, endPoint);

    // Set the fragment color
    gl_FragColor = vec4(color, 1.);
}

float GetCirclePixel(int feather, int distancePercentage, bool isUpperFeather)
{
    // 0 到 100 % 羽化值
    float pixel = 0.0;
    if (distancePercentage <= 850)
    {
        int idx = distancePercentage / 50;
        pixel = float(isUpperFeather ? circleUpperFeatherPixels[idx] : circleLowerFeatherPixels[idx]);
    }
    else
    {
        int idx = (distancePercentage - 850) / 25 + 17;
        pixel = float(isUpperFeather ? circleUpperFeatherPixels[idx] : circleLowerFeatherPixels[idx]);
    }
    return pixel * 0.003921568627451;
}

void drawCircleGradient()
{
    vec2 uv = (fragCoord * 2. - 1.) * vec2(iResolution.x / iResolution.y, 1.);

    // 到圆心点的距离
    float distanceToCenterPos = length(centerPos - uv);
    if (distanceToCenterPos > radius)
    {
        gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    float featherWeight = 0.0;
    int lowerFeather = 0, upperFeather = 0;
#ifdef circleFeather0And9
    featherWeight = (centerWeight - 1.0) / (-0.256111);
    lowerFeather = 0;
    upperFeather = 9;
#elif defined(circleFeather9And16)
    featherWeight = clamp((centerWeight - 0.743889) / (-0.166765), 0.0, 1.0);
    lowerFeather = 9;
    upperFeather = 16;
#elif defined(circleFeather16And25)
    featherWeight = clamp((centerWeight - 0.577124) / (-0.161784), 0.0, 1.0);
    lowerFeather = 16;
    upperFeather = 25;
#elif defined(circleFeather25And37)
    featherWeight = clamp((centerWeight - 0.41534) / (-0.143314), 0.0, 1.0);;
    lowerFeather = 25;
    upperFeather = 37;
#elif defined(circleFeather37And50)
    featherWeight = clamp((centerWeight - 0.272026) / (-0.110016), 0.0, 1.0);
    lowerFeather = 37;
    upperFeather = 50;
#elif defined(circleFeather50And75)
    featherWeight = clamp((centerWeight - 0.16201) / (-0.112157), 0.0, 1.0);
    lowerFeather = 50;
    upperFeather = 75;
#elif defined(circleFeather75And100)
    featherWeight = clamp(1.0 - centerWeight / 0.049853, 0.0, 1.0);
    lowerFeather = 75;
    upperFeather = 100;
#endif

    float distancePercentage = distanceToCenterPos / radius;
    int lowerDistancePercentage = 0, upperDistancePercentage = 0;
    float mixWeight = 1.0;
    // 0 到 0.85 每 0.05取一个像素
    if (distancePercentage <= 0.85)
    {
        lowerDistancePercentage = int(distancePercentage * 1000.0) / 50 * 50;
        upperDistancePercentage = myMin(850, lowerDistancePercentage + 50);
        mixWeight = 20.0 * distancePercentage - float(lowerDistancePercentage * 2 / 100);
    }
    else // 0.85 到 1 每 0.025 取一个像素
    {
        lowerDistancePercentage = int(distancePercentage * 1000.0) / 25 * 25;
        upperDistancePercentage = myMin(1000, lowerDistancePercentage + 25);
        mixWeight = (distancePercentage - float(lowerDistancePercentage) / 1000.0) * 40.0;
    }
    mixWeight = clamp(mixWeight, 0.0, 1.0);
    float pixelValue1 = mix(GetCirclePixel(lowerFeather, lowerDistancePercentage, false), GetCirclePixel(upperFeather, lowerDistancePercentage, true), featherWeight);
    float pixelValue2 = mix(GetCirclePixel(lowerFeather, upperDistancePercentage, false), GetCirclePixel(upperFeather, upperDistancePercentage, true), featherWeight);
    gl_FragColor = vec4(vec3(mix(pixelValue1, pixelValue2, mixWeight)), 1.0);
}
void main()
{
    if (uGradientType == 0) {
        drawGradientEllipse();
    }
    else if (uGradientType == 1) {
        drawLinearGradient();
    }
    else if (uGradientType == 2){
        drawCircleGradient();
    }
}

