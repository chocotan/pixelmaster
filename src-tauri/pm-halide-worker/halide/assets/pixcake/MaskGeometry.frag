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
uniform float uXAxis1;
uniform float uYAxis1;
uniform float uXAxis2;
uniform float uYAxis2;
uniform vec2 uCentralPoint;

// attributes for linear gradient:
uniform vec2 uGradientStartPoint;
uniform vec2 uGradientEndPoint;
uniform float uGradientStart;
uniform float uGradientEnd;

// Signed distance function for a circle
float sdCircle(vec2 p, float r)
{
    return length(p) - r;
}

// Function to create the gradient effect
float gradient(float d, float width)
{
    return smoothstep(0., width, d);
}

float msign(float x)
{
    return (x < 0.) ? -1. : 1.;
}

// Function for signed distance of an ellipse
float sdEllipse(vec2 p, vec2 ab)
{
    if (abs(ab.x - ab.y) < 0.00001)
        return length(p) - ab.x;
    p = abs(p);
    if (p.x > p.y) {
        p = p.yx;
        ab = ab.yx;
    }

    float l = ab.y * ab.y - ab.x * ab.x;

    float m = ab.x * p.x / l;
    float n = ab.y * p.y / l;
    float m2 = m * m;
    float n2 = n * n;

    float c = (m2 + n2 - 1.) * .3333333333;
    float c3 = c * c * c;

    float d = c3 + m2 * n2;
    float q = d + m2 * n2;
    float g = m + m * n2;

    float co;

    if (d < 0.) {
        float h = acos(min(q/c3, 1.0))*.3333333333;
        float s = cos(h) + 2.;
        float t = sin(h) * 1.732051;
        float rx = sqrt(m2 - c * (s + t));
        float ry = sqrt(m2 - c * (s - t));
        co = ry + sign(l) * rx + abs(g) / (rx * ry);
    }
    else {
        float h = 2. * m * n * sqrt(d);
        float s = msign(q + h) * pow(abs(q + h), .3333333333);
        float t = msign(q - h) * pow(abs(q - h), .3333333333);
        float rx = -(s + t) - c * 4. + 2. * m2;
        float ry = (s - t) * sqrt(3.);
        float rm = sqrt(rx * rx + ry * ry);
        co = ry / sqrt(rm - rx) + 2. * g / rm;
    }
    co = (co - m) * .5;

    float si = sqrt(max(1. - co * co, 0.));

    vec2 r = ab * vec2(co, si);

    return length(r - p) * msign(p.y - r.y);
}



//vec2 findEllipseLineIntersection(vec2 M, float Rx, float Ry, vec2 P)
//{
//    float m = (P.y - M.y) / (P.x - M.x);
//    float c = M.y - m * M.x;
//
//    float A = 1. / (Rx * Rx) + (m * m) / (Ry * Ry);
//    float B = 2. * m * c / (Ry * Ry) - 2. * M.x / (Rx * Rx) - 2. * M.y * m / (Ry * Ry);
//    float C = M.x * M.x / (Rx * Rx) + M.y * M.y / (Ry * Ry) + c * c / (Ry * Ry) - 2. * M.y * c / (Ry * Ry) - 1.;
//
//    float discriminant = B * B - 4. * A * C;
//
//    if (discriminant >= 0.) {
//        float sqrtDis = sqrt(discriminant);
//        float den = 1.0 / (A + A);
//        float x1 = (-B + sqrtDis) * den;
//        float x2 = (-B - sqrtDis) * den;
//
//        float y1 = m * x1 + c;
//        float y2 = m * x2 + c;
//
//        vec2 intersection1 = vec2(x1, y1);
//        vec2 intersection2 = vec2(x2, y2);
//        // Check which intersection is closer to P
//        float dist1 = distance(intersection1, P);
//        float dist2 = distance(intersection2, P);
//
//        if (dist1 < dist2) {
//            return intersection1;
//        }
//        else {
//            return intersection2;
//        }
//    }
//}

void drawGradientEllipse()
{
    vec2 offset = uCentralPoint;
    vec2 uv = (fragCoord * 2. - 1.) * vec2(iResolution.x / iResolution.y, 1.) - offset;
    uv =  rotateMat*uv;             // Rotate the point

    vec2 ra1 = vec2(uXAxis1, uYAxis1);
    vec2 ra2Temp = vec2(uXAxis2, uYAxis2);
    vec2 ra2 = ra2Temp * (2.0 - ra1.x / ra2Temp.x);
    ra2 = min(ra2, ra2Temp * 1.5);

    // Compute the signed distance for inner and outer circles
    float dInner = sdEllipse(uv, ra1);
    float dOuter = sdEllipse(uv, ra2);

    // Initialize color as black
    vec3 col = vec3(0.0);
    vec3 baseColor = vec3(1.);

    // Check if the point is within the inner circle
    if (dInner < 0.) {
        // Inside the inner circle
        col = baseColor;  // Inner circle color (black)
    }
    else if (dOuter < 0.) {
        float t = gradient(dInner / (dInner - dOuter), 1.);
        col = vec3(1.0 - t);
    }

    if (uInvert == 0) {
        gl_FragColor = vec4(col, 1.);
    }
    else {
        gl_FragColor = vec4(1. - col, 1.);
    }
}

float easeInOut(float x, float easeInIntensity, float easeOutIntensity) {
    if (x < 0.5) {
        return pow(2.0 * x, easeInIntensity) * 0.5;
    } else {
        return (1.0 - pow(2.0 * (1.0 - x), easeOutIntensity)) * 0.5 + 0.5;
    }
}

float modifiedSmoothstep(float x, float edge0, float edge1, float easeInIntensity, float easeOutIntensity) {
    float t = clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);  // Normalize x

    // Apply ease-in and ease-out intensities
    float t_easeIn = pow(t, easeInIntensity);
    float t_easeOut = pow(t, easeOutIntensity);

    // Blend the two curves based on the value of t
    // When t is close to 0, the ease-in curve dominates, and when t is close to 1, the ease-out curve dominates.
    float modifiedT = mix(t_easeIn, t_easeOut, t);

    // Apply the modified T to the smoothstep polynomial
    return modifiedT * modifiedT * (3.0 - 2.0 * modifiedT);
}



vec3 linearGradient(vec2 p,
                    vec2 startPoint,
                    vec2 endPoint,
                    vec3 colorStart,
                    vec3 colorEnd)
{
    // Calculate vector from start to end point
    vec2 gradientVec = endPoint - startPoint;

    // Project point onto the gradient vector using dot product
    float t = dot(p - startPoint, gradientVec) / dot(gradientVec, gradientVec);

    // Clamp the proportion within the range [0, 1]
    float proportion = clamp(t, 0.0, 1.0);

    float firstPartFract = uGradientStart * 3.0; // default value: 1.5
    float secondPartFract = uGradientEnd * 3.0; // default value:
    proportion = modifiedSmoothstep(proportion, 0.0, 1.0, firstPartFract, secondPartFract);

    // Linearly interpolate between the start and end colors
    vec3 result = mix(vec3(1.0), vec3(0.0), proportion);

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

    // Get the color for the current pixel
    vec3 gradientColorStart = vec3(uGradientStart);
    vec3 gradientColorEnd = vec3(uGradientEnd);
    vec3 color = linearGradient(uv, startPoint, endPoint, gradientColorStart, gradientColorEnd);

    // Set the fragment color
    if (uInvert == 0) {
        gl_FragColor = vec4(color, 1.);
    }
    else {
        gl_FragColor = vec4(1. - color, 1.);
    }
}

void main()
{
    if (uGradientType == 0) {
        drawGradientEllipse();
    }
    else if (uGradientType == 1) {
        drawLinearGradient();
    }
}
