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

varying vec2 v_texcoord;
uniform sampler2D inputTexture;
uniform float u_strength;
uniform float u_number;
uniform float u_angle;
uniform vec4 u_ScreenParams;
// u_dirCoeffs[8]: 0=left, 1=right, 2=down, 3=up, 4=upLeft, 5=upRight, 6=downLeft, 7=downRight
uniform float u_dirCoeffs[8];

float normpdf(in float x, in float sigma)
{
    return 0.4 * exp(-0.5 * x * x / (sigma * sigma)) / sigma;
}

vec4 gaussianBlur( sampler2D i_InputTex, vec2 i_Uv, vec2 i_Dir, float i_Strength)
{
    float s = i_Strength * 0.25;
    float sigma = 4.0;
    float weight = normpdf(0.0, sigma);
    vec4 sum = vec4(0.0);
    vec2 unit_uv = i_Dir * 4.0;
    vec4 curColor = texture2D(i_InputTex, i_Uv);
    float gamma = 1.;
    vec4 g = curColor;
    g = pow(g, vec4(vec3(gamma), 1));
    vec4 center = g * weight;
    float sum_weight    = weight;
    for(float i=1.;i<=1024.;i+=1.0)
    {
        if (i > abs(s)) break;
        vec2 curRightCoordinate = i_Uv+float(i)*unit_uv;
        vec4 rightColor = texture2D(i_InputTex, curRightCoordinate);
        vec4 rg = rightColor;
        rg = pow(rg, vec4(vec3(gamma), 1));
        weight = normpdf(float(i) / s * 15.0, sigma);
        sum += (rg) * weight;
        sum_weight+=weight*1.0;
    }
    g = (center + sum) / sum_weight;
    return vec4(pow(g, vec4(vec3(1. / gamma), 1)));
}
#define PI 3.1415926
vec2 rot(float angle, vec2 uv)
{
    float theta = angle * PI / 180.;
    mat2 r = mat2(cos(theta), -sin(theta), sin(theta), cos(theta));
    return uv * r;
}

vec4 screenBlend(vec4 base, vec4 layer)
{
    return 1.0 - (1.0 - base) * (1.0 - layer);
}

void main()
{
    vec2 screenSize = u_ScreenParams.xy;
    float rescale = min(u_ScreenParams.x, u_ScreenParams.y) / 720.;
    screenSize /= rescale;

    vec4 blurColorLeft      = gaussianBlur(inputTexture, v_texcoord, u_dirCoeffs[0] * rot(u_angle, vec2( 1,  0)) / screenSize, u_strength);
    vec4 blurColorRight     = gaussianBlur(inputTexture, v_texcoord, u_dirCoeffs[1] * rot(u_angle, vec2(-1,  0)) / screenSize, u_strength);
    vec4 blurColorDown      = gaussianBlur(inputTexture, v_texcoord, u_dirCoeffs[2] * rot(u_angle, vec2( 0,  1)) / screenSize, u_strength);
    vec4 blurColorUp        = gaussianBlur(inputTexture, v_texcoord, u_dirCoeffs[3] * rot(u_angle, vec2( 0, -1)) / screenSize, u_strength);
    vec4 blurColorUpLeft    = gaussianBlur(inputTexture, v_texcoord, u_dirCoeffs[4] * rot(u_angle, vec2( 1, -1)) / screenSize, u_strength);
    vec4 blurColorUpRight   = gaussianBlur(inputTexture, v_texcoord, u_dirCoeffs[5] * rot(u_angle, vec2(-1, -1)) / screenSize, u_strength);
    vec4 blurColorDownLeft  = gaussianBlur(inputTexture, v_texcoord, u_dirCoeffs[6] * rot(u_angle, vec2( 1,  1)) / screenSize, u_strength);
    vec4 blurColorDownRight = gaussianBlur(inputTexture, v_texcoord, u_dirCoeffs[7] * rot(u_angle, vec2(-1,  1)) / screenSize, u_strength);
    vec4 blurColor = screenBlend(screenBlend(screenBlend(blurColorUp, blurColorDown), blurColorLeft), blurColorRight);
    vec4 blurColor1 = blurColor;
    blurColor1 = screenBlend(blurColor1, blurColorUpLeft);
    blurColor1 = screenBlend(blurColor1, blurColorUpRight);
    blurColor1 = screenBlend(blurColor1, blurColorDownLeft);
    blurColor1 = screenBlend(blurColor1, blurColorDownRight);
    blurColor1 = screenBlend(blurColor1, texture2D(inputTexture, v_texcoord));
    blurColor = mix(blurColor, blurColor1, step(.5, u_number));
    gl_FragColor = blurColor;
}
