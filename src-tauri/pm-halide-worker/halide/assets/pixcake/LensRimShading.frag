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
uniform sampler2D s_texture;

uniform int texW;
uniform int texH;
uniform float blurSize;
uniform float size;
#ifdef LIGHTSIZE
uniform float lightSize;
#endif
uniform float circleSize;
#define PI 3.1415926
vec2 oriUV(vec2 newUV,float inputRatio){
vec2 uv1=newUV;
if(inputRatio > 1.0) {
uv1 -= 0.5;
uv1.y *= inputRatio;
uv1 += 0.5;
}
if(inputRatio < 1.0) {
uv1 -= 0.5;
uv1.x /= inputRatio;
uv1 += 0.5;
}
return uv1;
}
void main()
{
    float inputRatio = float(texW) / float(texH);
    vec2 uv1 = vec2(v_texcoord.x , v_texcoord.y);
    if(inputRatio > 1.0) {
        uv1 -= 0.5;
        uv1.y /= inputRatio;
        uv1 += 0.5;
    }
    if(inputRatio < 1.0) {
        uv1 -= 0.5;
        uv1.x *= inputRatio;
        uv1 += 0.5;
    }


    uv1=(uv1-0.5)/circleSize+0.5;
    vec2 myUV=uv1-0.5;
    float d=length(myUV);
    float flag=smoothstep(0.3,0.5,d);
    float newflag=smoothstep(0.49,0.5,d);
    vec2 blurStep=normalize(uv1-0.5)/max(float(texH),float(texW));
    uv1=(uv1-0.5)*circleSize+0.5;

#ifdef LIGHTSIZE
    vec2 newUV1=(uv1-0.5)*lightSize+0.5;
    uv1=mix(uv1,newUV1,newflag);
    blurStep *=mix(blurSize,-12.0,newflag);
#else
    blurStep *=blurSize;
#endif

    vec4 resultCol=vec4(0.0);
    float allWeight=0.0;
    float weight=1.0;
    for(float i=1.0;i<9.0;i++){
        resultCol += texture2D(s_texture,  oriUV(uv1+0.5*i*flag*blurStep,inputRatio))*weight;
        allWeight+=weight;
        weight*=0.9;
    }
    resultCol/=allWeight;

    resultCol.a=texture2D(s_texture,  v_texcoord).a;

    gl_FragColor = vec4(resultCol);
}