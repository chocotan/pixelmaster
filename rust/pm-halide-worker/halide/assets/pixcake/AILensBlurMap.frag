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

uniform sampler2D s_tempFrameTexture;
uniform sampler2D s_lastFrameTexture;

uniform highp float u_leftFocus;
uniform highp float u_rightFocus;
uniform highp float u_alpha;

void main()
{
    vec4 tempColor = texture2D(s_tempFrameTexture, v_texcoordSrc);
    vec4 lastColor = texture2D(s_lastFrameTexture, v_texcoordSrc);
    vec4 result = vec4(0.0,0.0,0.0,1.0);
    float tempR = tempColor.r;
    float lastR = lastColor.r;
    float temp = 0.0;
    float temp2 = 1.0;
    temp = (u_leftFocus+u_rightFocus)/2.0;
    #if defined (AILensBlur_Add)
        temp2 = temp;
        temp = u_alpha * tempR;
        //temp2 = u_leftFocus < (1.0 - u_rightFocus) ? min(lastR + temp * (1.0 - lastR),1.0) : max(lastR - temp * lastR,0.0);
        //result.r = u_leftFocus < (1.0 - u_rightFocus) ? (temp2 > u_rightFocus? u_rightFocus + (temp2 - u_rightFocus) * temp2 *temp2 *temp2:temp2):(temp2 < u_leftFocus? u_leftFocus - (u_leftFocus - temp2) * (1.0 - temp2) * (1.0 - temp2) * (1.0 - temp2):temp2);
        result.r = lastR > temp2 ?
        ((u_leftFocus - (1.0 - u_rightFocus)) > 0.1)?
        (temp >= 0.5 ? u_leftFocus - pow((temp - 0.5)*(1.0/0.5), 3.0) * u_leftFocus:(lastR - temp / 0.5 * (lastR - u_leftFocus))):(lastR < u_rightFocus ?(temp >= 0.5 ? u_rightFocus + pow((temp - 0.5)*(1.0/0.5), 3.0) * (1.0 - u_rightFocus):(lastR + temp / 0.5 * (u_rightFocus - lastR))):lastR + temp * (1.0 - lastR))
        :(((1.0 - u_rightFocus) - u_leftFocus) > 0.1)?
        (temp >= 0.5 ? u_rightFocus + pow((temp - 0.5)*(1.0/0.5), 3.0) * (1.0 - u_rightFocus):(lastR + temp / 0.5 * (u_rightFocus - lastR))):(lastR > u_leftFocus ?(temp >= 0.5 ? u_leftFocus - pow((temp - 0.5)*(1.0/0.5), 3.0) * u_leftFocus:(lastR - temp / 0.5 * (lastR - u_leftFocus))):lastR - temp * lastR);
        //result.r = lastR > temp ? u_rightFocus > 0.8 && ((u_leftFocus - (1.0 - u_rightFocus)) > 0.2)?u_leftFocus - (u_leftFocus - temp2) * (1.0 - temp2) * (1.0 - temp2):u_rightFocus + (temp2 - u_rightFocus) * temp2 * temp2:u_leftFocus < 0.2 && (((1.0 - u_rightFocus) - u_leftFocus) > 0.2)?u_rightFocus + (temp2 - u_rightFocus) * temp2 * temp2:u_leftFocus - (u_leftFocus - temp2) * (1.0 - temp2) * (1.0 - temp2);
        result.r = temp > 0.0? result.r:lastColor.r;
        result.g = max(lastColor.g,temp);
    #elif defined(AILensBlur_Sub)
        temp2 = temp;
        temp = u_alpha * tempR;
        //result.r = u_leftFocus < (1.0 - u_rightFocus) ? (temp >= 0.9 ? u_rightFocus - (temp - 0.9) * 10.0 * (u_rightFocus - temp2):(lastR - (1.0 - pow(1.0 - (temp/0.9), 3.0)) * (lastR - u_rightFocus))): (temp >= 0.9 ? u_leftFocus + (temp - 0.9) * 10.0 * (temp2 - u_leftFocus):(lastR + (1.0 - pow(1.0 - (temp/0.9), 3.0)) * (u_leftFocus - lastR)));
        result.r = lastR > temp2 ? (temp >= 0.9 ? u_rightFocus - (temp - 0.9) * 10.0 * (u_rightFocus - temp2):(lastR - (1.0 - pow(1.0 - (temp/0.9), 6.0)) * (lastR - u_rightFocus))): (temp >= 0.9 ? u_leftFocus + (temp - 0.9) * 10.0 * (temp2 - u_leftFocus):(lastR + (1.0 - pow(1.0 - (temp/0.9), 6.0)) * (u_leftFocus - lastR)));
        //result.r = lastR > temp2 ? (lastR - temp * (lastR - temp2)):(lastR + temp * (temp2 - lastR));
        result.r = temp > 0.0? result.r:lastColor.r;
        result.g = max(lastColor.g,temp);
    #elif defined(AILensBlur_Mask)
        tempR = 0.60 + (0.06 * u_alpha);
        temp2 = (2.0 - lastR);
        temp = min(1.0,lastR*temp2);
        lastColor = vec4(tempR,tempColor.g*(0.25 - temp*0.05),tempColor.b*(0.25 - temp*0.05),1.0);
        result = lastR > 0.0 ? vec4(mix(tempColor.rgb, lastColor.rgb,temp),1.0) : tempColor;
    #endif
    gl_FragColor = result;
}
