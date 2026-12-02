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
varying vec2 v_texcoord;

uniform float blurAmount;
uniform vec2 motionVector;
uniform float u_alpha;

uniform int numSamples;

void main()
{
    vec4 src_color = texture2D(s_texture, v_texcoord);
    float totalWeight = 0.0;
    vec4 accumulatedColor = vec4(0.0);

    for (int i = 0; i < numSamples; ++i)
    {
        float sampleWeight = 1.0 / float(numSamples);
        vec2 offset1 = motionVector * blurAmount + float(i) / float(numSamples) * motionVector * 0.01;
        vec2 offset2 = motionVector * blurAmount - float(i) / float(numSamples) * motionVector * 0.01;
        accumulatedColor += texture2D(s_texture, v_texcoord + offset1) * sampleWeight;
        accumulatedColor += texture2D(s_texture, v_texcoord + offset2) * sampleWeight;
        totalWeight += 4.0 * sampleWeight;
    }
    float gray = accumulatedColor.r * 0.2989 + accumulatedColor.g * 0.5870 + accumulatedColor.b * 0.1140;

    gl_FragColor = mix(accumulatedColor,vec4(gray/totalWeight, gray/totalWeight, gray/totalWeight, 1.0),u_alpha);
}
