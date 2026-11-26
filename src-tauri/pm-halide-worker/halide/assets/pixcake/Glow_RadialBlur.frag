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

varying vec2 v_texcoord;

uniform sampler2D s_texture;

uniform float degree;
uniform float num_samples;
uniform vec2 size;


void main()
{
    vec3 all_color = texture2D(s_texture, v_texcoord).rgb / num_samples;
    float all_weight = 1.0 / num_samples;
//    vec3 all_color = texture2D(s_texture, v_texcoord).rgb;
//    float all_weight = 1.0;

    
    float dis_ratio = distance(v_texcoord, vec2(0.5, 0.5));
    vec2 direction = normalize(v_texcoord - vec2(0.5, 0.5));

    vec2 ratio = direction * size * dis_ratio * degree;// / num_samples;
    for (int i = 1; i < 1000; ++i)
    {
        float i_f = float(i);
        if (i_f > num_samples) {
            break;
        }
        float weight = i_f / num_samples;
        vec2 sampleOffset = ratio * i_f;

        vec2 sampleTexCoords = v_texcoord - sampleOffset;
        sampleTexCoords = clamp(sampleTexCoords, vec2(0.0), vec2(1.0));
        all_color += texture2D(s_texture, sampleTexCoords).rgb * weight;
        all_weight += weight;
    }

    gl_FragColor = vec4(all_color / all_weight, 1.0);
}
