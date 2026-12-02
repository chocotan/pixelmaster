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

uniform sampler2D blur_img;
uniform sampler2D src_img_org;
uniform sampler2D depth_img;
uniform sampler2D alpha_img;
uniform sampler2D mask_img;

uniform float index;
uniform float blend_depth_mid;
uniform float blend_depth_th;
uniform float blend_extend_ratio;


void main(void)
{
    float depth = texture2D(depth_img, v_texcoordOut).r * 255.0;
    float depth_diff = abs(depth - blend_depth_mid);
    float alpha = clamp((depth_diff - blend_depth_th) * blend_extend_ratio, 0.0, 1.0);
    
    if (index < 0.5)
    {
        float fg_alpha = texture2D(alpha_img, v_texcoordOut).r > 0.0 ? 1.0 : 0.0;
        alpha = max(alpha, fg_alpha);
    }
    else
    {
        float mask = texture2D(mask_img, v_texcoordOut).r > 0.0 ? 1.0 : 0.0;
        alpha = max(alpha, mask);
    }


    
    vec4 blur = texture2D(blur_img, v_texcoordOut);
    vec4 org = texture2D(src_img_org, v_texcoordOut);
    vec4 dst = mix(org, blur, alpha);
    dst = clamp(dst, vec4(0.0), vec4(1.0));
    
    
    gl_FragColor = vec4(dst.rgb, org.a);
}

