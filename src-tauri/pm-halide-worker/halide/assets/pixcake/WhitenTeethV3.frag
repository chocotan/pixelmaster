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

uniform sampler2D s_src_texture;
uniform sampler2D s_mask_texture;
uniform sampler2D s_whiten_texture;
uniform sampler2D s_bright_texture;

varying highp vec2 v_texcoordOut;

uniform float u_softlight_alpha;
uniform float u_degree;


// 基于512 * 512的基准图
vec3 Lut3D(vec3 textureColor, sampler2D s_LutTex,float degree)
{
   float blueColor = textureColor.b * 63.0;
   vec2 quad1;
   quad1.y = floor(floor(blueColor) / 8.0);
   quad1.x = floor(blueColor) - (quad1.y * 8.0);
   vec2 quad2;
   quad2.y = floor(ceil(blueColor) / 8.0);
   quad2.x = ceil(blueColor) - (quad2.y * 8.0);
   vec2 texPos1;
   texPos1.x = (quad1.x * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.r);
   texPos1.y = (quad1.y * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.g);
   vec2 texPos2;
   texPos2.x = (quad2.x * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.r);
   texPos2.y = (quad2.y * 0.125) + 0.0009765625 + ((0.125 - 0.001953125) * textureColor.g);
   vec4 newColor1 = texture2D(s_LutTex, texPos1);
   vec4 newColor2 = texture2D(s_LutTex, texPos2);
   vec4 newColor = mix(newColor1, newColor2, fract(blueColor));
   newColor.rgb = mix(textureColor,newColor.rgb,degree);
   return newColor.rgb;
}


float SoflLight(float color_a, float color_b)
{
    if (color_b <= 0.5)
    {
        return (color_a * color_b) / 0.5 + color_a * color_a * (1.0 - 2.0 * color_b);
    }
    else
    {
        return (color_a * (1.0 - color_b)) / 0.5 + sqrt(color_a) * (2.0 * color_b - 1.0);
    }
}

void main() 
{
    vec4 origColor = texture2D(s_src_texture, v_texcoordOut);
    vec3 src_color =origColor.rgb;
    vec3 mask_color = texture2D(s_mask_texture, v_texcoordOut).rgb;
    vec3 res_color = src_color;

    float whiten_val = mask_color.r*u_degree;
    float bright_val = mask_color.g*u_degree;
    #if defined(USE_GRAY_FUSE)
        float gray = dot(src_color.rgb, vec3(0.298912, 0.586611, 0.114478));
        whiten_val = whiten_val*gray;
        bright_val = bright_val*gray;
    #endif

    if (whiten_val > 0.001)
    {
        res_color = Lut3D(src_color, s_whiten_texture,whiten_val);
    }
    if (bright_val > 0.001)
    {
        res_color = Lut3D(res_color, s_bright_texture,bright_val);
    }

    // 和白色进行柔光叠加
    if (u_softlight_alpha > 0.0)
    {
        res_color.r = mix(res_color.r, SoflLight(res_color.r, 1.0), u_softlight_alpha);
        res_color.g = mix(res_color.g, SoflLight(res_color.g, 1.0), u_softlight_alpha);
        res_color.b = mix(res_color.b, SoflLight(res_color.b, 1.0), u_softlight_alpha);
    }

    gl_FragColor = vec4(res_color, origColor.a);
}
