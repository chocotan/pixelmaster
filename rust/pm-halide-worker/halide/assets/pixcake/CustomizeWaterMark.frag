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
varying vec2 v_texcoordOrg;

uniform float maskAlpha;
uniform sampler2D s_waterMaskTexture;
uniform sampler2D s_originalTexture;
uniform int backgroundHasAlpha;

void main()
{ 
    vec4 waterColor = texture2D(s_waterMaskTexture, v_texcoord);
    if(backgroundHasAlpha == 0 ){
         gl_FragColor = vec4(waterColor.rgb * maskAlpha,waterColor.a * maskAlpha);
    }else{
        vec4 orgColor = texture2D(s_originalTexture, v_texcoordOrg);
        waterColor *= maskAlpha;
         // premultiplied the bottom layer:
        orgColor.rgb *= orgColor.a;
        // add up the value:
        vec3 finalRGB = waterColor.rgb + orgColor.rgb * (1.0 - waterColor.a);
        // calculate premultiplied alpha:
        float finalAlpha = waterColor.a + orgColor.a * (1.0 - waterColor.a);

        float denominatorAlpha = max(finalAlpha, 0.0001);
        gl_FragColor = vec4(finalRGB, denominatorAlpha);
    }
}

