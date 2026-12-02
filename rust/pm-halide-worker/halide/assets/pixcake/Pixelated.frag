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
uniform float u_blocksize;
void main()
{
    vec3 color = texture2D(s_texture, v_texcoord).rgb;

// 颜色量化
//    color = floor(color * 8.0) / 8.0;

// 分块取样
    vec2 blockUV = (floor(v_texcoord * u_blocksize)+0.5) /u_blocksize;
    vec4 block_rgba = texture2D(s_texture, blockUV);
    color = block_rgba.rgb;

// 加点噪声
//    color += (fract(sin(dot(v_texcoord * 1000.0, vec2(12.9898,78.233))) * 43758.5453) - 0.5) * 0.05;

    /// 保留量化后块的 alpha，让透明区域同步被像素化
    gl_FragColor = vec4(color, block_rgba.a);
}