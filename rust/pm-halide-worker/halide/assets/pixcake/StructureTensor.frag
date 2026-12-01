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

uniform sampler2D s_texture;
uniform vec2 u_texelSize;   // (1/W, 1/H)

/// @brief Sobel 计算梯度,组装 structure tensor (E, F, G) 编码到 RGBA8.
///
///   E = Ix²,         G = Iy²       (∈ [0,1])
///   F = Ix·Iy,                     (∈ [-1,1] → 存为 (F+1)*0.5)
///   A 通道存 1.0.
///
/// 灰度由 Rec.709 luma 转换。Sobel 输出已除以 4 让 |I.| ≤ 1.
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

void main()
{
    vec2 t = u_texelSize;

    float tl = luma(texture2D(s_texture, v_texcoordOut + vec2(-t.x, -t.y)).rgb);
    float tc = luma(texture2D(s_texture, v_texcoordOut + vec2( 0.0, -t.y)).rgb);
    float tr = luma(texture2D(s_texture, v_texcoordOut + vec2( t.x, -t.y)).rgb);
    float ml = luma(texture2D(s_texture, v_texcoordOut + vec2(-t.x,  0.0)).rgb);
    float mr = luma(texture2D(s_texture, v_texcoordOut + vec2( t.x,  0.0)).rgb);
    float bl = luma(texture2D(s_texture, v_texcoordOut + vec2(-t.x,  t.y)).rgb);
    float bc = luma(texture2D(s_texture, v_texcoordOut + vec2( 0.0,  t.y)).rgb);
    float br = luma(texture2D(s_texture, v_texcoordOut + vec2( t.x,  t.y)).rgb);

    // Sobel /4 后 |I.| ≤ 1
    float Ix = (tr + 2.0 * mr + br - tl - 2.0 * ml - bl) * 0.25;
    float Iy = (bl + 2.0 * bc + br - tl - 2.0 * tc - tr) * 0.25;

    float E = Ix * Ix;          // [0,1]
    float G = Iy * Iy;          // [0,1]
    float F = Ix * Iy;          // [-1,1]
    float Fenc = F * 0.5 + 0.5; // [0,1]

    gl_FragColor = vec4(E, Fenc, G, 1.0);
}
