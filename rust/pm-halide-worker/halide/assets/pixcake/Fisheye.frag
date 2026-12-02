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
uniform float R;
uniform float value;
uniform float p;
uniform float distortion;
uniform float circleSize;
uniform int texW;
uniform int texH;
#define PI 3.1415926

void main() {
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
    vec2 uv2 = uv1;
    vec2 center = vec2(0.5);
    if(distance(uv1, center) <= R * (1. - p / 2.)) {
        uv1 -= center;

        float fishEyeRate = value * p ;
        float n = R * (1. - p / 2.);
        float radius = length(uv1) ;
        float power = PI / n * fishEyeRate / 10.;

        uv1 = normalize(uv1) * tan(radius * power) * n / tan(n * power);

        uv1 += center;
        if (fishEyeRate <= 0.001)

            uv1 = v_texcoord;
    }
    float l = length(uv2 - .5);
    uv1 = mix(uv2, uv1, pow(smoothstep(0., 1., l / .5), distortion));
    uv1=(uv1-0.5)*circleSize+0.5;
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
    vec4 cutColor = texture2D(s_texture, uv1);

    vec4 inputColor = texture2D(s_texture, v_texcoord);
    gl_FragColor = inputColor;
    gl_FragColor.a = inputColor.a;
    if(value * p > 0.0001){
        gl_FragColor = cutColor;
        gl_FragColor.a = cutColor.a;
        // 重映射坐标越界时采到 CLAMP_TO_EDGE 的不透明边缘像素，显式置透明
        if (uv1.x < 0.0 || uv1.x > 1.0 || uv1.y < 0.0 || uv1.y > 1.0) {
            gl_FragColor.a = 0.0;
        }
    }

    l = length(uv2 - .5);
    float edge = 1. * (1. - p / 2.);
    float dispersion = 0.0;
    vec3 k1 = vec3(pow(max(edge - l, 0.), .2), pow(max(edge - dispersion - l, 0.), .2), pow(max(edge - dispersion * 2. - l, 0.), .2)) * 1.2;
    vec3 k2 = vec3(1.);
    // 抗锯齿：圆圈亮区与黑色外圈的交界原本是零宽硬切（dispersion=0 时 smoothstep 退化为阶跃），
    // 低分辨率下锯齿明显。把约 1.5 个输出像素换算到 l 空间作为羽化半宽：
    // l 空间相对屏幕做过 (uv-0.5)/circleSize 缩放，故像素尺寸需再除以 circleSize；
    // 分辨率越低 aa 越大、过渡带越宽，始终保持约 3 像素的平滑过渡。
    // 注意：texW/texH 是 int，GLSL ES 1.00 的 min 不支持整数，须各自转 float 后再 min
    float aa = clamp(1.5 / (circleSize * min(float(texW), float(texH))), 0.0, 0.05);
    gl_FragColor.rgb *= mix(k2, k1, smoothstep(edge - aa - 4. * dispersion, edge + aa + 1. * dispersion, l));
}
