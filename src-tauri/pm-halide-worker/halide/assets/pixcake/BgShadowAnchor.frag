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
uniform vec2 center;  // 圆心坐标
uniform float radius; // 圆的半径
uniform float height;
uniform float width;

void main() {
    // 获取当前片段的坐标
    vec2 pos = gl_FragCoord.xy;
    float aspect = width / height;
    pos.x = pos.x / width;
    pos.y = pos.y / height;
    pos.y = pos.y / aspect;
    vec2 oriCenter = center;
    oriCenter.y = oriCenter.y / aspect;
    vec2 d = abs(pos - oriCenter) - radius * 0.5;
//    center.y = center.y / aspect;
    // 计算当前片段与圆心的距离
//    float dist = length(pos - center);
    float dist = max(d.x, d.y);
    // 判断是否在圆内
    if (dist <= 0.0) {
        gl_FragColor = vec4(1.0, 0.0, 0.0, 0.5); // 如果在圆内，显示红色
    } else {
        discard;  // 如果不在圆内，丢弃该片段
    }
}