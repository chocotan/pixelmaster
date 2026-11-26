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

varying vec2 v_texcoordSrc;

uniform int u_mode;  // 0=绘制线, 1=处理间距
uniform sampler2D s_texture;  // 源纹理（当前FBO）
uniform float u_canvasWidth;
uniform float u_canvasHeight;
uniform float u_spacingLeft;
uniform float u_spacingRight;
uniform float u_spacingTop;
uniform float u_spacingBottom;
uniform vec3 u_spacingColor;  // 间距区域颜色
// 图像网格边界（用于判断灰色覆盖范围）
uniform float u_gridLeft;
uniform float u_gridRight;
uniform float u_gridTop;
uniform float u_gridBottom;

void main()
{
    if (u_mode == 0) {
        // 模式0：绘制黑色线（原有功能）
        gl_FragColor = vec4(0.0, 0.0, 0.0, 1.0);
    } else {
        // 模式1：处理间距
        // 计算当前像素在画布中的位置
        vec2 canvasPos = v_texcoordSrc * vec2(u_canvasWidth, u_canvasHeight);

        // 判断是否在间距区域内
        bool inSpacingArea = false;
        if (canvasPos.x < u_spacingLeft) {
            inSpacingArea = true;  // 左间距
        } else if (canvasPos.x >= u_canvasWidth - u_spacingRight) {
            inSpacingArea = true;  // 右间距
        } else if (canvasPos.y >= u_canvasHeight - u_spacingBottom) {
            inSpacingArea = true;  // 下间距
        } else if (canvasPos.y < u_spacingTop) {
            inSpacingArea = true;  // 上间距
        }

        if (inSpacingArea) {
            // 判断是否在图像网格范围内
            bool inGridArea = (canvasPos.x >= u_gridLeft && canvasPos.x <= u_gridRight &&
                               canvasPos.y >= u_gridTop && canvasPos.y <= u_gridBottom);
            if (inGridArea) {
                // 在图像网格范围内的间距区域：使用传入的颜色（灰色）
                gl_FragColor = vec4(u_spacingColor, 1.0);
            } else {
                // 在图像网格范围外的间距区域：使用白色
                gl_FragColor = vec4(1.0, 1.0, 1.0, 1.0);
            }
        } else {
            // 非间距区域：采样原纹理
            gl_FragColor = texture2D(s_texture, v_texcoordSrc);
        }
    }
}
