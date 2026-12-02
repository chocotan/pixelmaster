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

varying vec2 v_texcoordOutOriginal;

// 0: 背景纹理（原图/调色后图像）
uniform sampler2D s_originalTexture;
// 1: 几何蒙版（tool mask FBO）
uniform sampler2D s_alphaMaskTexture;
// 2: Hover 蒙版
uniform sampler2D s_hoverMask;
uniform sampler2D s_warp;
// 3: 快速选择模式下，正在操作的那张蒙版，如果蒙版未被创建，该纹理会是0纹理
uniform sampler2D s_drawingMask;
uniform bool u_bDrawingMaskInvert;

uniform bool u_bUseHover;
uniform bool u_bUseWarp;

// 隐藏已确认 mask 的填充：仅影响 maskVal 的填充贡献，hover 预览不受影响（点修选区"仅蚂蚁线"用）
uniform bool u_bShowMask;

// 三种 0 表示 无effect下, 1 表示 effect下, 2 表示 快速选择模式, 3 表示 修改效果预览
uniform int u_nRenderKind;
uniform bool u_bIsAdd;
uniform bool u_bIsDraw;

void main() {
    vec2 uv = v_texcoordOutOriginal;

    vec4 bgColor = texture2D(s_originalTexture, uv);

    vec2 warpedUV = uv;
    if (u_bUseWarp) {
        warpedUV = uv + texture2D(s_warp, uv).xy;
    }

    float maskVal = 0.0;
    if (u_bShowMask) {
        maskVal = texture2D(s_alphaMaskTexture, warpedUV).r;
    }

    float hoverVal = 0.0;
    if (u_bUseHover) {
        hoverVal = texture2D(s_hoverMask, warpedUV).r;
    }

    vec4 EndColor = bgColor;
    if (u_nRenderKind == 0) {
        vec4 colorMask = vec4(1.0, 0.0, 0.0, 1.0);
        float colorAlpha = maskVal * 0.53;
        if (hoverVal > 0.0) {
            if (u_bIsAdd != u_bIsDraw) {
                float weightBlue = hoverVal;
                float weightRed = maskVal * (1.0 - hoverVal);
                float weight = hoverVal + weightRed;
                vec3 colorMix = vec3(1.0);
                if (weight > 0.001) {
                    colorMix = (vec3(0.0235, 0.4275, 0.8314) * weightBlue + vec3(1.0, 0.0, 0.0) * weightRed) / weight;
                }
                else {
                    colorMix = vec3(1.0, 0.0, 0.0);
                }
                colorMask = vec4(colorMix, 1.0);
                colorAlpha = mix(maskVal * 0.53, 0.45, hoverVal);
                EndColor = mix(bgColor, colorMask, colorAlpha);
            }
            else {
                if (maskVal > 0.0) {
                    colorAlpha = maskVal * 0.53 + hoverVal * 0.25;
                    colorAlpha = min(colorAlpha, 0.70);
                }
                else {
                    colorAlpha = hoverVal * 0.25;
                }
                EndColor = mix(bgColor, colorMask, colorAlpha);
            }
        }
        else {
            EndColor = mix(bgColor, colorMask, colorAlpha);
        }
    }
    else if (u_nRenderKind == 1) {
        vec4 colorMask = vec4(1.0, 0.0, 0.0, 1.0);
        float colorAlpha = 0.0;
        if (hoverVal > 0.0) {
            if (u_bIsAdd != u_bIsDraw) {
                colorMask = vec4(0.0235, 0.4275, 0.8314, 1.0);
                colorAlpha = hoverVal * 0.45;
                EndColor = mix(bgColor, colorMask, colorAlpha);
            }
            else {
                if (maskVal > 0.0) {
                    colorAlpha = mix(hoverVal * 0.25, hoverVal * 0.53, maskVal);
                }
                else {
                    colorAlpha = hoverVal * 0.25;
                }
                EndColor = mix(bgColor, colorMask, colorAlpha);
            }
        }
        else {
            EndColor = mix(bgColor, colorMask, colorAlpha);
        }
    }
    else if (u_nRenderKind == 2) {
        vec4 colorMask = vec4(1.0, 0.0, 0.0, 1.0);
        float colorAlpha = maskVal * 0.53;
        float drawingVal = texture2D(s_drawingMask, warpedUV).r;
        if (u_bDrawingMaskInvert) {
            drawingVal = 1.0 - drawingVal;
        }
        if (hoverVal > 0.0) {
            if (u_bIsDraw) {
                drawingVal = min(1.0, drawingVal + hoverVal);
            }
            else {
                drawingVal = max(0.0, drawingVal - hoverVal);
            }
        }
        if (u_bIsAdd) {
            colorAlpha = (maskVal + drawingVal) * 0.53;
            colorAlpha = min(0.53, colorAlpha);
        }
        else {
            colorAlpha = (maskVal - drawingVal) * 0.53;
            colorAlpha = max(0.0, colorAlpha);
        }
        EndColor = mix(bgColor, colorMask, colorAlpha);
    }
    else if (u_nRenderKind == 3) {
        vec4 colorMask = vec4(1.0, 0.0, 0.0, 1.0);
        float colorAlpha = u_bUseHover ? hoverVal * 0.53 : maskVal * 0.53;
        EndColor = mix(bgColor, colorMask, colorAlpha);
    }

    gl_FragColor = EndColor;
}
