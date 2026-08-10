import type { RenderParams } from "../types";

export const HSL_SECTORS = [
  { key: 0, name: "红色", color: "#e05c5c", hue: 0 },
  { key: 1, name: "橙色", color: "#e0a44b", hue: 30 },
  { key: 2, name: "黄色", color: "#d9d24b", hue: 60 },
  { key: 3, name: "绿色", color: "#4caf7d", hue: 120 },
  { key: 4, name: "浅绿色", color: "#4bc3d9", hue: 180 },
  { key: 5, name: "蓝色", color: "#5c8de0", hue: 240 },
  { key: 6, name: "紫色", color: "#9b7bff", hue: 275 },
  { key: 7, name: "洋红色", color: "#d95cb8", hue: 320 },
] as const;

export interface SliderDef {
  key: keyof RenderParams;
  label: string;
  min: number;
  max: number;
  step: number;
}

export interface PanelDef {
  id: string;
  title: string;
  sliders: SliderDef[];
}

export const PANELS: PanelDef[] = [
  {
    id: "tone",
    title: "影调",
    sliders: [
      { key: "exposure", label: "曝光", min: -5, max: 5, step: 0.01 },
      { key: "contrast", label: "对比度", min: -100, max: 100, step: 1 },
      { key: "brightness", label: "亮度", min: -100, max: 100, step: 1 },
      { key: "highlights", label: "高光", min: -100, max: 100, step: 1 },
      { key: "shadows", label: "阴影", min: -100, max: 100, step: 1 },
      { key: "whites", label: "白色", min: -100, max: 100, step: 1 },
      { key: "blacks", label: "黑色", min: -100, max: 100, step: 1 },
      { key: "texture", label: "纹理", min: -100, max: 100, step: 1 },
      { key: "clarity", label: "清晰度", min: -100, max: 100, step: 1 },
      { key: "dehaze", label: "祛雾", min: -100, max: 100, step: 1 },
      { key: "vibrance", label: "鲜艳度", min: -100, max: 100, step: 1 },
      { key: "saturation", label: "饱和度", min: -100, max: 100, step: 1 },
    ],
  },
  {
    id: "detail",
    title: "细节",
    sliders: [
      { key: "sharpen", label: "锐化", min: 0, max: 150, step: 1 },
      { key: "sharpenRadius", label: "半径", min: 0.5, max: 3, step: 0.1 },
      { key: "sharpenDetail", label: "细节", min: 0, max: 100, step: 1 },
      { key: "noiseReduction", label: "噪点消除", min: 0, max: 100, step: 1 },
      { key: "colorNoise", label: "减少杂色", min: 0, max: 100, step: 1 },
    ],
  },
  {
    id: "grain",
    title: "颗粒",
    sliders: [
      { key: "grainAmount", label: "数量", min: 0, max: 100, step: 1 },
      { key: "grainSize", label: "大小", min: 0.2, max: 4, step: 0.1 },
    ],
  },
  {
    id: "lens",
    title: "镜头调整",
    sliders: [
      { key: "vignette", label: "暗角", min: -100, max: 100, step: 1 },
      { key: "vignetteMid", label: "暗角中点", min: 0, max: 100, step: 1 },
      { key: "distortion", label: "畸变", min: -100, max: 100, step: 1 },
      { key: "chromaticAberration", label: "色差", min: -100, max: 100, step: 1 },
    ],
  },
  {
    id: "transform",
    title: "透视矫正",
    sliders: [
      { key: "keystoneV", label: "垂直", min: -100, max: 100, step: 1 },
      { key: "keystoneH", label: "水平", min: -100, max: 100, step: 1 },
      { key: "rotate", label: "旋转", min: -45, max: 45, step: 0.1 },
      { key: "zoom", label: "缩放", min: 1, max: 4, step: 0.01 },
    ],
  },
];
