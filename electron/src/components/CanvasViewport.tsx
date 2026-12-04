import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Droplet,
  Eraser,
  Eye,
  FolderOpen,
  ImagePlus,
  Maximize2,
  MoreHorizontal,
  Plus,
  Sparkles,
  Square,
  Trash2,
  X,
} from 'lucide-react';
import type {
  AiCreativeRuntimeState,
  CanvasToolMode,
  CropSettings,
  InspectorTab,
  PresetItem,
  RegionFrame,
  RenderFrame,
} from '../types/editor';
import type { TuringUiState } from '../state/turingUiState';
import type { CustomMaskGeometry, CustomMaskUiState } from '../state/customMasks';
import {
  constrainCrop,
  displayStraightenDeg,
  dragCropInDisplaySpace,
  sourceRectToDisplayRect,
  type CropDragHandle,
} from '../state/cropMath';
import { ResetSlider, TuringSwitch } from './ResetSlider';

export interface LiveGpuColorDelta {
  baseExposure: number;
  liveExposure: number;
  brightness: number;
  baseContrast: number;
  liveContrast: number;
  highlights: number;
  shadows: number;
  whites: number;
  blacks: number;
  wbGains: [number, number, number];
  baseVibrance: number;
  liveVibrance: number;
  baseSaturation: number;
  liveSaturation: number;
  vignette: number;
}

export interface LiveGpuWarpGrid {
  width: number;
  height: number;
  data: Float32Array;
}

export interface LiveGpuBlend {
  frame0: { width: number; height: number; rgba: Uint8Array };
  frame100: { width: number; height: number; rgba: Uint8Array };
  t: number;
}

export interface LiveGpuPreview {
  colorDelta?: LiveGpuColorDelta | null;
  warpGrid?: LiveGpuWarpGrid | null;
  blend?: LiveGpuBlend | null;
}

interface CanvasViewportProps {
  afterFrame: RenderFrame | null;
  beforeFrame: RenderFrame | null;
  regionTiles: RegionFrame[];
  beforeRegionFrame: RegionFrame | null;
  overlayFrame: { width: number; height: number; rgba: Uint8Array } | null;
  liveGpuPreview?: LiveGpuPreview | null;
  compareMode: 'none' | 'before' | 'split';
  activeTab: InspectorTab;
  canvasTool: CanvasToolMode;
  pointPicking: boolean;
  localModeActive: boolean;
  customMaskUi: CustomMaskUiState;
  crop: CropSettings;
  zoom: number;
  pan: { x: number; y: number };
  rendering: boolean;
  photoLoading?: boolean;
  loadingThumbUrl?: string | null;
  regionLoading?: boolean;
  regionHighResReady?: boolean;
  photoExtent?: { width: number; height: number } | null;
  presets: PresetItem[];
  turingUi: TuringUiState;
  onUpdateTuringUi: (patch: Partial<TuringUiState>) => void;
  onCanvasToolChange: (tool: CanvasToolMode) => void;
  onCycleCompare: (mode: 'none' | 'before' | 'split') => void;
  onZoomChange: (nextZoom: number) => void;
  onZoomFit: () => void;
  onPanChange: (nextPan: { x: number; y: number }) => void;
  onViewportSize?: (size: { width: number; height: number }) => void;
  sourceDimensions?: { width: number; height: number } | null;
  onCropChange: (nextCrop: CropSettings, commit: boolean) => void;
  onOpenAiCreativeTab?: () => void;
  aiCreativeState?: AiCreativeRuntimeState;
  onAiObjectPoint?: (nx: number, ny: number, positive: boolean) => void;
  onAiObjectBox?: (box: [number, number, number, number]) => void;
  onAiPasserbyToggle?: (id: number) => void;
  onRemoveClick: (nx: number, ny: number) => void;
  liquifyStatus?: { active: boolean; hasFreeze: boolean; canUndo: boolean; canRedo: boolean };
  repairStatus?: { active: boolean; count: number; canUndo: boolean; canRedo: boolean };
  onLiquifyStrokeBegin?: () => void;
  onLiquifyDabs?: (
    dabs: Array<{
      mode: 'push' | 'pushLeft' | 'reconstruct' | 'twirl' | 'pucker' | 'bloat' | 'freeze' | 'thaw';
      x: number;
      y: number;
      dx: number;
      dy: number;
      radius: number;
      pressure: number;
      rate: number;
      direction: number;
      pinEdges: boolean;
    }>,
    interactive: boolean,
  ) => void;
  onLiquifyAction?: (action: 'undo' | 'redo' | 'reset' | 'cancel' | 'commit' | 'pinEdges', pinEdges?: boolean) => void;
  onRepairStroke?: (stroke: {
    mode: 'spot' | 'patch' | 'stamp';
    blendMode: 'normal' | 'multiply' | 'screen' | 'darken' | 'lighten';
    points: Array<[number, number]>;
    radius: number;
    feather: number;
    opacity: number;
    sourceOffset?: [number, number];
  }) => void;
  onRepairAction?: (action: 'undo' | 'redo' | 'clear') => void;
  onPointColorPick: (nx: number, ny: number) => void;
  onCommitMaskGeometry: (geometry: CustomMaskGeometry) => void;
  onMaskColorPick: (nx: number, ny: number) => void;
  onApplyPreset: (presetPath: string) => void;
  onSavePreset: (name: string) => void;
  onDeletePreset: (presetPath: string) => void;
  onAddPhotos: () => void;
  onAddFolder: () => void;
}

const VERT_SRC = `#version 300 es
precision highp float;
const vec2 POS[4] = vec2[4](
  vec2(-1.0, -1.0),
  vec2( 1.0, -1.0),
  vec2(-1.0,  1.0),
  vec2( 1.0,  1.0)
);
out vec2 v_uv;
void main() {
  vec2 p = POS[gl_VertexID];
  gl_Position = vec4(p, 0.0, 1.0);
  v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
}
`;

const FRAG_SRC = `#version 300 es
precision highp float;
in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_after;
uniform sampler2D u_before;
uniform sampler2D u_region;
uniform sampler2D u_beforeRegion;
uniform sampler2D u_overlay;
uniform sampler2D u_warpGrid;
uniform sampler2D u_blend0;
uniform sampler2D u_blend100;

uniform vec2 u_viewportCss;
uniform vec4 u_imgRectCss; // (left, top, width, height) in CSS px
uniform int u_compareMode; // 0=none, 1=before, 2=split
uniform float u_splitPos;
uniform int u_hasBefore;
uniform int u_hasRegion;
uniform vec4 u_regionRect;
uniform int u_hasBeforeRegion;
uniform vec4 u_beforeRegionRect;
uniform int u_hasOverlay;

uniform int u_hasWarp;
uniform ivec2 u_warpSize;
uniform int u_hasBlend;
uniform float u_blendT;
uniform int u_hasColorDelta;
uniform vec4 u_cd0; // baseExposure, liveExposure, highlights, shadows
uniform vec4 u_cd1; // whites, blacks, vignette, brightnessDelta
uniform vec4 u_expCon; // baseContrast, liveContrast, 0, 0
uniform vec3 u_wbGains; // relative linear-RGB WB gains
uniform vec4 u_vibSat; // baseVibrance, liveVibrance, baseSaturation, liveSaturation

vec2 sampleWarp(vec2 uv) {
  vec2 p = clamp(uv, 0.0, 1.0) * vec2(u_warpSize) - 0.5;
  ivec2 i0 = clamp(ivec2(floor(p)), ivec2(0), u_warpSize - 1);
  ivec2 i1 = min(i0 + 1, u_warpSize - 1);
  vec2 f = clamp(p - vec2(i0), 0.0, 1.0);
  vec2 d00 = texelFetch(u_warpGrid, i0, 0).rg;
  vec2 d10 = texelFetch(u_warpGrid, ivec2(i1.x, i0.y), 0).rg;
  vec2 d01 = texelFetch(u_warpGrid, ivec2(i0.x, i1.y), 0).rg;
  vec2 d11 = texelFetch(u_warpGrid, i1, 0).rg;
  return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

vec3 srgbToLin(vec3 c) {
  return mix(c / 12.92, pow(max((c + 0.055) / 1.055, vec3(0.0)), vec3(2.4)), step(vec3(0.04045), c));
}

vec3 linToSrgb(vec3 c) {
  vec3 cl = clamp(c, 0.0, 1.0);
  return mix(cl * 12.92, 1.055 * pow(max(cl, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), cl));
}

float cbrtSigned(float v) {
  return (v < 0.0 ? -1.0 : 1.0) * pow(abs(v), 1.0 / 3.0);
}

// Exact mirror of Halide composition.h::lightcraft_lab & lightcraft_rgb (OkLab).
vec3 lightcraftLab(vec3 rgb) {
  float l = cbrtSigned(0.4121764600 * rgb.r + 0.5362739563 * rgb.g + 0.05144037306 * rgb.b);
  float m = cbrtSigned(0.2119092047 * rgb.r + 0.6807178855 * rgb.g + 0.1073998436 * rgb.b);
  float s = cbrtSigned(0.08834481239 * rgb.r + 0.2818539739 * rgb.g + 0.6302809119 * rgb.b);
  return vec3(
    0.2104542553 * l + 0.7936177850 * m - 0.004072046839 * s,
    1.977998495 * l - 2.428592205 * m + 0.4505937099 * s,
    0.02590403706 * l + 0.7827717662 * m - 0.8086757660 * s
  );
}

vec3 lightcraftRgb(vec3 lab) {
  float x = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
  float y = lab.x - 0.1055613458 * lab.y - 0.06385417283 * lab.z;
  float z = lab.x - 0.08948418498 * lab.y - 1.291485548 * lab.z;
  x = x * x * x;
  y = y * y * y;
  z = z * z * z;
  return vec3(
    4.077186584 * x - 3.307622433 * y + 0.2308591902 * z,
    -1.268576503 * x + 2.609687090 * y - 0.3411557376 * z,
    -0.004196542781 * x - 0.7033996582 * y + 1.706796050 * z
  );
}

float wrapPi(float angle) {
  const float PI = 3.141592653589793;
  return angle - floor((angle + PI) / (2.0 * PI)) * (2.0 * PI);
}

// Exact mirror of Halide composition.h::lightcraft_finish_lch vibrance factor.
float vibranceGain(float chroma, float hue, float vNorm) {
  float low = 1.0 - clamp(chroma / 0.22, 0.0, 1.0);
  float skinDist = wrapPi(hue - 0.7826611996) / 0.35;
  float skin = vNorm > 0.0 ? (1.0 - 0.6 * exp(-skinDist * skinDist)) : 1.0;
  return max(1.0 + vNorm * low * low * skin * 1.2, 0.0);
}

// Analytic Tuling/ACR3 ProPhoto ei <-> ek curves (matches PixCake 65536 LUT to MAE 0.004)
float acr3InvScalar(float v) {
  float x = clamp(v, 1e-5, 0.99999);
  float a = 1.0 - pow(1.0 - x, 0.69140625);
  float b = pow(x, 3.14453125);
  return a * b + 0.3828125 * pow(x, 0.8125) * (1.0 - b);
}

float acr3FwdScalar(float v) {
  float x = clamp(v, 1e-5, 0.99999);
  float t = pow(x, 0.562493);
  float u = fract(t * 8.0);
  float u2 = u * u;
  if (t < 0.125) return clamp(-0.00462 * u + 0.03861 * u2, 0.0, 1.0);
  if (t < 0.250) return clamp(0.03400 + 0.07261 * u + 0.05042 * u2, 0.0, 1.0);
  if (t < 0.375) return clamp(0.15703 + 0.17345 * u + 0.03869 * u2, 0.0, 1.0);
  if (t < 0.500) return clamp(0.36917 + 0.25083 * u - 0.02869 * u2, 0.0, 1.0);
  if (t < 0.625) return clamp(0.59131 + 0.19345 * u - 0.03180 * u2, 0.0, 1.0);
  if (t < 0.750) return clamp(0.75296 + 0.12985 * u - 0.01815 * u2, 0.0, 1.0);
  if (t < 0.875) return clamp(0.86466 + 0.09355 * u - 0.01147 * u2, 0.0, 1.0);
  return clamp(0.94673 + 0.07061 * u - 0.01776 * u2, 0.0, 1.0);
}

vec3 huePreserveAcr3Inv(vec3 pp) {
  vec3 c = clamp(pp, 0.0, 1.0);
  float mn = min(c.r, min(c.g, c.b));
  float mx = max(c.r, max(c.g, c.b));
  float mn1 = acr3InvScalar(mn);
  float mx1 = acr3InvScalar(mx);
  float span = mx - mn;
  return span > 1e-6 ? clamp(mn1 + (c - mn) * ((mx1 - mn1) / span), 0.0, 1.0) : vec3(mx1);
}

vec3 huePreserveAcr3Fwd(vec3 ei) {
  vec3 c = clamp(ei, 0.0, 1.0);
  float mn = min(c.r, min(c.g, c.b));
  float mx = max(c.r, max(c.g, c.b));
  float mn1 = acr3FwdScalar(mn);
  float mx1 = acr3FwdScalar(mx);
  float span = mx - mn;
  return span > 1e-6 ? clamp(mn1 + (c - mn) * ((mx1 - mn1) / span), 0.0, 1.0) : vec3(mx1);
}

vec3 linSrgbToEiProPhoto(vec3 lin) {
  vec3 c = clamp(lin, 0.0, 1.0);
  vec3 pp = vec3(
    c.r * 0.52925831 + c.g * 0.33015621 + c.b * 0.14058548,
    c.r * 0.09838641 + c.g * 0.87345207 + c.b * 0.02816153,
    c.r * 0.01686460 + c.g * 0.11764175 + c.b * 0.86549366
  );
  return huePreserveAcr3Inv(pp);
}

vec3 eiProPhotoToLinSrgb(vec3 ei) {
  vec3 pp = huePreserveAcr3Fwd(ei);
  return max(vec3(
     pp.r * 2.03448720 - pp.g * 0.72769541 - pp.b * 0.30679179,
    -pp.r * 0.22889137 + pp.g * 1.23179183 - pp.b * 0.00290047,
    -pp.r * 0.00853112 - pp.g * 0.15325110 + pp.b * 1.16178221
  ), vec3(0.0));
}

float pixcakeHermite2EvPass(float x, float segEv) {
  float xc = clamp(x, 0.0, 1.0);
  float ev = clamp(segEv, 0.0, 2.0);
  if (ev <= 1e-5) return xc;
  float g = pow(1.37035096, ev);
  float xk = 0.5 / max(g, 1.0);
  float dx = max(1.0 - xk, 1e-4);
  float sEnd = max(0.10, 1.0 / (1.0 + 12.0 * (g - 1.0)));
  float u = pow(xc, 0.45454544);
  float yg;
  if (u <= xk) {
    yg = g * u;
  } else {
    float t = clamp((u - xk) / dx, 0.0, 1.0);
    float omt = 1.0 - t;
    yg = omt * omt * (0.5 * (1.0 + 2.0 * t) + g * dx * t) +
         t * t * ((3.0 - 2.0 * t) - sEnd * dx * omt);
  }
  return pow(clamp(yg, 0.0, 1.0), 2.2);
}

float pixcakeExposureScalar(float x, float ev) {
  float xc = clamp(x, 0.0, 1.0);
  float cev = clamp(ev, -5.0, 5.0);
  if (abs(cev) <= 1e-5) return xc;
  if (cev > 0.0) {
    float p1 = pixcakeHermite2EvPass(xc, clamp(cev, 0.0, 2.0));
    float s2 = clamp(cev - 2.0, 0.0, 2.0);
    float p2 = s2 > 1e-5 ? pixcakeHermite2EvPass(p1, s2) : p1;
    float s3 = clamp(cev - 4.0, 0.0, 2.0);
    return s3 > 1e-5 ? pixcakeHermite2EvPass(p2, s3) : p2;
  }
  float absNeg = -cev;
  float invSeg = min(absNeg, 1.0);
  float linSeg = max(absNeg - 1.0, 0.0);
  float gInv = pow(1.37035096, invSeg);
  float y = clamp(xc / max(pow(gInv, 2.2), 1.0), 0.0, 1.0);
  for (int it = 0; it < 4; it++) {
    float fy = pixcakeHermite2EvPass(y, invSeg);
    float yHi = min(y + 1e-4, 1.0);
    float fyHi = pixcakeHermite2EvPass(yHi, invSeg);
    float df = max((fyHi - fy) / max(yHi - y, 1e-6), 0.05);
    y = clamp(y - (fy - xc) / df, 0.0, 1.0);
  }
  return y * pow(2.0, -linSeg);
}

float pixcakeWhitesScalar(float x, float whites) {
  float w = clamp(whites / 100.0, -1.0, 1.0);
  if (abs(w) <= 1e-5) return x;
  float xc = clamp(x, 0.0, 1.0);
  if (w < 0.0) {
    float p = pow(1.7320508, -2.0 * w);
    return xc + (pow(max(xc, 1e-7), p) - xc) * xc;
  }
  return clamp(xc * (1.0 + 1.25 * w * pow(max(xc, 1e-7), 0.80)), 0.0, 1.0);
}

float pixcakeBlacksScalar(float x, float blacks) {
  float bk = clamp(blacks / 100.0, -1.0, 1.0);
  if (abs(bk) <= 1e-5) return x;
  float xc = clamp(x, 0.0, 1.0);
  if (bk > 0.0) {
    float bp = min(3.0, 4.0 - 2.0 * bk);
    float p = pow(2.0, -bp);
    float q = pow(2.0, -(4.0 * bk + bp));
    float r = ((xc + p) / (1.0 + p)) / max((xc + q) / (1.0 + q), 1e-6) * xc;
    return clamp(r + (xc - r) * xc, 0.0, 1.0);
  }
  float bn = -bk;
  float tNeg = 0.04 * bn;
  float mNeg = min(tNeg, 0.05);
  float sNeg = max(1.0 - tNeg, 1e-4);
  float kNeg = 1.0 / (4.0 * max(mNeg, 0.0004) * sNeg);
  float pivot = 2.0 * mNeg;
  return clamp(xc >= pivot ? max((xc - tNeg) / sNeg, 0.0) : kNeg * xc * xc, 0.0, 1.0);
}

float pixcakeContrastScalar(float x, float contrast) {
  float c = clamp(contrast / 100.0, -1.0, 1.0);
  if (abs(c) <= 1e-5 || x > 1.0) return x;
  const float kGammaMid = 0.40421566;
  const float kInvGammaMid = 2.4739269;
  float u = pow(clamp(x, 0.0, 1.0), kGammaMid);
  float uOut;
  if (c > 0.0) {
    float k = 0.095 * c;
    if (u <= 0.5) {
      float d = 4.0 * (u - 0.25);
      uOut = u + k * (d * d - 1.0);
    } else {
      float d = 4.0 * (u - 0.75);
      uOut = u + k * (1.0 - d * d);
    }
  } else {
    float a = exp(c);
    if (u <= 0.5) {
      uOut = (u * 0.5) / max(0.5 * a - (a - 1.0) * u, 1e-5);
    } else {
      uOut = 0.5 + (0.5 * a * (u - 0.5)) / max((a - 1.0) * (u - 0.5) + 0.5, 1e-5);
    }
  }
  return pow(clamp(uOut, 0.0, 1.0), kInvGammaMid);
}

float pixcakeInvContrastScalar(float y, float contrast) {
  float c = clamp(contrast / 100.0, -1.0, 1.0);
  if (abs(c) <= 1e-5 || y > 1.0) return y;
  float lo = 0.0;
  float hi = 1.0;
  for (int i = 0; i < 8; i++) {
    float mid = 0.5 * (lo + hi);
    if (pixcakeContrastScalar(mid, contrast) < y) lo = mid; else hi = mid;
  }
  return 0.5 * (lo + hi);
}

vec3 huePreserveExposure(vec3 lin, float baseEv, float liveEv) {
  vec3 ei = linSrgbToEiProPhoto(lin);
  float mx = max(ei.r, max(ei.g, ei.b));
  float mn = min(ei.r, min(ei.g, ei.b));
  float mx0 = abs(baseEv) > 1e-4 ? pixcakeExposureScalar(mx, -baseEv) : mx;
  float mn0 = abs(baseEv) > 1e-4 ? pixcakeExposureScalar(mn, -baseEv) : mn;
  float mx1 = abs(liveEv) > 1e-4 ? pixcakeExposureScalar(mx0, liveEv) : mx0;
  float mn1 = abs(liveEv) > 1e-4 ? pixcakeExposureScalar(mn0, liveEv) : mn0;
  float span = mx - mn;
  vec3 outEi = span > 1e-6 ? clamp(mn1 + (ei - mn) * ((mx1 - mn1) / span), 0.0, 1.0) : vec3(mx1);
  return eiProPhotoToLinSrgb(outEi);
}

vec3 applyLiveColorDelta(vec3 srgb, vec2 uv) {
  vec3 lin = srgbToLin(clamp(srgb, 0.0, 1.0));
  // 1. Exact PixCake Exposure (C1 Hermite in gamma-2.2 + exact inverse)
  if (abs(u_cd0.y - u_cd0.x) > 1e-4) {
    lin = huePreserveExposure(lin, u_cd0.x, u_cd0.y);
  }
  // 2. Exact linear-RGB white balance gains (matches pm_engine::halide_params::wb_linear_gains)
  lin *= u_wbGains;
  // 3. Exact PixCake Highlights & Shadows in log-luminance
  if (abs(u_cd0.z) > 1e-4 || abs(u_cd0.w) > 1e-4) {
    float h = clamp(u_cd0.z / 100.0, -1.0, 1.0);
    float s = clamp(u_cd0.w / 100.0, -1.0, 1.0);
    float luma = dot(lin, vec3(0.30, 0.59, 0.11));
    const float kEps = 1.0 / 4096.0;
    const float kLn2 = 0.69314718056;
    float logL = log(max(luma, 0.0) + kEps);
    float lowA = -4.5 * kLn2;
    float medA = -2.4739 * kLn2;
    float highA = -0.35 * kLn2;
    float u = logL <= medA
      ? 0.5 * clamp((logL - lowA) / max(medA - lowA, 1e-4), 0.0, 1.0)
      : 0.5 + 0.5 * clamp((logL - medA) / max(highA - medA, 1e-4), 0.0, 1.0);
    float u2 = u * u;
    float u4 = u2 * u2;
    float u8 = u4 * u4;
    float iu = 1.0 - u;
    float iu2 = iu * iu;
    float iu3 = iu * iu2;
    float iu4 = iu2 * iu2;
    float iu8 = iu4 * iu4;
    float wHi = h < 0.0 ? u2 * (1.0 - 0.35 * u8) : u2;
    float wSh = s > 0.0 ? iu3 * (0.5 + 0.5 * (1.0 - iu8)) : iu3;
    float delta = h * 0.95 * wHi + s * 1.35 * wSh;
    if (delta > 0.0 && logL > -1.35 * delta) {
      float t = clamp((logL + 1.35 * delta) / max(1.35 * delta, 1e-5), 0.0, 1.0);
      delta *= (1.0 - t * t);
    } else if (delta < 0.0 && logL < -12.0 - 1.35 * delta) {
      float t = clamp((-12.0 - 1.35 * delta - logL) / max(-1.35 * delta, 1e-5), 0.0, 1.0);
      delta *= (1.0 - t * t);
    }
    float mappedL = max(exp(logL + delta) - kEps, 0.0);
    lin = luma > 1.0 / 65536.0 ? lin * (mappedL / luma) : vec3(mappedL);
  }
  // 4. Exact PixCake/Tuling Whites -> Blacks -> Contrast in ProPhoto ei space
  bool wbcActive = abs(u_cd1.x) > 1e-4 || abs(u_cd1.y) > 1e-4 || abs(u_expCon.y - u_expCon.x) > 1e-4;
  if (wbcActive) {
    vec3 ei = linSrgbToEiProPhoto(lin);
    if (abs(u_cd1.x) > 1e-4) {
      float lW = ei.r * 0.25 + ei.g * 0.50 + ei.b * 0.25;
      if (lW > 1e-6) {
        ei = clamp(ei * (pixcakeWhitesScalar(lW, u_cd1.x) / lW), 0.0, 1.0);
      }
    }
    if (abs(u_cd1.y) > 1e-4 || abs(u_expCon.y - u_expCon.x) > 1e-4) {
      float mx = max(ei.r, max(ei.g, ei.b));
      float mn = min(ei.r, min(ei.g, ei.b));
      float mx1 = pixcakeBlacksScalar(mx, u_cd1.y);
      float mn1 = pixcakeBlacksScalar(mn, u_cd1.y);
      if (abs(u_expCon.y - u_expCon.x) > 1e-4) {
        mx1 = pixcakeContrastScalar(pixcakeInvContrastScalar(mx1, u_expCon.x), u_expCon.y);
        mn1 = pixcakeContrastScalar(pixcakeInvContrastScalar(mn1, u_expCon.x), u_expCon.y);
      }
      float span = mx - mn;
      ei = span > 1e-6 ? clamp(mn1 + (ei - mn) * ((mx1 - mn1) / span), 0.0, 1.0) : vec3(mx1);
    }
    lin = eiProPhotoToLinSrgb(ei);
  }
  // 5. Exact PixCake Brightness (sRGB Möbius group composition + 0.75/0.25 HSV saturation)
  vec3 tone = linToSrgb(lin);
  bool brightnessChanged = false;
  if (abs(u_cd1.w) > 1e-4) {
    float k = exp(clamp(u_cd1.w / 100.0, -2.0, 2.0) * 1.8);
    float km1 = k - 1.0;
    vec3 c1 = (k * tone) / max(km1 * tone + 1.0, vec3(1e-5));
    float mx0 = max(tone.r, max(tone.g, tone.b));
    float mn0 = min(tone.r, min(tone.g, tone.b));
    float mx1 = max(c1.r, max(c1.g, c1.b));
    float mn1 = min(c1.r, min(c1.g, c1.b));
    float sat0 = 1.0 - mn0 / (mx0 + 1e-6);
    float sat1 = 1.0 - mn1 / (mx1 + 1e-6);
    float satOut = 0.75 * sat1 + 0.25 * sat0;
    float span0 = mx0 - mn0;
    tone = span0 > 1e-6
      ? clamp(mx1 * (1.0 - satOut * (mx0 - tone) / span0), 0.0, 1.0)
      : vec3(mx1);
    brightnessChanged = true;
  }
  // 6. Exact Halide OkLCh Vibrance & Saturation (zero snap-back on mouse release!)
  bool vibSatActive =
    abs(u_vibSat.y - u_vibSat.x) > 1e-4 || abs(u_vibSat.w - u_vibSat.z) > 1e-4;
  if (vibSatActive) {
    vec3 linForLab = brightnessChanged ? srgbToLin(tone) : clamp(lin, 0.0, 1.0);
    vec3 lab = lightcraftLab(linForLab);
    float chroma = length(lab.yz);
    if (chroma > 1e-6) {
      float hue = atan(lab.z, lab.y);
      float sBase = max(1.0 + clamp(u_vibSat.z / 100.0, -1.0, 1.0), 1e-4);
      float sLive = max(1.0 + clamp(u_vibSat.w / 100.0, -1.0, 1.0), 0.0);
      float cPreSat = chroma / sBase;
      float vBase = clamp(u_vibSat.x / 100.0, -1.0, 1.0);
      float vLive = clamp(u_vibSat.y / 100.0, -1.0, 1.0);
      float cOrig = cPreSat;
      if (abs(vBase) > 1e-4) {
        cOrig = cPreSat / max(vibranceGain(cOrig, hue, vBase), 0.05);
        cOrig = cPreSat / max(vibranceGain(cOrig, hue, vBase), 0.05);
      }
      float cOut = cOrig * vibranceGain(cOrig, hue, vLive) * sLive;
      float scale = cOut / chroma;
      vec3 rgbOut = max(lightcraftRgb(vec3(lab.x, lab.y * scale, lab.z * scale)), vec3(0.0));
      tone = linToSrgb(rgbOut);
    }
  }
  // 7. Vignette
  if (abs(u_cd1.z) > 1e-4) {
    vec2 d = (uv - 0.5) * 2.0;
    float r2 = dot(d, d);
    float vig = 1.0 + (u_cd1.z * 0.006) * smoothstep(0.2, 1.4, r2);
    tone = clamp(tone * max(vig, 0.0), 0.0, 1.0);
  }
  return tone;
}

void main() {
  vec2 fragCss = v_uv * u_viewportCss;
  vec2 imgUv = (fragCss - u_imgRectCss.xy) / max(u_imgRectCss.zw, vec2(1e-6));
  if (imgUv.x < 0.0 || imgUv.x > 1.0 || imgUv.y < 0.0 || imgUv.y > 1.0) {
    fragColor = vec4(0.0706, 0.0706, 0.0784, 1.0);
    return;
  }

  vec2 sampleUv = imgUv;
  if (u_hasWarp == 1) {
    sampleUv = clamp(imgUv + sampleWarp(imgUv), 0.0, 1.0);
  }

  vec4 afterCol = u_hasBlend == 1
    ? mix(texture(u_blend0, sampleUv), texture(u_blend100, sampleUv), clamp(u_blendT, 0.0, 1.0))
    : texture(u_after, sampleUv);
  if (u_hasRegion == 1) {
    vec2 baseRuv = (imgUv - u_regionRect.xy) / max(u_regionRect.zw, vec2(1e-6));
    if (baseRuv.x < 0.0 || baseRuv.x > 1.0 || baseRuv.y < 0.0 || baseRuv.y > 1.0) {
      discard;
    }
    vec2 ruv = (sampleUv - u_regionRect.xy) / max(u_regionRect.zw, vec2(1e-6));
    if (ruv.x >= 0.0 && ruv.x <= 1.0 && ruv.y >= 0.0 && ruv.y <= 1.0) {
      afterCol = texture(u_region, ruv);
    }
  }
  if (u_hasColorDelta == 1) {
    afterCol.rgb = applyLiveColorDelta(afterCol.rgb, imgUv);
  }

  vec4 beforeCol = u_hasBefore == 1 ? texture(u_before, imgUv) : afterCol;
  if (u_hasBeforeRegion == 1) {
    vec2 bruv = (imgUv - u_beforeRegionRect.xy) / max(u_beforeRegionRect.zw, vec2(1e-6));
    if (bruv.x >= 0.0 && bruv.x <= 1.0 && bruv.y >= 0.0 && bruv.y <= 1.0) {
      beforeCol = texture(u_beforeRegion, bruv);
    }
  }

  vec4 col = afterCol;
  if (u_compareMode == 1) {
    col = beforeCol;
  } else if (u_compareMode == 2) {
    if (imgUv.x < u_splitPos) {
      col = beforeCol;
    }
    float pxDist = abs(imgUv.x - u_splitPos) * max(u_imgRectCss.z, 1.0);
    if (pxDist <= 1.25) {
      col = vec4(0.933, 0.169, 0.357, 1.0); // #EE2B5B
    }
  }

  if (u_hasOverlay == 1) {
    vec4 ov = texture(u_overlay, imgUv);
    col.rgb = mix(col.rgb, ov.rgb, ov.a);
  }
  fragColor = vec4(col.rgb, 1.0);
}
`;

interface GlTexSlot {
  tex: WebGLTexture;
  w: number;
  h: number;
  lastRef: Uint8Array | null;
}

interface GlWarpSlot {
  tex: WebGLTexture;
  w: number;
  h: number;
  lastRef: Float32Array | null;
}

interface GlState {
  gl: WebGL2RenderingContext;
  program: WebGLProgram;
  vao: WebGLVertexArrayObject;
  after: GlTexSlot;
  before: GlTexSlot;
  region: GlTexSlot;
  tileSlots: Map<string, GlTexSlot>;
  beforeRegion: GlTexSlot;
  overlay: GlTexSlot;
  warpGrid: GlWarpSlot;
  blend0: GlTexSlot;
  blend100: GlTexSlot;
  uViewportCss: WebGLUniformLocation | null;
  uImgRectCss: WebGLUniformLocation | null;
  uCompareMode: WebGLUniformLocation | null;
  uSplitPos: WebGLUniformLocation | null;
  uHasBefore: WebGLUniformLocation | null;
  uHasRegion: WebGLUniformLocation | null;
  uRegionRect: WebGLUniformLocation | null;
  uHasBeforeRegion: WebGLUniformLocation | null;
  uBeforeRegionRect: WebGLUniformLocation | null;
  uHasOverlay: WebGLUniformLocation | null;
  uHasWarp: WebGLUniformLocation | null;
  uWarpSize: WebGLUniformLocation | null;
  uHasBlend: WebGLUniformLocation | null;
  uBlendT: WebGLUniformLocation | null;
  uHasColorDelta: WebGLUniformLocation | null;
  uCd0: WebGLUniformLocation | null;
  uCd1: WebGLUniformLocation | null;
  uExpCon: WebGLUniformLocation | null;
  uWbGains: WebGLUniformLocation | null;
  uVibSat: WebGLUniformLocation | null;
}

function createGlWarpTex(gl: WebGL2RenderingContext, unit: number): GlWarpSlot {
  const tex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const zero = new Float32Array([0, 0]);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, 1, 1, 0, gl.RG, gl.FLOAT, zero);
  return { tex, w: 1, h: 1, lastRef: null };
}

function uploadWarpSlot(
  gl: WebGL2RenderingContext,
  unit: number,
  slot: GlWarpSlot,
  width: number,
  height: number,
  data: Float32Array,
) {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, slot.tex);
  if (slot.lastRef === data && slot.w === width && slot.h === height) {
    return;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
  if (slot.w === width && slot.h === height) {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RG, gl.FLOAT, data);
  } else {
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RG32F, width, height, 0, gl.RG, gl.FLOAT, data);
    slot.w = width;
    slot.h = height;
  }
  slot.lastRef = data;
}

function createGlTex(gl: WebGL2RenderingContext, unit: number): GlTexSlot {
  const tex = gl.createTexture()!;
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  const black = new Uint8Array([0, 0, 0, 255]);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, black);
  return { tex, w: 1, h: 1, lastRef: null };
}

function uploadSlot(
  gl: WebGL2RenderingContext,
  unit: number,
  slot: GlTexSlot,
  width: number,
  height: number,
  rgba: Uint8Array,
  magFilter: number,
) {
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, slot.tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, magFilter);
  if (slot.lastRef === rgba && slot.w === width && slot.h === height) {
    return;
  }
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  if (slot.w === width && slot.h === height) {
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
  } else {
    gl.texImage2D(
      gl.TEXTURE_2D,
      0,
      gl.RGBA,
      width,
      height,
      0,
      gl.RGBA,
      gl.UNSIGNED_BYTE,
      rgba,
    );
    slot.w = width;
    slot.h = height;
  }
  slot.lastRef = rgba;
}

function initWebGl2(canvas: HTMLCanvasElement): GlState | null {
  const gl = canvas.getContext('webgl2', {
    alpha: false,
    antialias: false,
    depth: false,
    stencil: false,
    preserveDrawingBuffer: true,
    powerPreference: 'high-performance',
  });
  if (!gl) return null;

  const compile = (type: number, src: string) => {
    const sh = gl.createShader(type);
    if (!sh) return null;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      gl.deleteShader(sh);
      return null;
    }
    return sh;
  };
  const vs = compile(gl.VERTEX_SHADER, VERT_SRC);
  const fs = compile(gl.FRAGMENT_SHADER, FRAG_SRC);
  if (!vs || !fs) return null;

  const program = gl.createProgram()!;
  gl.attachShader(program, vs);
  gl.attachShader(program, fs);
  gl.linkProgram(program);
  gl.deleteShader(vs);
  gl.deleteShader(fs);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    gl.deleteProgram(program);
    return null;
  }

  gl.useProgram(program);
  const vao = gl.createVertexArray()!;
  gl.bindVertexArray(vao);

  const after = createGlTex(gl, 0);
  const before = createGlTex(gl, 1);
  const region = createGlTex(gl, 2);
  const beforeRegion = createGlTex(gl, 4);
  const overlay = createGlTex(gl, 3);
  const warpGrid = createGlWarpTex(gl, 5);
  const blend0 = createGlTex(gl, 6);
  const blend100 = createGlTex(gl, 7);

  gl.uniform1i(gl.getUniformLocation(program, 'u_after'), 0);
  gl.uniform1i(gl.getUniformLocation(program, 'u_before'), 1);
  gl.uniform1i(gl.getUniformLocation(program, 'u_region'), 2);
  gl.uniform1i(gl.getUniformLocation(program, 'u_beforeRegion'), 4);
  gl.uniform1i(gl.getUniformLocation(program, 'u_overlay'), 3);
  gl.uniform1i(gl.getUniformLocation(program, 'u_warpGrid'), 5);
  gl.uniform1i(gl.getUniformLocation(program, 'u_blend0'), 6);
  gl.uniform1i(gl.getUniformLocation(program, 'u_blend100'), 7);

  return {
    gl,
    program,
    vao,
    after,
    before,
    region,
    tileSlots: new Map(),
    beforeRegion,
    overlay,
    warpGrid,
    blend0,
    blend100,
    uViewportCss: gl.getUniformLocation(program, 'u_viewportCss'),
    uImgRectCss: gl.getUniformLocation(program, 'u_imgRectCss'),
    uCompareMode: gl.getUniformLocation(program, 'u_compareMode'),
    uSplitPos: gl.getUniformLocation(program, 'u_splitPos'),
    uHasBefore: gl.getUniformLocation(program, 'u_hasBefore'),
    uHasRegion: gl.getUniformLocation(program, 'u_hasRegion'),
    uRegionRect: gl.getUniformLocation(program, 'u_regionRect'),
    uHasBeforeRegion: gl.getUniformLocation(program, 'u_hasBeforeRegion'),
    uBeforeRegionRect: gl.getUniformLocation(program, 'u_beforeRegionRect'),
    uHasOverlay: gl.getUniformLocation(program, 'u_hasOverlay'),
    uHasWarp: gl.getUniformLocation(program, 'u_hasWarp'),
    uWarpSize: gl.getUniformLocation(program, 'u_warpSize'),
    uHasBlend: gl.getUniformLocation(program, 'u_hasBlend'),
    uBlendT: gl.getUniformLocation(program, 'u_blendT'),
    uHasColorDelta: gl.getUniformLocation(program, 'u_hasColorDelta'),
    uCd0: gl.getUniformLocation(program, 'u_cd0'),
    uCd1: gl.getUniformLocation(program, 'u_cd1'),
    uExpCon: gl.getUniformLocation(program, 'u_expCon'),
    uWbGains: gl.getUniformLocation(program, 'u_wbGains'),
    uVibSat: gl.getUniformLocation(program, 'u_vibSat'),
  };
}

const LIQUIFY_MODES = [
  { id: 'push', label: '推拉' },
  { id: 'reconstruct', label: '重建' },
  { id: 'twirl', label: '旋转' },
  { id: 'pucker', label: '缩小' },
  { id: 'bloat', label: '放大' },
  { id: 'freeze', label: '冻结' },
  { id: 'thaw', label: '解冻' },
] as const;

export const CanvasViewport: React.FC<CanvasViewportProps> = ({
  afterFrame,
  beforeFrame,
  regionTiles,
  beforeRegionFrame,
  overlayFrame,
  liveGpuPreview = null,
  compareMode,
  activeTab,
  canvasTool,
  pointPicking,
  localModeActive,
  customMaskUi,
  crop,
  zoom,
  pan,
  rendering: _rendering,
  photoLoading = false,
  loadingThumbUrl = null,
  regionLoading: _regionLoading = false,
  regionHighResReady: _regionHighResReady = false,
  photoExtent = null,
  presets,
  turingUi,
  onUpdateTuringUi,
  onCanvasToolChange,
  onCycleCompare,
  onZoomChange,
  onZoomFit,
  onPanChange,
  onViewportSize,
  sourceDimensions = null,
  onCropChange,
  onOpenAiCreativeTab,
  aiCreativeState,
  onAiObjectPoint,
  onAiObjectBox,
  onAiPasserbyToggle,
  onRemoveClick,
  liquifyStatus,
  repairStatus,
  onLiquifyStrokeBegin,
  onLiquifyDabs,
  onLiquifyAction,
  onRepairStroke,
  onRepairAction,
  onPointColorPick,
  onCommitMaskGeometry,
  onMaskColorPick,
  onApplyPreset,
  onSavePreset,
  onDeletePreset,
  onAddPhotos,
  onAddFolder,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageBoxRef = useRef<HTMLDivElement | null>(null);
  const glStateRef = useRef<GlState | null>(null);
  const glFailedRef = useRef(false);
  const beforeHoldPrevModeRef = useRef<'none' | 'split' | null>(null);
  const zoomLiveRef = useRef(zoom);
  zoomLiveRef.current = zoom;
  const panLiveRef = useRef(pan);
  panLiveRef.current = pan;

  const [splitPos, setSplitPos] = useState(0.5);
  const [draggingSplit, setDraggingSplit] = useState(false);
  const [panDrag, setPanDrag] = useState<{ startX: number; startY: number; origX: number; origY: number } | null>(
    null,
  );
  const [cropDrag, setCropDrag] = useState<{
    mode: CropDragHandle;
    startX: number;
    startY: number;
    origCrop: CropSettings;
  } | null>(null);
  const [cropRotateDrag, setCropRotateDrag] = useState<{
    centerX: number;
    centerY: number;
    startAngleDeg: number;
    origCrop: CropSettings;
  } | null>(null);
  const [straightenLine, setStraightenLine] = useState<{
    start: [number, number];
    end: [number, number];
  } | null>(null);

  const [presetOpen, setPresetOpen] = useState(false);
  const [presetName, setPresetName] = useState('');
  const [zoomMenuOpen, setZoomMenuOpen] = useState(false);
  const [containerSize, setContainerSize] = useState<{ width: number; height: number } | null>(null);
  const [maskHover, setMaskHover] = useState<[number, number] | null>(null);
  const [toolHover, setToolHover] = useState<[number, number] | null>(null);
  const [repairSource, setRepairSource] = useState<[number, number] | null>(null);
  const [repairSourceHint, setRepairSourceHint] = useState<string | null>(null);
  const [repairDrag, setRepairDrag] = useState<{
    points: Array<[number, number]>;
    offset?: [number, number];
  } | null>(null);
  const [aiBoxDrag, setAiBoxDrag] = useState<{ start: [number, number]; end: [number, number] } | null>(null);
  const liquifyDragRef = useRef<{
    lastX: number;
    lastY: number;
    altKey: boolean;
    timer: number | null;
  } | null>(null);
  const [maskDrag, setMaskDrag] = useState<
    | { kind: 'brush'; points: Array<[number, number]> }
    | { kind: 'linear'; start: [number, number]; end: [number, number] }
    | { kind: 'radial'; center: [number, number]; edge: [number, number] }
    | null
  >(null);

  const liquifyRadiusNorm = Math.max(0.008, turingUi.liquifySize / 900);
  const repairRadiusNorm = Math.max(0.005, turingUi.repairSize / 1000);

  // Clean up liquify hold timer when tool closes or unmounts
  useEffect(() => {
    if (canvasTool !== 'liquify' && liquifyDragRef.current) {
      if (liquifyDragRef.current.timer !== null) {
        window.clearInterval(liquifyDragRef.current.timer);
      }
      liquifyDragRef.current = null;
    }
    if (canvasTool !== 'remove') {
      setRepairDrag(null);
      setRepairSourceHint(null);
    }
  }, [canvasTool]);

  // `[` / `]` brush size hotkeys when Liquify or Remove tool is active
  useEffect(() => {
    if (canvasTool !== 'liquify' && canvasTool !== 'remove') return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.target instanceof HTMLInputElement ||
        e.target instanceof HTMLTextAreaElement
      ) {
        return;
      }
      if (e.key === '[' || e.key === ']') {
        const delta = e.key === ']' ? 6 : -6;
        if (canvasTool === 'liquify') {
          onUpdateTuringUi({
            liquifySize: Math.min(200, Math.max(5, turingUi.liquifySize + delta)),
          });
        } else {
          onUpdateTuringUi({
            repairSize: Math.min(120, Math.max(5, turingUi.repairSize + delta)),
          });
        }
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') {
        e.preventDefault();
        if (canvasTool === 'liquify') {
          onLiquifyAction?.(e.shiftKey ? 'redo' : 'undo');
        } else if (canvasTool === 'remove') {
          onRepairAction?.(e.shiftKey ? 'redo' : 'undo');
        }
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [
    canvasTool,
    turingUi.liquifySize,
    turingUi.repairSize,
    onUpdateTuringUi,
    onLiquifyAction,
    onRepairAction,
  ]);

  const maskDrawArmed =
    activeTab === 'adjust' &&
    localModeActive &&
    (customMaskUi.armedTool === 'brush' ||
      customMaskUi.armedTool === 'linear' ||
      customMaskUi.armedTool === 'radial' ||
      customMaskUi.armedTool === 'color-range');

  const primaryFrame = compareMode === 'before' && beforeFrame ? beforeFrame : afterFrame;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const notify = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 100 && rect.height > 100) {
        const next = { width: Math.round(rect.width), height: Math.round(rect.height) };
        setContainerSize((prev) =>
          prev && prev.width === next.width && prev.height === next.height ? prev : next,
        );
        onViewportSize?.(next);
      }
    };
    notify();
    const ro = new ResizeObserver(notify);
    ro.observe(el);
    return () => ro.disconnect();
  }, [onViewportSize]);

  useEffect(() => {
    if (!primaryFrame) {
      glStateRef.current = null;
      glFailedRef.current = false;
    }
  }, [primaryFrame]);

  const releaseHoldBefore = useRef<() => void>(() => {});
  releaseHoldBefore.current = () => {
    if (beforeHoldPrevModeRef.current === null) return;
    const restoreMode = beforeHoldPrevModeRef.current;
    beforeHoldPrevModeRef.current = null;
    onCycleCompare(restoreMode);
  };

  useEffect(() => {
    const onRelease = () => releaseHoldBefore.current();
    window.addEventListener('pointerup', onRelease, true);
    window.addEventListener('mouseup', onRelease, true);
    window.addEventListener('pointercancel', onRelease, true);
    window.addEventListener('blur', onRelease);
    return () => {
      window.removeEventListener('pointerup', onRelease, true);
      window.removeEventListener('mouseup', onRelease, true);
      window.removeEventListener('pointercancel', onRelease, true);
      window.removeEventListener('blur', onRelease);
    };
  }, []);

  const computedImgRect = (() => {
    const aspectSrc =
      photoExtent && photoExtent.width > 0 && photoExtent.height > 0 ? photoExtent : primaryFrame;
    if (!containerSize || !aspectSrc || aspectSrc.width <= 0 || aspectSrc.height <= 0) {
      return null;
    }
    const availW = Math.max(1, containerSize.width - 24);
    const availH = Math.max(1, containerSize.height - 24);
    const baseScale = Math.min(availW / aspectSrc.width, availH / aspectSrc.height);
    const dispW = aspectSrc.width * baseScale * zoom;
    const dispH = aspectSrc.height * baseScale * zoom;
    return {
      left: containerSize.width * 0.5 + pan.x - dispW * 0.5,
      top: containerSize.height * 0.5 + pan.y - dispH * 0.5,
      width: dispW,
      height: dispH,
    };
  })();

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !primaryFrame) return;
    const { width, height, rgba } = primaryFrame;
    if (rgba.length !== width * height * 4) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2.5);
    const viewW = containerSize ? containerSize.width : width;
    const viewH = containerSize ? containerSize.height : height;
    const targetW = Math.max(1, Math.round(viewW * dpr));
    const targetH = Math.max(1, Math.round(viewH * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const imgRect = computedImgRect ?? { left: 0, top: 0, width: viewW, height: viewH };

    if (!glStateRef.current && !glFailedRef.current) {
      const init = initWebGl2(canvas);
      if (init) {
        glStateRef.current = init;
      } else {
        glFailedRef.current = true;
      }
    }

    const st = glStateRef.current;
    if (st) {
      const { gl } = st;
      const magFilter = zoom >= 4 ? gl.NEAREST : gl.LINEAR;
      gl.viewport(0, 0, targetW, targetH);
      gl.useProgram(st.program);
      gl.bindVertexArray(st.vao);

      if (afterFrame && afterFrame.rgba.length === afterFrame.width * afterFrame.height * 4) {
        uploadSlot(gl, 0, st.after, afterFrame.width, afterFrame.height, afterFrame.rgba, magFilter);
      } else {
        uploadSlot(gl, 0, st.after, width, height, rgba, magFilter);
      }

      const hasBefore = Boolean(
        beforeFrame && beforeFrame.rgba.length === beforeFrame.width * beforeFrame.height * 4,
      );
      if (hasBefore && beforeFrame) {
        uploadSlot(gl, 1, st.before, beforeFrame.width, beforeFrame.height, beforeFrame.rgba, magFilter);
      }

      const extentRef = photoExtent && photoExtent.width > 0 && photoExtent.height > 0 ? photoExtent : null;

      const hasBeforeRegion = Boolean(
        beforeRegionFrame &&
          compareMode !== 'none' &&
          beforeRegionFrame.fullWidth > 0 &&
          beforeRegionFrame.fullHeight > 0 &&
          (!extentRef ||
            (beforeRegionFrame.fullWidth === extentRef.width &&
              beforeRegionFrame.fullHeight === extentRef.height)) &&
          beforeRegionFrame.rgba.length === beforeRegionFrame.width * beforeRegionFrame.height * 4,
      );
      if (hasBeforeRegion && beforeRegionFrame) {
        uploadSlot(
          gl,
          4,
          st.beforeRegion,
          beforeRegionFrame.width,
          beforeRegionFrame.height,
          beforeRegionFrame.rgba,
          magFilter,
        );
        gl.uniform4f(
          st.uBeforeRegionRect,
          beforeRegionFrame.originX / beforeRegionFrame.fullWidth,
          beforeRegionFrame.originY / beforeRegionFrame.fullHeight,
          beforeRegionFrame.width / beforeRegionFrame.fullWidth,
          beforeRegionFrame.height / beforeRegionFrame.fullHeight,
        );
      }

      const hasOverlay = Boolean(
        overlayFrame && overlayFrame.rgba.length === overlayFrame.width * overlayFrame.height * 4,
      );
      if (hasOverlay && overlayFrame) {
        uploadSlot(gl, 3, st.overlay, overlayFrame.width, overlayFrame.height, overlayFrame.rgba, gl.LINEAR);
      }

      const warp = liveGpuPreview?.warpGrid ?? null;
      const hasWarp = Boolean(
        warp && warp.width > 0 && warp.height > 0 && warp.data.length === warp.width * warp.height * 2,
      );
      if (hasWarp && warp) {
        uploadWarpSlot(gl, 5, st.warpGrid, warp.width, warp.height, warp.data);
        gl.uniform2i(st.uWarpSize, warp.width, warp.height);
      }
      gl.uniform1i(st.uHasWarp, hasWarp ? 1 : 0);

      const blend = liveGpuPreview?.blend ?? null;
      const hasBlend = Boolean(
        blend &&
          blend.frame0.rgba.length === blend.frame0.width * blend.frame0.height * 4 &&
          blend.frame100.rgba.length === blend.frame100.width * blend.frame100.height * 4,
      );
      if (hasBlend && blend) {
        uploadSlot(gl, 6, st.blend0, blend.frame0.width, blend.frame0.height, blend.frame0.rgba, magFilter);
        uploadSlot(gl, 7, st.blend100, blend.frame100.width, blend.frame100.height, blend.frame100.rgba, magFilter);
        gl.uniform1f(st.uBlendT, blend.t);
      }
      gl.uniform1i(st.uHasBlend, hasBlend ? 1 : 0);

      const cd = liveGpuPreview?.colorDelta ?? null;
      const hasColorDelta = Boolean(
        cd &&
          (Math.abs(cd.liveExposure - cd.baseExposure) > 1e-4 ||
            Math.abs(cd.brightness) > 1e-4 ||
            Math.abs(cd.liveContrast - cd.baseContrast) > 1e-4 ||
            Math.abs(cd.highlights) > 1e-4 ||
            Math.abs(cd.shadows) > 1e-4 ||
            Math.abs(cd.whites) > 1e-4 ||
            Math.abs(cd.blacks) > 1e-4 ||
            Math.abs(cd.wbGains[0] - 1) > 1e-4 ||
            Math.abs(cd.wbGains[1] - 1) > 1e-4 ||
            Math.abs(cd.wbGains[2] - 1) > 1e-4 ||
            Math.abs(cd.liveVibrance - cd.baseVibrance) > 1e-4 ||
            Math.abs(cd.liveSaturation - cd.baseSaturation) > 1e-4 ||
            Math.abs(cd.vignette) > 1e-4),
      );
      if (hasColorDelta && cd) {
        gl.uniform4f(st.uCd0, cd.baseExposure, cd.liveExposure, cd.highlights, cd.shadows);
        gl.uniform4f(st.uCd1, cd.whites, cd.blacks, cd.vignette, cd.brightness);
        gl.uniform4f(st.uExpCon, cd.baseContrast, cd.liveContrast, 0, 0);
        gl.uniform3f(st.uWbGains, cd.wbGains[0], cd.wbGains[1], cd.wbGains[2]);
        gl.uniform4f(
          st.uVibSat,
          cd.baseVibrance,
          cd.liveVibrance,
          cd.baseSaturation,
          cd.liveSaturation,
        );
      }
      gl.uniform1i(st.uHasColorDelta, hasColorDelta ? 1 : 0);

      gl.uniform2f(st.uViewportCss, viewW, viewH);
      gl.uniform4f(st.uImgRectCss, imgRect.left, imgRect.top, imgRect.width, imgRect.height);
      gl.uniform1i(
        st.uCompareMode,
        compareMode === 'before' ? 1 : compareMode === 'split' ? 2 : 0,
      );
      gl.uniform1f(st.uSplitPos, splitPos);
      gl.uniform1i(st.uHasBefore, hasBefore ? 1 : 0);
      gl.uniform1i(st.uHasRegion, 0);
      gl.uniform1i(st.uHasBeforeRegion, hasBeforeRegion ? 1 : 0);
      gl.uniform1i(st.uHasOverlay, hasOverlay ? 1 : 0);

      gl.disable(gl.SCISSOR_TEST);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);

      if (compareMode !== 'before' && regionTiles.length > 0 && !hasBlend) {
        const activeKeys = new Set<string>();
        gl.enable(gl.SCISSOR_TEST);
        gl.uniform1i(st.uHasRegion, 1);
        for (const tile of regionTiles) {
          if (
            tile.fullWidth <= 0 ||
            tile.fullHeight <= 0 ||
            (extentRef && (tile.fullWidth !== extentRef.width || tile.fullHeight !== extentRef.height)) ||
            tile.rgba.length !== tile.width * tile.height * 4
          ) {
            continue;
          }
          const sx0 = Math.max(0, Math.floor((imgRect.left + (tile.originX / tile.fullWidth) * imgRect.width) * dpr));
          const sx1 = Math.min(targetW, Math.ceil((imgRect.left + ((tile.originX + tile.width) / tile.fullWidth) * imgRect.width) * dpr));
          const topPx0 = Math.max(0, Math.floor((imgRect.top + (tile.originY / tile.fullHeight) * imgRect.height) * dpr));
          const topPx1 = Math.min(targetH, Math.ceil((imgRect.top + ((tile.originY + tile.height) / tile.fullHeight) * imgRect.height) * dpr));
          if (sx1 <= sx0 || topPx1 <= topPx0) continue;

          const key = `${tile.originX},${tile.originY},${tile.width},${tile.height}`;
          activeKeys.add(key);
          let slot = st.tileSlots.get(key);
          if (!slot) {
            slot = createGlTex(gl, 2);
            st.tileSlots.set(key, slot);
          }
          uploadSlot(gl, 2, slot, tile.width, tile.height, tile.rgba, magFilter);
          gl.uniform4f(
            st.uRegionRect,
            tile.originX / tile.fullWidth,
            tile.originY / tile.fullHeight,
            tile.width / tile.fullWidth,
            tile.height / tile.fullHeight,
          );
          gl.scissor(sx0, targetH - topPx1, sx1 - sx0, topPx1 - topPx0);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
        gl.disable(gl.SCISSOR_TEST);
        if (st.tileSlots.size > 64) {
          for (const [key, slot] of st.tileSlots.entries()) {
            if (!activeKeys.has(key) && st.tileSlots.size > 64) {
              gl.deleteTexture(slot.tex);
              st.tileSlots.delete(key);
            }
          }
        }
      }
      return;
    }

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.fillStyle = '#121214';
    ctx.fillRect(0, 0, targetW, targetH);
    const toClamped = (src: Uint8Array): Uint8ClampedArray<ArrayBuffer> =>
      src.buffer instanceof ArrayBuffer
        ? new Uint8ClampedArray(src.buffer, src.byteOffset, src.byteLength)
        : new Uint8ClampedArray(src);

    const tmp = document.createElement('canvas');
    tmp.width = width;
    tmp.height = height;
    tmp.getContext('2d')?.putImageData(new ImageData(toClamped(rgba), width, height), 0, 0);
    ctx.imageSmoothingEnabled = zoom < 4;
    ctx.drawImage(tmp, imgRect.left * dpr, imgRect.top * dpr, imgRect.width * dpr, imgRect.height * dpr);

    if (overlayFrame && overlayFrame.rgba.length === overlayFrame.width * overlayFrame.height * 4) {
      const ovTmp = document.createElement('canvas');
      ovTmp.width = overlayFrame.width;
      ovTmp.height = overlayFrame.height;
      ovTmp.getContext('2d')?.putImageData(
        new ImageData(toClamped(overlayFrame.rgba), overlayFrame.width, overlayFrame.height),
        0,
        0,
      );
      ctx.drawImage(ovTmp, imgRect.left * dpr, imgRect.top * dpr, imgRect.width * dpr, imgRect.height * dpr);
    }
  }, [
    primaryFrame,
    afterFrame,
    beforeFrame,
    regionTiles,
    beforeRegionFrame,
    overlayFrame,
    liveGpuPreview,
    compareMode,
    splitPos,
    containerSize,
    photoExtent,
    zoom,
    pan,
  ]);

  const handleWheel = (e: React.WheelEvent) => {
    e.preventDefault();
    const curZoom = zoomLiveRef.current;
    const curPan = panLiveRef.current;
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const nextZoom = Math.min(16, Math.max(0.1, curZoom * factor));
    if (nextZoom === curZoom) return;
    zoomLiveRef.current = nextZoom;
    const container = containerRef.current;
    if (container) {
      const rect = container.getBoundingClientRect();
      const mx = e.clientX - (rect.left + rect.width / 2);
      const my = e.clientY - (rect.top + rect.height / 2);
      const ratio = nextZoom / curZoom;
      const nextPan = {
        x: mx - (mx - curPan.x) * ratio,
        y: my - (my - curPan.y) * ratio,
      };
      panLiveRef.current = nextPan;
      onPanChange(nextPan);
    }
    onZoomChange(nextZoom);
  };

  const srcW = sourceDimensions?.width ?? primaryFrame?.width ?? 1000;
  const srcH = sourceDimensions?.height ?? primaryFrame?.height ?? 1000;

  const handleCropPointerDown = (e: React.MouseEvent, mode: CropDragHandle) => {
    e.stopPropagation();
    setCropDrag({
      mode,
      startX: e.clientX,
      startY: e.clientY,
      origCrop: { ...crop, rect: { ...crop.rect } },
    });
  };

  const handleCropRotateDown = (e: React.MouseEvent) => {
    if (!imageBoxRef.current) return;
    e.stopPropagation();
    const box = imageBoxRef.current.getBoundingClientRect();
    const cx = box.left + box.width * 0.5;
    const cy = box.top + box.height * 0.5;
    const startAngleDeg = (Math.atan2(e.clientY - cy, e.clientX - cx) * 180) / Math.PI;
    setCropRotateDrag({
      centerX: cx,
      centerY: cy,
      startAngleDeg,
      origCrop: { ...crop, rect: { ...crop.rect } },
    });
  };

  const updateCropDrag = (clientX: number, clientY: number, commit: boolean) => {
    if (!cropDrag || !imageBoxRef.current) return;
    const box = imageBoxRef.current.getBoundingClientRect();
    const dx = (clientX - cropDrag.startX) / Math.max(box.width, 1);
    const dy = (clientY - cropDrag.startY) / Math.max(box.height, 1);
    const nextCrop = dragCropInDisplaySpace(cropDrag.origCrop, cropDrag.mode, dx, dy, srcW, srcH);
    onCropChange(nextCrop, commit);
  };

  const updateCropRotate = (clientX: number, clientY: number, commit: boolean) => {
    if (!cropRotateDrag) return;
    const curAngleDeg =
      (Math.atan2(clientY - cropRotateDrag.centerY, clientX - cropRotateDrag.centerX) * 180) /
      Math.PI;
    let delta = curAngleDeg - cropRotateDrag.startAngleDeg;
    if (delta > 180) delta -= 360;
    if (delta < -180) delta += 360;
    const flipped = (cropRotateDrag.origCrop.flipH ? 1 : 0) ^ (cropRotateDrag.origCrop.flipV ? 1 : 0);
    const signedDelta = flipped ? -delta : delta;
    const nextStraighten = Math.max(
      -45,
      Math.min(45, Math.round((cropRotateDrag.origCrop.straighten + signedDelta) * 10) / 10),
    );
    const nextCrop = constrainCrop(
      { ...cropRotateDrag.origCrop, straighten: nextStraighten },
      srcW,
      srcH,
    );
    onCropChange(nextCrop, commit);
  };

  return (
    <main
      ref={containerRef}
      onWheel={handleWheel}
      onContextMenu={(e) => {
        if (activeTab === 'aiCreative' && turingUi.aiCreativeMode === 'object') {
          e.preventDefault();
        }
      }}
      onMouseDown={(e) => {
        if (activeTab === 'crop' && turingUi.cropStraightenTool && imageBoxRef.current && e.button === 0) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            setStraightenLine({ start: [nx, ny], end: [nx, ny] });
            return;
          }
        }
        if (activeTab === 'aiCreative' && canvasTool === 'none' && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            if (turingUi.aiCreativeMode === 'object') {
              if (aiCreativeState?.busy) return;
              if (e.button === 0) {
                setAiBoxDrag({ start: [nx, ny], end: [nx, ny] });
                return;
              }
              if (e.button === 2) {
                e.preventDefault();
                onAiObjectPoint?.(nx, ny, false);
                return;
              }
            }
            if (turingUi.aiCreativeMode === 'passerby' && e.button === 0) {
              if (aiCreativeState?.busy) return;
              const hit = aiCreativeState?.passerbyCandidates.find(
                (c) => nx >= c.bboxNorm[0] && nx <= c.bboxNorm[2] && ny >= c.bboxNorm[1] && ny <= c.bboxNorm[3],
              );
              if (hit) {
                onAiPasserbyToggle?.(hit.id);
              }
              return;
            }
          }
        }
        if (maskDrawArmed && imageBoxRef.current && e.button === 0) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            if (customMaskUi.armedTool === 'color-range') {
              onMaskColorPick(nx, ny);
            } else if (customMaskUi.armedTool === 'brush') {
              setMaskDrag({ kind: 'brush', points: [[nx, ny]] });
            } else if (customMaskUi.armedTool === 'linear') {
              setMaskDrag({ kind: 'linear', start: [nx, ny], end: [nx, ny] });
            } else if (customMaskUi.armedTool === 'radial') {
              setMaskDrag({ kind: 'radial', center: [nx, ny], edge: [nx, ny] });
            }
            return;
          }
        }
        if (canvasTool === 'liquify' && imageBoxRef.current && e.button === 0) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            onLiquifyStrokeBegin?.();
            const resolveMode = (): 'push' | 'reconstruct' | 'twirl' | 'pucker' | 'bloat' | 'freeze' | 'thaw' => {
              if (e.altKey && turingUi.liquifyTool === 'bloat') return 'pucker';
              if (e.altKey && turingUi.liquifyTool === 'pucker') return 'bloat';
              return turingUi.liquifyTool;
            };
            const mode = resolveMode();
            const dir = e.altKey && turingUi.liquifyTool === 'twirl' ? -1 : 1;
            const makeDab = (x: number, y: number, dx: number, dy: number) => ({
              mode,
              x,
              y,
              dx,
              dy,
              radius: liquifyRadiusNorm,
              pressure: turingUi.liquifyPressure / 100,
              rate: turingUi.liquifyRate / 100,
              direction: dir,
              pinEdges: turingUi.liquifyPinEdges,
            });
            // Stationary tools (twirl/pucker/bloat/reconstruct/freeze/thaw) act immediately + repeat while held
            if (mode !== 'push') {
              onLiquifyDabs?.([makeDab(nx, ny, 0, 0)], true);
            }
            const timer =
              mode === 'twirl' || mode === 'pucker' || mode === 'bloat'
                ? window.setInterval(() => {
                    const cur = liquifyDragRef.current;
                    if (!cur) return;
                    onLiquifyDabs?.([makeDab(cur.lastX, cur.lastY, 0, 0)], true);
                  }, 55)
                : null;
            liquifyDragRef.current = { lastX: nx, lastY: ny, altKey: e.altKey, timer };
            setToolHover([nx, ny]);
            return;
          }
        }
        if (canvasTool === 'remove' && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            if (e.button !== 0) return;
            if (e.altKey && (turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch')) {
              setRepairSource([nx, ny]);
              setRepairSourceHint(null);
              return;
            }
            if (turingUi.repairMode === 'stamp' && !repairSource) {
              setRepairSourceHint('请先按住 Alt + 左键点击画布，设置仿制图章的取样源点');
              return;
            }
            setRepairSourceHint(null);
            const offset: [number, number] | undefined =
              repairSource && (turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch')
                ? [repairSource[0] - nx, repairSource[1] - ny]
                : undefined;
            setRepairDrag({ points: [[nx, ny]], offset });
            setToolHover([nx, ny]);
            return;
          }
        }
        if (pointPicking && imageBoxRef.current && e.button === 0) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = (e.clientX - box.left) / box.width;
            const ny = (e.clientY - box.top) / box.height;
            onPointColorPick(nx, ny);
            return;
          }
        }
        if (compareMode === 'split' && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          const splitClientX = box.left + box.width * splitPos;
          if (Math.abs(e.clientX - splitClientX) < 12) {
            setDraggingSplit(true);
            return;
          }
        }
        setPanDrag({ startX: e.clientX, startY: e.clientY, origX: pan.x, origY: pan.y });
      }}
      onMouseMove={(e) => {
        if (straightenLine && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
          const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
          setStraightenLine({ ...straightenLine, end: [nx, ny] });
          return;
        }
        if (aiBoxDrag && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
          const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
          setAiBoxDrag({ ...aiBoxDrag, end: [nx, ny] });
          return;
        }
        if (maskDrawArmed && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
          const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
          setMaskHover([nx, ny]);
          if (maskDrag) {
            if (maskDrag.kind === 'brush') {
              const last = maskDrag.points[maskDrag.points.length - 1];
              if (!last || Math.hypot(nx - last[0], ny - last[1]) >= 0.008) {
                if (maskDrag.points.length < 120) {
                  setMaskDrag({ kind: 'brush', points: [...maskDrag.points, [nx, ny]] });
                }
              }
            } else if (maskDrag.kind === 'linear') {
              setMaskDrag({ ...maskDrag, end: [nx, ny] });
            } else if (maskDrag.kind === 'radial') {
              setMaskDrag({ ...maskDrag, edge: [nx, ny] });
            }
            return;
          }
        } else if (maskHover) {
          setMaskHover(null);
        }
        if ((canvasTool === 'liquify' || canvasTool === 'remove') && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          if (e.clientX >= box.left && e.clientX <= box.right && e.clientY >= box.top && e.clientY <= box.bottom) {
            const nx = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
            const ny = Math.min(1, Math.max(0, (e.clientY - box.top) / box.height));
            setToolHover([nx, ny]);
            if (canvasTool === 'liquify' && liquifyDragRef.current) {
              const drag = liquifyDragRef.current;
              const dist = Math.hypot(nx - drag.lastX, ny - drag.lastY);
              const step = Math.max(0.0035, liquifyRadiusNorm * 0.22);
              if (dist >= step) {
                const nSteps = Math.min(16, Math.max(1, Math.ceil(dist / step)));
                const ddx = (nx - drag.lastX) / nSteps;
                const ddy = (ny - drag.lastY) / nSteps;
                const mode =
                  drag.altKey && turingUi.liquifyTool === 'bloat'
                    ? 'pucker'
                    : drag.altKey && turingUi.liquifyTool === 'pucker'
                      ? 'bloat'
                      : turingUi.liquifyTool;
                const dir = drag.altKey && turingUi.liquifyTool === 'twirl' ? -1 : 1;
                const dabs = [];
                for (let k = 1; k <= nSteps; k++) {
                  const px = drag.lastX + ddx * k;
                  const py = drag.lastY + ddy * k;
                  dabs.push({
                    mode,
                    x: px,
                    y: py,
                    dx: ddx,
                    dy: ddy,
                    radius: liquifyRadiusNorm,
                    pressure: turingUi.liquifyPressure / 100,
                    rate: turingUi.liquifyRate / 100,
                    direction: dir,
                    pinEdges: turingUi.liquifyPinEdges,
                  });
                }
                drag.lastX = nx;
                drag.lastY = ny;
                onLiquifyDabs?.(dabs, true);
              }
              return;
            }
            if (canvasTool === 'remove' && repairDrag) {
              const last = repairDrag.points[repairDrag.points.length - 1];
              const step = Math.max(0.004, repairRadiusNorm * 0.35);
              if (!last || Math.hypot(nx - last[0], ny - last[1]) >= step) {
                if (repairDrag.points.length < 240) {
                  setRepairDrag({ ...repairDrag, points: [...repairDrag.points, [nx, ny]] });
                }
              }
              return;
            }
          } else if (toolHover) {
            setToolHover(null);
          }
        } else if (toolHover) {
          setToolHover(null);
        }
        if (draggingSplit && imageBoxRef.current) {
          const box = imageBoxRef.current.getBoundingClientRect();
          setSplitPos(Math.min(0.98, Math.max(0.02, (e.clientX - box.left) / box.width)));
        } else if (cropRotateDrag) {
          updateCropRotate(e.clientX, e.clientY, false);
        } else if (cropDrag) {
          updateCropDrag(e.clientX, e.clientY, false);
        } else if (panDrag) {
          onPanChange({
            x: panDrag.origX + (e.clientX - panDrag.startX),
            y: panDrag.origY + (e.clientY - panDrag.startY),
          });
        }
      }}
      onMouseUp={(e) => {
        if (liquifyDragRef.current) {
          if (liquifyDragRef.current.timer !== null) {
            window.clearInterval(liquifyDragRef.current.timer);
          }
          liquifyDragRef.current = null;
          // Trigger final settled high-quality Catmull-Rom pass + freeze overlay refresh
          onLiquifyDabs?.([], false);
        }
        if (straightenLine && imageBoxRef.current) {
          const line = straightenLine;
          setStraightenLine(null);
          const box = imageBoxRef.current.getBoundingClientRect();
          const dxPx = (line.end[0] - line.start[0]) * box.width;
          const dyPx = (line.end[1] - line.start[1]) * box.height;
          if (Math.hypot(dxPx, dyPx) > 12) {
            let deg = (Math.atan2(dyPx, dxPx) * 180) / Math.PI;
            // Snap to nearest horizontal (0 / ±180) or vertical (±90) axis
            while (deg > 45) deg -= 90;
            while (deg < -45) deg += 90;
            const flipped = (crop.flipH ? 1 : 0) ^ (crop.flipV ? 1 : 0);
            const delta = flipped ? deg : -deg;
            const nextAngle = Math.max(
              -45,
              Math.min(45, Math.round((crop.straighten + delta) * 10) / 10),
            );
            onCropChange(constrainCrop({ ...crop, straighten: nextAngle }, srcW, srcH), true);
            onUpdateTuringUi({ cropStraightenTool: false });
          }
          return;
        }
        if (aiBoxDrag) {
          const committedBox = aiBoxDrag;
          setAiBoxDrag(null);
          const dx = Math.abs(committedBox.end[0] - committedBox.start[0]);
          const dy = Math.abs(committedBox.end[1] - committedBox.start[1]);
          if (dx > 0.015 || dy > 0.015) {
            onAiObjectBox?.([
              Math.min(committedBox.start[0], committedBox.end[0]),
              Math.min(committedBox.start[1], committedBox.end[1]),
              Math.max(committedBox.start[0], committedBox.end[0]),
              Math.max(committedBox.start[1], committedBox.end[1]),
            ]);
          } else {
            onAiObjectPoint?.(committedBox.start[0], committedBox.start[1], true);
          }
          return;
        }
        if (repairDrag && repairDrag.points.length > 0) {
          const committed = repairDrag;
          setRepairDrag(null);
          const manualMode: 'spot' | 'patch' | 'stamp' =
            turingUi.repairMode === 'patch' || turingUi.repairMode === 'stamp'
              ? turingUi.repairMode
              : 'spot';
          if (onRepairStroke) {
            onRepairStroke({
              mode: manualMode,
              blendMode: turingUi.repairBlendMode,
              points: committed.points,
              radius: repairRadiusNorm,
              feather: Math.max(0.05, 1 - turingUi.repairDensity / 100),
              opacity: Math.max(0.05, turingUi.repairPressure / 100),
              sourceOffset: committed.offset,
            });
          } else {
            onRemoveClick(committed.points[0][0], committed.points[0][1]);
          }
        }
        if (maskDrag) {
          if (maskDrag.kind === 'brush' && maskDrag.points.length > 0) {
            onCommitMaskGeometry({
              kind: 'brush',
              points: maskDrag.points,
              radius: customMaskUi.brushRadius,
              feather: customMaskUi.feather,
              density: customMaskUi.density,
            });
          } else if (
            maskDrag.kind === 'linear' &&
            Math.hypot(maskDrag.end[0] - maskDrag.start[0], maskDrag.end[1] - maskDrag.start[1]) > 0.01
          ) {
            onCommitMaskGeometry({
              kind: 'linear',
              start: maskDrag.start,
              end: maskDrag.end,
              feather: customMaskUi.feather,
              density: customMaskUi.density,
            });
          } else if (maskDrag.kind === 'radial') {
            const rx = Math.max(0.03, Math.abs(maskDrag.edge[0] - maskDrag.center[0]));
            const ry = Math.max(0.03, Math.abs(maskDrag.edge[1] - maskDrag.center[1]));
            onCommitMaskGeometry({
              kind: 'radial',
              center: maskDrag.center,
              radii: [Math.min(1, rx), Math.min(1, ry)],
              feather: customMaskUi.feather,
              density: customMaskUi.density,
            });
          }
          setMaskDrag(null);
        }
        if (cropRotateDrag) {
          updateCropRotate(e.clientX, e.clientY, true);
        }
        if (cropDrag) {
          updateCropDrag(e.clientX, e.clientY, true);
        }
        setDraggingSplit(false);
        setPanDrag(null);
        setCropDrag(null);
        setCropRotateDrag(null);
      }}
      onMouseLeave={() => {
        if (liquifyDragRef.current) {
          if (liquifyDragRef.current.timer !== null) {
            window.clearInterval(liquifyDragRef.current.timer);
          }
          liquifyDragRef.current = null;
          onLiquifyDabs?.([], false);
        }
        setToolHover(null);
        setRepairDrag(null);
        setMaskHover(null);
        setMaskDrag(null);
        setDraggingSplit(false);
        setPanDrag(null);
        setCropDrag(null);
        setCropRotateDrag(null);
        setStraightenLine(null);
      }}
      className="flex-1 relative bg-black overflow-hidden flex items-center justify-center select-none"
    >
      {/* Top-left floating tool pill (液化 / 修补) */}
      {primaryFrame && (
        <div className="absolute top-3 left-3 z-20 flex flex-col items-start gap-2">
          <div className="flex items-center bg-[#1C1C20]/95 border border-[#2C2C34] rounded-lg p-1 gap-1 shadow-lg">
            <button
              type="button"
              onClick={() => onCanvasToolChange(canvasTool === 'liquify' ? 'none' : 'liquify')}
              title="液化工具"
              className={`w-7 h-7 rounded flex items-center justify-center transition ${
                canvasTool === 'liquify'
                  ? 'bg-[#EE2B5B] text-white'
                  : 'text-[#B4B4C0] hover:bg-[#2A2A32] hover:text-white'
              }`}
            >
              <Droplet className="w-3.5 h-3.5" />
            </button>
            <div className="w-px h-4 bg-[#2E2E36]" />
            <button
              type="button"
              onClick={() => onCanvasToolChange(canvasTool === 'remove' ? 'none' : 'remove')}
              title="污点消除 / 修补画笔"
              className={`w-7 h-7 rounded flex items-center justify-center transition ${
                canvasTool === 'remove'
                  ? 'bg-[#EE2B5B] text-white'
                  : 'text-[#B4B4C0] hover:bg-[#2A2A32] hover:text-white'
              }`}
            >
              <Eraser className="w-3.5 h-3.5" />
            </button>
          </div>

          {canvasTool === 'liquify' && (
            <div
              onMouseDown={(e) => e.stopPropagation()}
              className="w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2D2D36] shadow-2xl p-3 space-y-2.5 text-xs backdrop-blur"
            >
              <div className="flex items-center justify-between">
                <span className="font-medium text-white">液化</span>
                <button
                  type="button"
                  onClick={() => onCanvasToolChange('none')}
                  className="text-[#7E7E8A] hover:text-white"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-4 gap-1">
                {LIQUIFY_MODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => onUpdateTuringUi({ liquifyTool: m.id })}
                    className={`py-1 rounded text-[10px] border transition ${
                      turingUi.liquifyTool === m.id
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                        : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6] hover:text-white'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              <ResetSlider
                label="大小"
                value={turingUi.liquifySize}
                min={5}
                max={200}
                step={1}
                defaultValue={45}
                onChange={(v) => onUpdateTuringUi({ liquifySize: v })}
              />
              <ResetSlider
                label="压力"
                value={turingUi.liquifyPressure}
                min={1}
                max={100}
                step={1}
                defaultValue={50}
                onChange={(v) => onUpdateTuringUi({ liquifyPressure: v })}
              />
              <ResetSlider
                label="速率"
                value={turingUi.liquifyRate}
                min={1}
                max={100}
                step={1}
                defaultValue={60}
                onChange={(v) => onUpdateTuringUi({ liquifyRate: v })}
              />
              <TuringSwitch
                label="固定边缘"
                checked={turingUi.liquifyPinEdges}
                onChange={(v) => {
                  onUpdateTuringUi({ liquifyPinEdges: v });
                  onLiquifyAction?.('pinEdges', v);
                }}
              />
              <div className="grid grid-cols-3 gap-1 pt-0.5">
                <button
                  type="button"
                  disabled={!liquifyStatus?.canUndo}
                  onClick={() => onLiquifyAction?.('undo')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  撤销
                </button>
                <button
                  type="button"
                  disabled={!liquifyStatus?.canRedo}
                  onClick={() => onLiquifyAction?.('redo')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  重做
                </button>
                <button
                  type="button"
                  disabled={!liquifyStatus?.active && !liquifyStatus?.hasFreeze}
                  onClick={() => onLiquifyAction?.('reset')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  重置
                </button>
              </div>
              <p className="text-[10px] text-[#7E7E8A] leading-snug">
                快捷键：[ / ] 调大小，按住 Alt 反向旋转/缩放。
              </p>
              <div className="grid grid-cols-2 gap-1.5 pt-0.5">
                <button
                  type="button"
                  onClick={() => {
                    onLiquifyAction?.('cancel');
                    onCanvasToolChange('none');
                  }}
                  className="py-1 rounded bg-[#24242A] hover:bg-[#2F2F38] text-[#D2D2DA] text-[11px]"
                >
                  取消
                </button>
                <button
                  type="button"
                  onClick={() => {
                    onLiquifyAction?.('commit');
                    onCanvasToolChange('none');
                  }}
                  className="py-1 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white font-medium text-[11px]"
                >
                  确认
                </button>
              </div>
            </div>
          )}

          {canvasTool === 'remove' && (
            <div
              onMouseDown={(e) => e.stopPropagation()}
              className="w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2D2D36] shadow-2xl p-3 space-y-2 text-xs backdrop-blur"
            >
              <div className="flex items-center justify-between">
                <span className="font-medium text-white">
                  修补 / 仿制图章
                  {repairStatus && repairStatus.count > 0 && (
                    <span className="ml-1.5 text-[10px] text-[#EE2B5B] font-normal">
                      ({repairStatus.count})
                    </span>
                  )}
                </span>
                <button
                  type="button"
                  onClick={() => onCanvasToolChange('none')}
                  className="text-[#7E7E8A] hover:text-white"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              <div className="grid grid-cols-3 gap-1">
                {(
                  [
                    { id: 'spot', label: '智能消除' },
                    { id: 'patch', label: '修补' },
                    { id: 'stamp', label: '仿制图章' },
                  ] as const
                ).map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => {
                      onUpdateTuringUi({ repairMode: m.id });
                      setRepairSourceHint(null);
                    }}
                    className={`py-1 rounded text-[10px] border transition ${
                      turingUi.repairMode === m.id
                        ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                        : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6]'
                    }`}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
              {turingUi.repairMode === 'stamp' && (
                <div className="space-y-1">
                  <div className="text-[10px] text-[#8E8E98]">混合模式</div>
                  <div className="grid grid-cols-5 gap-1">
                    {(
                      [
                        { id: 'normal', label: '正常' },
                        { id: 'multiply', label: '叠底' },
                        { id: 'screen', label: '滤色' },
                        { id: 'darken', label: '变暗' },
                        { id: 'lighten', label: '变亮' },
                      ] as const
                    ).map((b) => (
                      <button
                        key={b.id}
                        type="button"
                        onClick={() => onUpdateTuringUi({ repairBlendMode: b.id })}
                        className={`py-0.5 rounded text-[10px] border transition ${
                          turingUi.repairBlendMode === b.id
                            ? 'border-[#EE2B5B] bg-[#2D1820] text-white'
                            : 'border-[#2A2A32] bg-[#131315] text-[#9A9AA6]'
                        }`}
                      >
                        {b.label}
                      </button>
                    ))}
                  </div>
                </div>
              )}
              <ResetSlider
                label="大小"
                value={turingUi.repairSize}
                min={5}
                max={120}
                step={1}
                defaultValue={28}
                onChange={(v) => onUpdateTuringUi({ repairSize: v })}
              />
              <ResetSlider
                label="硬度/密度"
                value={turingUi.repairDensity}
                min={0}
                max={100}
                step={1}
                defaultValue={65}
                onChange={(v) => onUpdateTuringUi({ repairDensity: v })}
              />
              <ResetSlider
                label="不透明度"
                value={turingUi.repairPressure}
                min={1}
                max={100}
                step={1}
                defaultValue={85}
                onChange={(v) => onUpdateTuringUi({ repairPressure: v })}
              />
              <TuringSwitch
                label="显示取样参考线"
                checked={turingUi.repairShowGuides}
                onChange={(v) => onUpdateTuringUi({ repairShowGuides: v })}
              />
              <div className="grid grid-cols-3 gap-1 pt-0.5">
                <button
                  type="button"
                  disabled={!repairStatus?.canUndo}
                  onClick={() => onRepairAction?.('undo')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  撤销
                </button>
                <button
                  type="button"
                  disabled={!repairStatus?.canRedo}
                  onClick={() => onRepairAction?.('redo')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  重做
                </button>
                <button
                  type="button"
                  disabled={!repairStatus?.active}
                  onClick={() => onRepairAction?.('clear')}
                  className="py-1 rounded bg-[#222228] hover:bg-[#2C2C34] disabled:opacity-40 text-[#D2D2DA] text-[10px]"
                >
                  清空
                </button>
              </div>
              {onOpenAiCreativeTab && (
                <button
                  type="button"
                  onClick={() => {
                    onCanvasToolChange('none');
                    onOpenAiCreativeTab();
                  }}
                  className="w-full py-1.5 rounded bg-[#23171D] hover:bg-[#311D27] border border-[#462332] text-[10px] text-[#F29CB5] flex items-center justify-center gap-1 transition"
                >
                  <Sparkles className="w-3 h-3" />
                  <span>大面积去杂物 / 去路人 → AI 创意</span>
                </button>
              )}
              {repairSourceHint ? (
                <p className="text-[10px] text-[#F5B041] leading-snug">{repairSourceHint}</p>
              ) : (
                <p className="text-[10px] text-[#8E8E98] leading-snug">
                  {turingUi.repairMode === 'spot'
                    ? '点按或涂抹瑕疵即可自动寻找最优纹理并无痕融合；[ / ] 调画笔大小。'
                    : '按住 Alt + 点击设置取样源点，再涂抹目标区域（修补自动匹配光影，图章直接复制纹理）。'}
                </p>
              )}
            </div>
          )}
        </div>
      )}

      {/* Top-right floating Presets bar & drawer */}
      {primaryFrame && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="absolute top-3 right-3 z-20 flex flex-col items-end"
        >
          <div className="h-8 px-2.5 rounded-md bg-[#1C1C20]/95 border border-[#2C2C34] flex items-center gap-3 text-xs text-[#E2E2EA] shadow-lg">
            <button
              type="button"
              onClick={() => setPresetOpen((v) => !v)}
              className="hover:text-white font-medium"
            >
              预设
            </button>
            <button
              type="button"
              onClick={() => setPresetOpen((v) => !v)}
              className="text-[#8E8E98] hover:text-white"
              title="管理预设"
            >
              <MoreHorizontal className="w-3.5 h-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setPresetOpen((v) => !v)}
              className="text-[#8E8E98] hover:text-white"
              title={presetOpen ? '收起预设面板' : '展开预设面板'}
            >
              {presetOpen ? (
                <ChevronRight className="w-3.5 h-3.5" />
              ) : (
                <ChevronLeft className="w-3.5 h-3.5" />
              )}
            </button>
          </div>

          {presetOpen && (
            <div className="mt-1.5 w-60 rounded-lg bg-[#1A1A1E]/95 border border-[#2E2E36] shadow-2xl p-2.5 space-y-2.5 backdrop-blur">
              <form
                className="flex gap-1"
                onSubmit={(e) => {
                  e.preventDefault();
                  if (!presetName.trim()) return;
                  onSavePreset(presetName.trim());
                  setPresetName('');
                }}
              >
                <input
                  type="text"
                  value={presetName}
                  onChange={(e) => setPresetName(e.target.value)}
                  placeholder="新预设名称..."
                  className="flex-1 min-w-0 bg-[#111113] border border-[#2C2C34] focus:border-[#EE2B5B] rounded px-2 py-1 text-xs outline-none text-white"
                />
                <button
                  type="submit"
                  className="px-2 py-1 rounded bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white text-xs font-medium flex items-center gap-0.5 shrink-0"
                >
                  <Plus className="w-3 h-3" />
                  <span>保存</span>
                </button>
              </form>

              <div className="max-h-56 overflow-y-auto space-y-1">
                {presets.length === 0 ? (
                  <div className="text-[11px] text-[#6E6E78] text-center py-4">
                    暂无本地预设，可输入名称保存当前参数
                  </div>
                ) : (
                  presets.map((preset) => (
                    <div
                      key={preset.path}
                      className="flex items-center justify-between gap-1 bg-[#141416] border border-[#26262E] hover:border-[#EE2B5B]/70 rounded px-2 py-1.5"
                    >
                      <button
                        type="button"
                        onClick={() => onApplyPreset(preset.path)}
                        className="flex-1 text-left text-xs text-[#E8E8EE] hover:text-white truncate"
                      >
                        {preset.name}
                      </button>
                      <button
                        type="button"
                        onClick={() => onDeletePreset(preset.path)}
                        className="text-[#787882] hover:text-[#EE2B5B] p-0.5"
                        title="删除预设"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  ))
                )}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Main Canvas or Loading / Empty Workspace */}
      {!primaryFrame ? (
        photoLoading ? (
          <div className="relative flex flex-col items-center justify-center gap-3">
            {loadingThumbUrl && (
              <img
                src={loadingThumbUrl}
                alt=""
                className="max-w-[calc(100vw-385px)] max-h-[calc(100vh-195px)] object-contain opacity-75 shadow-2xl"
              />
            )}
            <div className="flex items-center gap-2 px-3 py-1.5 rounded-md bg-[#18181C]/90 border border-[#2C2C34] text-xs text-[#E4E4EA] shadow-lg">
              <span className="w-3 h-3 rounded-full border-2 border-[#EE2B5B] border-t-transparent animate-spin" />
              <span>正在载入照片...</span>
            </div>
          </div>
        ) : (
        <div className="flex flex-col items-center gap-3 text-[#787882]">
          <div className="w-16 h-16 rounded-2xl bg-[#161619] border border-[#26262C] flex items-center justify-center shadow-lg">
            <Sparkles className="w-8 h-8 text-[#EE2B5B]" />
          </div>
          <p className="text-xs text-[#8E8E98]">添加照片以开始修图</p>
          <div className="flex items-center gap-2 mt-1">
            <button
              type="button"
              onClick={onAddPhotos}
              className="h-8 px-3.5 rounded-md bg-[#EE2B5B] hover:bg-[#FF3B6B] text-white text-xs font-medium flex items-center gap-1.5 transition"
            >
              <ImagePlus className="w-3.5 h-3.5" />
              <span>导入图片</span>
            </button>
            <button
              type="button"
              onClick={onAddFolder}
              className="h-8 px-3.5 rounded-md bg-[#202025] hover:bg-[#2A2A32] border border-[#2E2E36] text-[#D8D8E0] text-xs flex items-center gap-1.5 transition"
            >
              <FolderOpen className="w-3.5 h-3.5 text-[#E5A93B]" />
              <span>导入文件夹</span>
            </button>
          </div>
        </div>
        )
      ) : (() => {
        const imgRect = computedImgRect ?? { left: 0, top: 0, width: primaryFrame.width, height: primaryFrame.height };
        return (
        <div
          className="absolute inset-0 overflow-hidden"
          style={{
            cursor:
              canvasTool === 'liquify' || canvasTool === 'remove'
                ? 'none'
                : activeTab === 'crop' && turingUi.cropStraightenTool
                  ? 'crosshair'
                  : activeTab === 'aiCreative' && canvasTool === 'none'
                    ? turingUi.aiCreativeMode === 'passerby'
                      ? 'pointer'
                      : 'crosshair'
                    : maskDrawArmed || pointPicking
                      ? customMaskUi.armedTool === 'brush'
                        ? 'none'
                        : 'crosshair'
                      : panDrag
                        ? 'grabbing'
                        : 'grab',
          }}
        >
          <canvas
            ref={canvasRef}
            className="absolute inset-0 w-full h-full block"
            style={
              activeTab === 'crop' && Math.abs(crop.straighten) > 1e-4
                ? {
                    transform: `rotate(${displayStraightenDeg(crop)}deg)`,
                    transformOrigin: `${imgRect.left + imgRect.width * 0.5}px ${imgRect.top + imgRect.height * 0.5}px`,
                  }
                : undefined
            }
          />

          <div
            ref={imageBoxRef}
            className="absolute pointer-events-none"
            style={{
              left: `${imgRect.left}px`,
              top: `${imgRect.top}px`,
              width: `${imgRect.width}px`,
              height: `${imgRect.height}px`,
            }}
          >
          {activeTab === 'aiCreative' &&
            turingUi.aiShowMaskOverlay &&
            aiCreativeState?.overlayDataUrl && (
              <img
                src={aiCreativeState.overlayDataUrl}
                alt=""
                className="absolute inset-0 w-full h-full object-fill pointer-events-none select-none"
              />
            )}
          {activeTab === 'aiCreative' && (
            <svg
              viewBox={`0 0 ${primaryFrame.width} ${primaryFrame.height}`}
              className="absolute inset-0 w-full h-full pointer-events-none"
            >
              {aiBoxDrag && (
                <rect
                  x={Math.min(aiBoxDrag.start[0], aiBoxDrag.end[0]) * primaryFrame.width}
                  y={Math.min(aiBoxDrag.start[1], aiBoxDrag.end[1]) * primaryFrame.height}
                  width={Math.abs(aiBoxDrag.end[0] - aiBoxDrag.start[0]) * primaryFrame.width}
                  height={Math.abs(aiBoxDrag.end[1] - aiBoxDrag.start[1]) * primaryFrame.height}
                  fill="rgba(238, 43, 91, 0.14)"
                  stroke="#EE2B5B"
                  strokeWidth={Math.max(2, Math.min(primaryFrame.width, primaryFrame.height) * 0.0025)}
                  strokeDasharray="8 6"
                />
              )}
              {turingUi.aiCreativeMode === 'object' &&
                (aiCreativeState?.objectPoints ?? []).map((pt, i) => {
                  const r = Math.max(5, Math.min(primaryFrame.width, primaryFrame.height) * 0.0065);
                  return (
                    <g key={i}>
                      <circle
                        cx={pt.x * primaryFrame.width}
                        cy={pt.y * primaryFrame.height}
                        r={r}
                        fill={pt.positive ? '#EE2B5B' : '#F59E0B'}
                        stroke="#FFFFFF"
                        strokeWidth={Math.max(1.5, r * 0.25)}
                      />
                    </g>
                  );
                })}
              {turingUi.aiCreativeMode === 'passerby' &&
                (aiCreativeState?.passerbyCandidates ?? []).map((cand, idx) => {
                  const selected = aiCreativeState?.selectedPasserbyIds.includes(cand.id) ?? false;
                  const x = cand.bboxNorm[0] * primaryFrame.width;
                  const y = cand.bboxNorm[1] * primaryFrame.height;
                  const w = (cand.bboxNorm[2] - cand.bboxNorm[0]) * primaryFrame.width;
                  const h = (cand.bboxNorm[3] - cand.bboxNorm[1]) * primaryFrame.height;
                  const sw = Math.max(2, Math.min(primaryFrame.width, primaryFrame.height) * 0.0024);
                  const color = selected ? '#EE2B5B' : '#4EC978';
                  const fontSize = Math.max(12, Math.min(primaryFrame.width, primaryFrame.height) * 0.018);
                  return (
                    <g key={cand.id}>
                      <rect
                        x={x}
                        y={y}
                        width={w}
                        height={h}
                        fill="none"
                        stroke={color}
                        strokeWidth={sw}
                        strokeDasharray={selected ? undefined : '8 5'}
                      />
                      <rect
                        x={x}
                        y={Math.max(0, y - fontSize * 1.45)}
                        width={fontSize * 4.5}
                        height={fontSize * 1.4}
                        rx={3}
                        fill={color}
                      />
                      <text
                        x={x + fontSize * 0.35}
                        y={Math.max(fontSize, y - fontSize * 0.38)}
                        fill="#FFFFFF"
                        fontSize={fontSize * 0.85}
                        fontWeight="600"
                      >
                        {selected ? `路人#${idx + 1}` : `主角#${idx + 1}`}
                      </text>
                    </g>
                  );
                })}
            </svg>
          )}

          {/* Liquify / Clone Stamp / Heal Live Brush Cursor, Stroke Ribbon & Source Guides */}
          {(canvasTool === 'liquify' || canvasTool === 'remove') && (() => {
            const svgW = primaryFrame.width;
            const svgH = primaryFrame.height;
            const minEdge = Math.min(svgW, svgH);
            const unitStroke = Math.max(1.5, minEdge * 0.0022);
            const activeRadius =
              (canvasTool === 'liquify' ? liquifyRadiusNorm : repairRadiusNorm) * minEdge;
            const liveSourcePt =
              canvasTool === 'remove' && (turingUi.repairMode === 'stamp' || turingUi.repairMode === 'patch')
                ? repairDrag?.offset && toolHover
                  ? ([toolHover[0] + repairDrag.offset[0], toolHover[1] + repairDrag.offset[1]] as [number, number])
                  : repairSource
                : null;
            return (
              <svg
                viewBox={`0 0 ${svgW} ${svgH}`}
                className="absolute inset-0 w-full h-full pointer-events-none"
              >
                {canvasTool === 'remove' && repairDrag && repairDrag.points.length > 0 && (
                  <path
                    d={repairDrag.points
                      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                      .join(' ')}
                    fill="none"
                    stroke="rgba(238, 43, 91, 0.50)"
                    strokeWidth={Math.max(4, repairRadiusNorm * 2 * minEdge)}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                )}
                {canvasTool === 'remove' && turingUi.repairShowGuides && liveSourcePt && (
                  <g>
                    {toolHover && (
                      <line
                        x1={liveSourcePt[0] * svgW}
                        y1={liveSourcePt[1] * svgH}
                        x2={toolHover[0] * svgW}
                        y2={toolHover[1] * svgH}
                        stroke="rgba(56, 217, 245, 0.75)"
                        strokeWidth={unitStroke}
                        strokeDasharray={`${unitStroke * 4} ${unitStroke * 3}`}
                      />
                    )}
                    <circle
                      cx={liveSourcePt[0] * svgW}
                      cy={liveSourcePt[1] * svgH}
                      r={Math.max(4, activeRadius * 0.4)}
                      fill="none"
                      stroke="#38D9F5"
                      strokeWidth={unitStroke * 1.1}
                    />
                    <line
                      x1={liveSourcePt[0] * svgW - unitStroke * 5}
                      y1={liveSourcePt[1] * svgH}
                      x2={liveSourcePt[0] * svgW + unitStroke * 5}
                      y2={liveSourcePt[1] * svgH}
                      stroke="#38D9F5"
                      strokeWidth={unitStroke * 1.1}
                    />
                    <line
                      x1={liveSourcePt[0] * svgW}
                      y1={liveSourcePt[1] * svgH - unitStroke * 5}
                      x2={liveSourcePt[0] * svgW}
                      y2={liveSourcePt[1] * svgH + unitStroke * 5}
                      stroke="#38D9F5"
                      strokeWidth={unitStroke * 1.1}
                    />
                  </g>
                )}
                {toolHover && (
                  <g>
                    <circle
                      cx={toolHover[0] * svgW}
                      cy={toolHover[1] * svgH}
                      r={Math.max(4, activeRadius)}
                      fill="none"
                      stroke="rgba(0, 0, 0, 0.65)"
                      strokeWidth={unitStroke * 1.8}
                    />
                    <circle
                      cx={toolHover[0] * svgW}
                      cy={toolHover[1] * svgH}
                      r={Math.max(4, activeRadius)}
                      fill="none"
                      stroke={
                        canvasTool === 'liquify' && turingUi.liquifyTool === 'freeze'
                          ? '#EE2B5B'
                          : canvasTool === 'liquify' && turingUi.liquifyTool === 'thaw'
                            ? '#38D9F5'
                            : '#FFFFFF'
                      }
                      strokeWidth={unitStroke}
                    />
                    <circle
                      cx={toolHover[0] * svgW}
                      cy={toolHover[1] * svgH}
                      r={Math.max(1.5, unitStroke * 1.1)}
                      fill="#FFFFFF"
                    />
                  </g>
                )}
              </svg>
            );
          })()}

          {/* Custom Mask Overlay + Live Drag Guides + Brush Cursor */}
          {(maskDrawArmed ||
            (customMaskUi.overlay &&
              (customMaskUi.areaScope === 'custom' ||
                (customMaskUi.areaScope === 'other' && customMaskUi.otherTarget !== 'bg')) &&
              customMaskUi.selectedSlot !== null)) && (() => {
            const svgW = primaryFrame.width;
            const svgH = primaryFrame.height;
            const minEdge = Math.min(svgW, svgH);
            const unitStroke = Math.max(1.5, minEdge * 0.0025);
            const ptR = Math.max(4, minEdge * 0.006);
            return (
              <svg
                viewBox={`0 0 ${svgW} ${svgH}`}
                className="absolute inset-0 w-full h-full pointer-events-none"
              >
                {customMaskUi.overlay &&
                  customMaskUi.selectedSlot !== null &&
                  customMaskUi.document.slots[customMaskUi.selectedSlot]?.components.map((comp, idx) => {
                    const g = comp.geometry;
                    const fill =
                      comp.operation === 'subtract' ? 'rgba(40, 120, 255, 0.25)' : 'rgba(255, 64, 96, 0.35)';
                    if (g.kind === 'brush') {
                      const d = g.points
                        .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                        .join(' ');
                      return (
                        <path
                          key={idx}
                          d={d}
                          fill="none"
                          stroke={fill}
                          strokeWidth={Math.max(4, g.radius * 2 * minEdge)}
                          strokeLinecap="round"
                          strokeLinejoin="round"
                        />
                      );
                    }
                    if (g.kind === 'radial') {
                      return (
                        <ellipse
                          key={idx}
                          cx={g.center[0] * svgW}
                          cy={g.center[1] * svgH}
                          rx={g.radii[0] * svgW}
                          ry={g.radii[1] * svgH}
                          fill={fill}
                          stroke="rgba(255, 255, 255, 0.75)"
                          strokeWidth={unitStroke}
                        />
                      );
                    }
                    if (g.kind === 'linear') {
                      return (
                        <g key={idx}>
                          <line
                            x1={g.start[0] * svgW}
                            y1={g.start[1] * svgH}
                            x2={g.end[0] * svgW}
                            y2={g.end[1] * svgH}
                            stroke="#EE2B5B"
                            strokeWidth={unitStroke * 1.3}
                          />
                          <circle cx={g.start[0] * svgW} cy={g.start[1] * svgH} r={ptR} fill="#FFFFFF" stroke="#EE2B5B" strokeWidth={unitStroke} />
                          <circle cx={g.end[0] * svgW} cy={g.end[1] * svgH} r={ptR} fill="#EE2B5B" stroke="#FFFFFF" strokeWidth={unitStroke} />
                        </g>
                      );
                    }
                    return null;
                  })}

                {maskDrag?.kind === 'brush' && (
                  <path
                    d={maskDrag.points
                      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${pt[0] * svgW} ${pt[1] * svgH}`)
                      .join(' ')}
                    fill="none"
                    stroke="rgba(238, 43, 91, 0.55)"
                    strokeWidth={Math.max(4, customMaskUi.brushRadius * 2 * minEdge)}
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                )}

                {maskDrag?.kind === 'linear' && (
                  <g>
                    <line
                      x1={maskDrag.start[0] * svgW}
                      y1={maskDrag.start[1] * svgH}
                      x2={maskDrag.end[0] * svgW}
                      y2={maskDrag.end[1] * svgH}
                      stroke="#FFFFFF"
                      strokeWidth={unitStroke * 1.2}
                      strokeDasharray={`${ptR} ${ptR * 0.7}`}
                    />
                    <circle cx={maskDrag.start[0] * svgW} cy={maskDrag.start[1] * svgH} r={ptR} fill="#EE2B5B" />
                    <circle cx={maskDrag.end[0] * svgW} cy={maskDrag.end[1] * svgH} r={ptR} fill="#FFFFFF" />
                  </g>
                )}

                {maskDrag?.kind === 'radial' && (
                  <ellipse
                    cx={maskDrag.center[0] * svgW}
                    cy={maskDrag.center[1] * svgH}
                    rx={Math.max(ptR * 3, Math.abs(maskDrag.edge[0] - maskDrag.center[0]) * svgW)}
                    ry={Math.max(ptR * 3, Math.abs(maskDrag.edge[1] - maskDrag.center[1]) * svgH)}
                    fill="rgba(238, 43, 91, 0.22)"
                    stroke="#FFFFFF"
                    strokeWidth={unitStroke}
                    strokeDasharray={`${ptR} ${ptR * 0.7}`}
                  />
                )}

                {maskDrawArmed && customMaskUi.armedTool === 'brush' && maskHover && (
                  <circle
                    cx={maskHover[0] * svgW}
                    cy={maskHover[1] * svgH}
                    r={Math.max(4, customMaskUi.brushRadius * minEdge)}
                    fill="none"
                    stroke="#FFFFFF"
                    strokeWidth={unitStroke}
                  />
                )}
              </svg>
            );
          })()}

          {activeTab === 'crop' && (() => {
            const dispRect = sourceRectToDisplayRect(
              crop.rect,
              crop.quarterTurns,
              crop.flipH,
              crop.flipV,
            );
            const activeGuide = cropRotateDrag ? 'grid' : turingUi.cropGuide;
            return (
              <>
                {/* Straighten reference line overlay */}
                {straightenLine && (
                  <svg
                    viewBox={`0 0 ${primaryFrame.width} ${primaryFrame.height}`}
                    className="absolute inset-0 w-full h-full pointer-events-none z-30"
                  >
                    <line
                      x1={straightenLine.start[0] * primaryFrame.width}
                      y1={straightenLine.start[1] * primaryFrame.height}
                      x2={straightenLine.end[0] * primaryFrame.width}
                      y2={straightenLine.end[1] * primaryFrame.height}
                      stroke="#EE2B5B"
                      strokeWidth={Math.max(2, Math.min(primaryFrame.width, primaryFrame.height) * 0.003)}
                      strokeDasharray="6 4"
                    />
                    <circle
                      cx={straightenLine.start[0] * primaryFrame.width}
                      cy={straightenLine.start[1] * primaryFrame.height}
                      r={Math.max(4, Math.min(primaryFrame.width, primaryFrame.height) * 0.005)}
                      fill="#FFFFFF"
                      stroke="#EE2B5B"
                      strokeWidth={2}
                    />
                    <circle
                      cx={straightenLine.end[0] * primaryFrame.width}
                      cy={straightenLine.end[1] * primaryFrame.height}
                      r={Math.max(4, Math.min(primaryFrame.width, primaryFrame.height) * 0.005)}
                      fill="#FFFFFF"
                      stroke="#EE2B5B"
                      strokeWidth={2}
                    />
                  </svg>
                )}

                <div
                  onMouseDown={(e) => {
                    if (turingUi.cropStraightenTool) return;
                    handleCropPointerDown(e, 'move');
                  }}
                  className={`absolute border border-white/95 shadow-[0_0_0_9999px_rgba(0,0,0,0.58)] ${
                    turingUi.cropStraightenTool
                      ? 'pointer-events-none'
                      : 'cursor-move pointer-events-auto'
                  }`}
                  style={{
                    left: `${dispRect.x * 100}%`,
                    top: `${dispRect.y * 100}%`,
                    width: `${dispRect.width * 100}%`,
                    height: `${dispRect.height * 100}%`,
                  }}
                >
                  {/* Composition Guide Overlay */}
                  {activeGuide === 'thirds' && (
                    <div className="absolute inset-0 grid grid-cols-3 grid-rows-3 pointer-events-none">
                      {Array.from({ length: 9 }).map((_, idx) => (
                        <div key={idx} className="border border-white/30" />
                      ))}
                    </div>
                  )}
                  {activeGuide === 'grid' && (
                    <div className="absolute inset-0 grid grid-cols-6 grid-rows-6 pointer-events-none">
                      {Array.from({ length: 36 }).map((_, idx) => (
                        <div key={idx} className="border border-white/25" />
                      ))}
                    </div>
                  )}
                  {activeGuide === 'diagonal' && (
                    <svg
                      viewBox="0 0 100 100"
                      preserveAspectRatio="none"
                      className="absolute inset-0 w-full h-full pointer-events-none"
                    >
                      <line x1="0" y1="0" x2="100" y2="100" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
                      <line x1="100" y1="0" x2="0" y2="100" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
                    </svg>
                  )}
                  {activeGuide === 'golden' && (
                    <svg
                      viewBox="0 0 100 100"
                      preserveAspectRatio="none"
                      className="absolute inset-0 w-full h-full pointer-events-none"
                    >
                      <line x1="38.2" y1="0" x2="38.2" y2="100" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
                      <line x1="61.8" y1="0" x2="61.8" y2="100" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
                      <line x1="0" y1="38.2" x2="100" y2="38.2" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
                      <line x1="0" y1="61.8" x2="100" y2="61.8" stroke="rgba(255,255,255,0.35)" strokeWidth="0.4" />
                    </svg>
                  )}

                  {/* Outside-corner free rotation hit zones */}
                  {!turingUi.cropStraightenTool &&
                    (['nw', 'ne', 'sw', 'se'] as const).map((corner) => (
                      <div
                        key={`rot-${corner}`}
                        title="拖动自由旋转角度"
                        onMouseDown={handleCropRotateDown}
                        className={`absolute w-6 h-6 cursor-grab active:cursor-grabbing ${
                          corner === 'nw'
                            ? '-top-6 -left-6'
                            : corner === 'ne'
                              ? '-top-6 -right-6'
                              : corner === 'sw'
                                ? '-bottom-6 -left-6'
                                : '-bottom-6 -right-6'
                        }`}
                      />
                    ))}

                  {/* 4 Edge Midpoint Handles */}
                  {!turingUi.cropStraightenTool && (
                    <>
                      <div
                        onMouseDown={(e) => handleCropPointerDown(e, 'n')}
                        className="absolute -top-1 left-1/2 -translate-x-1/2 w-7 h-2 bg-white rounded-sm shadow cursor-ns-resize"
                      />
                      <div
                        onMouseDown={(e) => handleCropPointerDown(e, 's')}
                        className="absolute -bottom-1 left-1/2 -translate-x-1/2 w-7 h-2 bg-white rounded-sm shadow cursor-ns-resize"
                      />
                      <div
                        onMouseDown={(e) => handleCropPointerDown(e, 'w')}
                        className="absolute -left-1 top-1/2 -translate-y-1/2 w-2 h-7 bg-white rounded-sm shadow cursor-ew-resize"
                      />
                      <div
                        onMouseDown={(e) => handleCropPointerDown(e, 'e')}
                        className="absolute -right-1 top-1/2 -translate-y-1/2 w-2 h-7 bg-white rounded-sm shadow cursor-ew-resize"
                      />
                    </>
                  )}

                  {/* 4 Bold L-Corner Handles */}
                  {!turingUi.cropStraightenTool &&
                    (['nw', 'ne', 'sw', 'se'] as const).map((corner) => (
                      <div
                        key={corner}
                        onMouseDown={(e) => handleCropPointerDown(e, corner)}
                        className={`absolute w-4 h-4 ${
                          corner === 'nw'
                            ? '-top-1 -left-1 border-t-[3px] border-l-[3px] border-white cursor-nwse-resize'
                            : corner === 'ne'
                              ? '-top-1 -right-1 border-t-[3px] border-r-[3px] border-white cursor-nesw-resize'
                              : corner === 'sw'
                                ? '-bottom-1 -left-1 border-b-[3px] border-l-[3px] border-white cursor-nesw-resize'
                                : '-bottom-1 -right-1 border-b-[3px] border-r-[3px] border-white cursor-nwse-resize'
                        }`}
                      />
                    ))}

                  {/* Live angle badge while rotating */}
                  {cropRotateDrag && (
                    <div className="absolute top-2 left-1/2 -translate-x-1/2 px-2 py-0.5 rounded bg-black/75 border border-white/25 text-[11px] font-mono text-white pointer-events-none">
                      {crop.straighten.toFixed(1)}°
                    </div>
                  )}
                </div>
              </>
            );
          })()}
          </div>
        </div>
        );
      })()}

      {/* Bottom-left floating Zoom Pill */}
      {primaryFrame && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          className="absolute bottom-3 left-3 z-20"
        >
          <div className="h-7 px-2 rounded-md bg-[#1C1C20]/95 border border-[#2C2C34] flex items-center gap-1.5 text-[11px] text-[#D8D8E0] shadow-lg">
            <button
              type="button"
              onClick={onZoomFit}
              title="适应窗口"
              className="text-[#A6A6B2] hover:text-white"
            >
              <Maximize2 className="w-3 h-3" />
            </button>
            <button
              type="button"
              onClick={() => setZoomMenuOpen((v) => !v)}
              className="flex items-center gap-1 font-mono tabular-nums hover:text-white"
            >
              <span>{Math.round(zoom * 100)}%</span>
              <ChevronDown className="w-3 h-3 text-[#8E8E98]" />
            </button>
          </div>

          {zoomMenuOpen && (
            <div
              className="absolute left-0 bottom-8 w-28 rounded-lg bg-[#1E1E22] border border-[#303038] shadow-2xl py-1 text-xs z-50"
              onMouseLeave={() => setZoomMenuOpen(false)}
            >
              {[
                { label: '适应窗口', action: onZoomFit },
                { label: '50%', action: () => onZoomChange(0.5) },
                { label: '100%', action: () => onZoomChange(1.0) },
                { label: '200%', action: () => onZoomChange(2.0) },
                { label: '400%', action: () => onZoomChange(4.0) },
              ].map((item) => (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => {
                    item.action();
                    setZoomMenuOpen(false);
                  }}
                  className="w-full px-3 py-1 text-left text-[#D8D8E0] hover:bg-[#2A2A32] hover:text-white"
                >
                  {item.label}
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Bottom-right floating View Mode Switcher */}
      {primaryFrame && (
        <div
          onMouseDown={(e) => e.stopPropagation()}
          onPointerDown={(e) => e.stopPropagation()}
          className="absolute bottom-3 right-3 z-20 flex items-center gap-1.5"
        >
          <button
            type="button"
            onPointerDown={(e) => {
              if (e.button !== 0) return;
              e.stopPropagation();
              if (beforeHoldPrevModeRef.current === null) {
                beforeHoldPrevModeRef.current = compareMode === 'before' ? 'none' : compareMode;
              }
              if (compareMode !== 'before') {
                onCycleCompare('before');
              }
            }}
            onMouseDown={(e) => {
              if (e.button !== 0) return;
              e.stopPropagation();
              if (beforeHoldPrevModeRef.current === null) {
                beforeHoldPrevModeRef.current = compareMode === 'before' ? 'none' : compareMode;
              }
              if (compareMode !== 'before') {
                onCycleCompare('before');
              }
            }}
            onPointerUp={(e) => {
              e.stopPropagation();
              releaseHoldBefore.current();
            }}
            onMouseUp={(e) => {
              e.stopPropagation();
              releaseHoldBefore.current();
            }}
            onPointerCancel={() => releaseHoldBefore.current()}
            onKeyDown={(e) => {
              if ((e.key === ' ' || e.key === 'Enter') && !e.repeat) {
                e.preventDefault();
                if (beforeHoldPrevModeRef.current === null) {
                  beforeHoldPrevModeRef.current = compareMode === 'before' ? 'none' : compareMode;
                }
                if (compareMode !== 'before') {
                  onCycleCompare('before');
                }
              }
            }}
            onKeyUp={(e) => {
              if (e.key === ' ' || e.key === 'Enter') {
                e.preventDefault();
                releaseHoldBefore.current();
              }
            }}
            title="按住查看原图，松开恢复效果图"
            className={`h-7 min-w-[78px] px-2.5 rounded-md border text-[11px] flex items-center justify-center gap-1.5 transition shadow-lg select-none ${
              compareMode === 'before'
                ? 'bg-[#2D1820] border-[#EE2B5B] text-[#EE2B5B]'
                : 'bg-[#1C1C20]/95 border-[#2C2C34] text-[#D8D8E0] hover:bg-[#26262C]'
            }`}
          >
            {compareMode === 'before' ? (
              <Eye className="w-3 h-3" />
            ) : (
              <Square className="w-3 h-3 fill-current" />
            )}
            <span>{compareMode === 'before' ? '原图' : '按住原图'}</span>
          </button>
        </div>
      )}
    </main>
  );
};
