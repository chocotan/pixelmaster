// Pure WebGL2 preview renderer extracted from CanvasViewport.tsx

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

export interface GlTexSlot {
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

export interface GlState {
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

export function uploadWarpSlot(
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

export function createGlTex(gl: WebGL2RenderingContext, unit: number): GlTexSlot {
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

export function uploadSlot(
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

export function initWebGl2(canvas: HTMLCanvasElement): GlState | null {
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

export const LIQUIFY_MODES = [
  { id: 'push', label: '推拉' },
  { id: 'reconstruct', label: '重建' },
  { id: 'twirl', label: '旋转' },
  { id: 'pucker', label: '缩小' },
  { id: 'bloat', label: '放大' },
  { id: 'freeze', label: '冻结' },
  { id: 'thaw', label: '解冻' },
] as const;


export interface DrawViewportOptions {
  canvas: HTMLCanvasElement;
  glStateRef: { current: GlState | null };
  glFailedRef: { current: boolean };
  primaryFrame: { width: number; height: number; rgba: Uint8Array };
  afterFrame: { width: number; height: number; rgba: Uint8Array } | null;
  beforeFrame: { width: number; height: number; rgba: Uint8Array } | null;
  regionTiles: Array<{
    originX: number;
    originY: number;
    width: number;
    height: number;
    fullWidth: number;
    fullHeight: number;
    rgba: Uint8Array;
  }>;
  beforeRegionFrame: {
    originX: number;
    originY: number;
    width: number;
    height: number;
    fullWidth: number;
    fullHeight: number;
    rgba: Uint8Array;
  } | null;
  overlayFrame: { width: number; height: number; rgba: Uint8Array } | null;
  liveGpuPreview?: LiveGpuPreview | null;
  compareMode: 'none' | 'before' | 'split';
  splitPos: number;
  containerSize: { width: number; height: number } | null;
  computedImgRect: { left: number; top: number; width: number; height: number } | null;
  photoExtent: { width: number; height: number } | null;
  zoom: number;
}

export function drawViewportCanvas(opts: DrawViewportOptions): void {
  const {
    canvas,
    glStateRef,
    glFailedRef,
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
    computedImgRect,
    photoExtent,
    zoom,
  } = opts;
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
}
