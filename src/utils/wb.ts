// 白平衡工具：与 engine shader 相同的 Bradford CAT 数学（kelvin2xy 多项式 + 矩阵常量），
// 用于吸管拾取白平衡：求解 (kelvin, tint) 使采样像素在中性化后 R≈G≈B。

type Vec3 = [number, number, number];
type Mat3 = [Vec3, Vec3, Vec3]; // 行主序

const BRADFORD: Mat3 = [
  [0.8951, 0.2664, -0.1614],
  [-0.7502, 1.7135, 0.0367],
  [0.0389, -0.0685, 1.0296],
];
const BRADFORD_I: Mat3 = [
  [0.9869929, -0.1470543, 0.1599627],
  [0.4323053, 0.5183603, 0.0492912],
  [-0.0085287, 0.0400428, 0.9684867],
];
const SRGB2XYZ: Mat3 = [
  [0.4124564, 0.3575761, 0.1804375],
  [0.2126729, 0.7151522, 0.072175],
  [0.0193339, 0.119192, 0.9503041],
];
const XYZ2SRGB: Mat3 = [
  [3.2404542, -1.5371385, -0.4985314],
  [-0.969266, 1.8760108, 0.041556],
  [0.0556434, -0.2040259, 1.0572252],
];

const mul = (m: Mat3, v: Vec3): Vec3 => [
  m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
  m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
  m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
];

/** Kim et al. 三次样条（与 shader kelvin2xy 一致） */
export function kelvin2xy(kIn: number): [number, number] {
  const k = Math.min(25000, Math.max(1667, kIn));
  let x: number, y: number;
  if (k < 4000) {
    x = -0.2661239e9 / k ** 3 - 0.2343589e6 / k ** 2 + (0.8776956e3 / k) + 0.17991;
    y = -1.1063814 * x ** 3 - 1.3481102 * x ** 2 + 2.18555832 * x - 0.20219683;
  } else {
    if (k <= 7000) {
      x = -4.607e9 / k ** 3 + 2.9678e6 / k ** 2 + (0.09911e3 / k) + 0.244063;
    } else {
      x = -2.0064e9 / k ** 3 + 1.9018e6 / k ** 2 + (0.24748e3 / k) + 0.23704;
    }
    y = -3.0 * x * x + 2.87 * x - 0.275;
  }
  return [x, y];
}

const xy2xyz = (xy: [number, number]): Vec3 => [
  xy[0] / xy[1],
  1,
  (1 - xy[0] - xy[1]) / xy[1],
];

/** 对线性 sRGB 像素应用 WB（语义同 shader：声明场景光源 k/tint，补偿到 referenceKelvin） */
export function applyWb(c: Vec3, k: number, tint: number, referenceKelvin = 5250): Vec3 {
  const sxy = kelvin2xy(k);
  sxy[0] -= tint * 0.02; // 与 shader 一致：绿↔品红轴 = x+y 双分量
  sxy[1] += tint * 0.05;
  const dxy = kelvin2xy(referenceKelvin);
  const ws = xy2xyz(sxy);
  const wd = xy2xyz(dxy);
  const ms = mul(BRADFORD, ws);
  const md = mul(BRADFORD, wd);
  const ratio: Vec3 = [md[0] / ms[0], md[1] / ms[1], md[2] / ms[2]];
  const xyz = mul(SRGB2XYZ, c);
  const lms0 = mul(BRADFORD, xyz);
  const lms: Vec3 = [lms0[0] * ratio[0], lms0[1] * ratio[1], lms0[2] * ratio[2]];
  return mul(XYZ2SRGB, mul(BRADFORD_I, lms));
}

/** 牛顿迭代求解使采样像素中性化的 (kelvin, tint)。tint 内部单位 ±1（UI ±100）。 */
export function solveWb(
  rgb255: Vec3,
  k0: number,
  t0: number,
  referenceKelvin = 5250,
): { k: number; t: number } {
  const decode = (value: number) => {
    const c = Math.min(1, Math.max(0, value / 255));
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
  };
  const c: Vec3 = [decode(rgb255[0]), decode(rgb255[1]), decode(rgb255[2])];
  let k = k0;
  let t = t0;
  for (let i = 0; i < 24; i++) {
    const o = applyWb(c, k, t, referenceKelvin);
    const e1 = o[0] - o[1];
    const e2 = o[2] - o[1];
    if (Math.abs(e1) + Math.abs(e2) < 1e-4) break;
    const dk = 25;
    const dt = 0.01;
    const ok = applyWb(c, k + dk, t, referenceKelvin);
    const ot = applyWb(c, k, t + dt, referenceKelvin);
    const j11 = (ok[0] - ok[1] - e1) / dk;
    const j12 = (ot[0] - ot[1] - e1) / dt;
    const j21 = (ok[2] - ok[1] - e2) / dk;
    const j22 = (ot[2] - ot[1] - e2) / dt;
    const det = j11 * j22 - j12 * j21;
    if (Math.abs(det) < 1e-12) break;
    const sk = (-e1 * j22 + j12 * e2) / det;
    const st = (-j11 * e2 + e1 * j21) / det;
    k = Math.min(25000, Math.max(1667, k + sk));
    t = Math.min(2, Math.max(-2, t + st));
  }
  return { k, t };
}

/** 栅格相对色温滑杆值 ↔ 声明光源开尔文（±100 ≈ ±80 mired，与 shader 一致） */
export const rasterTempToKelvin = (t: number) =>
  1000000 / (1000000 / 5250 - (80 * t) / 100);
export const kelvinToRasterTemp = (k: number) =>
  Math.round(((1000000 / 5250 - 1000000 / k) / 80) * 100);
